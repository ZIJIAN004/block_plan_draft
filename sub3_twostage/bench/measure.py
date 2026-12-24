"""Load generation and metrics, no vLLM import. Times are perf_counter seconds (one clock for all processes)."""
from __future__ import annotations

import asyncio
import contextlib
import json
import random
import re
import subprocess
import threading
import time
from pathlib import Path

PROM = re.compile(r'^([a-zA-Z_:][\w:]*)(\{.*\})?\s+([^\s]+)')
COUNTERS = {"gen_tokens": "generation_tokens", "drafts": "spec_decode_num_drafts",
            "draft_tokens": "spec_decode_num_draft_tokens", "accepted": "spec_decode_num_accepted_tokens",
            "preemptions": "num_preemptions", "step_n": "inter_token_latency_seconds_count",
            "step_s": "inter_token_latency_seconds_sum"}
GAUGES = {"running": "num_requests_running", "waiting": "num_requests_waiting", "kv": "kv_cache_usage_perc"}
PER_POS = "spec_decode_num_accepted_tokens_per_pos"
GPU_FIELDS = {"util_pct": "utilization.gpu", "mem_mib": "memory.used", "power_w": "power.draw", "clock_mhz": "clocks.sm"}


def percentile(values, q):
    values = sorted(values)
    if not values:
        return None
    x = (len(values) - 1) * q
    low = int(x)
    return values[low] + (values[min(low + 1, len(values) - 1)] - values[low]) * (x - low)


def spread(values):
    values = [v for v in values if v is not None]
    return {"mean": sum(values) / len(values), **{f"p{p}": percentile(values, p / 100) for p in (50, 95, 99)}} if values else None


def snapshot(text):
    """One flat row of the engine's Prometheus text; a metric the engine does not export is None."""
    sums, per_pos = {}, {}
    for line in text.splitlines():
        if m := PROM.match(line):
            name = m[1].removeprefix("vllm:")
            sums[name] = sums.get(name, 0.0) + float(m[3])
            if name.removesuffix("_total") == PER_POS and (p := re.search(r'position="(\d+)"', m[2] or "")):
                per_pos[int(p[1])] = float(m[3])
    row = {k: sums.get(n + "_total", sums.get(n)) for k, n in {**COUNTERS, **GAUGES}.items()}
    return {"t": time.perf_counter(), **row, "per_pos": [per_pos[k] for k in sorted(per_pos)]}


class Sampler:
    """Calls read() every period on its own thread, so a busy event loop cannot delay it."""

    def __init__(self, read, period=0.2):
        self.read, self.period, self.rows, self.done = read, period, [], threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while True:
            self.rows.append(self.read())
            if self.done.wait(self.period):
                self.rows.append(self.read())
                return

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.done.set()
        self.thread.join()


class GpuSampler:
    def __init__(self, gpu, command=None):
        self.rows, self.process = [], None
        self.command = command or ["nvidia-smi", "-i", str(gpu), "--query-gpu=" + ",".join(GPU_FIELDS.values()),
                                   "--format=csv,noheader,nounits", "-lms", "250"]

    def _loop(self):
        for line in self.process.stdout:
            row = {"t": time.perf_counter()}
            for name, value in zip(GPU_FIELDS, line.split(",")):
                try:
                    row[name] = float(value)
                except ValueError:
                    row[name] = None
            self.rows.append(row)

    def __enter__(self):
        with contextlib.suppress(OSError):  # no nvidia-smi: the report lists the metric as missing
            self.process = subprocess.Popen(self.command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                            stdin=subprocess.DEVNULL, text=True)
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()
        return self

    def __exit__(self, *_):
        if self.process:
            self.process.terminate()
            self.process.wait(timeout=10)
            self.thread.join(timeout=5)


def poisson_arrivals(n, rate, seed):
    """Seconds from the start; one seed gives every arm the same arrivals."""
    rng, t, out = random.Random(seed), 0.0, []
    for _ in range(n):
        out.append(t)
        t += rng.expovariate(rate)
    return out


async def load(generate, prompts, concurrency=None, arrivals=None):
    """Runs every prompt to its end. generate(prompt) yields (new token ids, new text, finish reason or None,
    seconds the engine kept the request queued).
    Closed loop: `concurrency` requests in flight. Open loop: request i is due at arrivals[i] and its latency counts
    from there. A failed request is a row with "error"."""
    slots = asyncio.Semaphore(concurrency) if arrivals is None else contextlib.nullcontext()
    t0 = time.perf_counter()

    async def one(i, prompt):
        if arrivals is not None:
            await asyncio.sleep(max(0.0, t0 + arrivals[i] - time.perf_counter()))
        async with slots:
            start = time.perf_counter() if arrivals is None else t0 + arrivals[i]
            row = {"id": prompt["id"], "source": prompt["source"], "start": start, "events": [], "tokens": [], "text": ""}
            try:
                async for tokens, text, finish, queue in generate(prompt):
                    if tokens:
                        row["events"].append((time.perf_counter(), len(tokens)))
                    row["tokens"] += tokens
                    row["text"] += text
                    row["finish"], row["queue"] = finish, queue
                if not row["events"] or not row["finish"]:
                    raise RuntimeError("the stream ended without a finished output")
            except Exception as error:
                row["error"] = repr(error)[:300]
            row["end"] = time.perf_counter()
            return row
    return await asyncio.gather(*(one(i, p) for i, p in enumerate(prompts)))


def latency(row):
    (first, head), last, n = row["events"][0], row["events"][-1][0], len(row["tokens"])
    return {"ttft": first - row["start"], "e2e": row["end"] - row["start"],
            "queue": row["queue"], "tpot": (last - first) / (n - head) if n > head else None}


def counters_between(samples, t_a, t_b):
    win = [s for s in samples if t_a <= s["t"] <= t_b]
    if len(win) < 2:
        return {}
    a, b = win[0], win[-1]
    d = {k: b[k] - (a[k] or 0) if b[k] is not None else None for k in COUNTERS}
    out = {"preemptions": d["preemptions"], "engine_tokens_per_s": (d["gen_tokens"] or 0) / (b["t"] - a["t"]),
           "step_ms": 1000 * d["step_s"] / d["step_n"] if d["step_n"] else None}
    for k in GAUGES:
        values = [s[k] for s in win if s[k] is not None]
        out[k] = {"mean": sum(values) / len(values), "max": max(values)} if values else None
    if d["drafts"]:
        before = a["per_pos"] or [0] * len(b["per_pos"])
        out.update(accept_len=d["accepted"] / d["drafts"], accept_rate=d["accepted"] / d["draft_tokens"],
                   accepted_tokens_per_s=d["accepted"] / (b["t"] - a["t"]),
                   accept_by_slot=[(y - x) / d["drafts"] for x, y in zip(before, b["per_pos"])])
    return out


def head_between(path, t_a, t_b):
    """Use of the full Markov head inside the window, from the lines prune/hook.py writes."""
    lines = [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines()]
    win = [x for x in lines if "t" in x and t_a <= x["t"] <= t_b]
    if len(win) < 2:
        return None
    d = {k: win[-1][k] - win[0][k] for k in win[0] if k != "t"}
    if not d["slots"]:
        return None
    return {**d, "certified_rate": d["certified"] / d["slots"], "gate_closed_rate": d["closed"] / d["slots"],
            "open_rate": d["open"] / d["slots"],  # slots the method sends to the full head
            "full_row_rate": d["full_rows"] / d["slots"],  # rows computed, those redone after a wrong guess included
            "guess_wrong_rate": d["guess_wrong"] / d["slots"],
            **{f"{k}_per_proposal": d[k] / d["proposals"] for k in ("repair_rounds", "syncs", "repair_s", "stats_s")}}


def summarize(rows, samples, gpu_rows, ramp, stats_path=None, arrival_rate=None):
    """Window: from the `ramp`-th completion (closed loop) or arrival (open loop) to the last start, while the load is
    constant. Tokens are counted when they arrive; latency covers the requests started inside, all of which finished."""
    good = [r for r in rows if "error" not in r]
    marks = sorted(r["start"] if arrival_rate else r["end"] for r in good)
    out = {"requests": len(rows), "failed": len(rows) - len(good),
           "truncated": sum(r["finish"] == "length" for r in good), "tokens": sum(len(r["tokens"]) for r in good),
           "accept_len_all": counters_between(samples, float("-inf"), float("inf")).get("accept_len")}
    t_b = max((r["start"] for r in rows), default=0)
    if len(marks) < ramp or marks[ramp - 1] >= t_b:
        return {**out, "window": None}
    t_a = marks[ramp - 1]
    span, inside = t_b - t_a, [r for r in good if t_a <= r["start"] <= t_b]
    lat = [latency(r) for r in inside]
    done = sum(t_a < r["end"] <= t_b for r in good)
    gpu = [g for g in gpu_rows if t_a <= g["t"] <= t_b]
    by_source = {}
    for r, x in zip(inside, lat):
        by_source.setdefault(r["source"], []).append(x["tpot"])
    out["window"] = {
        "seconds": span, "requests": len(inside), "requests_per_s": done / span,
        "tokens_per_s": sum(n for r in good for t, n in r["events"] if t_a < t <= t_b) / span,
        **{k: spread([x[k] for x in lat]) for k in ("ttft", "tpot", "e2e", "queue")},
        "tpot_by_source": {s: spread(v) for s, v in sorted(by_source.items())},
        **counters_between(samples, t_a, t_b),
        "gpu": {**{k: spread([g[k] for g in gpu]) for k in GPU_FIELDS},
                "mem_peak_mib": max((g["mem_mib"] for g in gpu_rows if g["mem_mib"] is not None), default=None)},
        "head": head_between(stats_path, t_a, t_b) if stats_path else None}
    if arrival_rate:
        out["window"].update(arrival_rate=arrival_rate, arrived=len(inside), keeps_up=done >= .95 * len(inside))
    return out
