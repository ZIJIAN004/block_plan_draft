"""CPU tests of load generation, metrics and report: python -m pytest bench/test_bench.py -q"""
import asyncio
import gzip
import json
import subprocess
import sys
import time

import pytest

from bench import measure as m
from bench import report as rp
from bench import run

PROM = """# HELP x
vllm:generation_tokens_total{engine="0"} 100.0
vllm:spec_decode_num_drafts_total{engine="0"} 20.0
vllm:spec_decode_num_draft_tokens_total{engine="0"} 140.0
vllm:spec_decode_num_accepted_tokens_total{engine="0"} 80.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="1"} 30.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="0"} 50.0
vllm:kv_cache_usage_perc{engine="0"} 0.25
"""


def test_snapshot():
    s = m.snapshot(PROM)
    assert s["gen_tokens"] == 100 and s["drafts"] == 20 and s["accepted"] == 80 and s["kv"] == .25
    assert s["per_pos"] == [50, 30] and s["waiting"] is None


def test_counters_between_uses_differences():
    a, b = m.snapshot(PROM), m.snapshot(PROM.replace(" 100.0", " 700.0").replace(" 20.0", " 120.0")
                                        .replace(" 140.0", " 840.0").replace(" 80.0", " 380.0").replace(" 50.0", " 130.0"))
    a["t"], b["t"] = 1.0, 3.0
    c = m.counters_between([a, b], 0, 4)
    assert c["accept_len"] == 3 and c["accept_by_slot"] == [.8, 0] and c["engine_tokens_per_s"] == 300
    assert c["accepted_tokens_per_s"] == 150 and c["accept_rate"] == pytest.approx(3 / 7)
    assert m.counters_between([a, b], 2, 4) == {}


def test_head_between(tmp_path):
    keys = ("slots", "certified", "closed", "open", "full_rows")
    lines = [{"active": "gate"}] + [{"t": t, **dict(zip(keys, (100 * t, 70 * t, 10 * t, 20 * t, 25 * t)))} for t in range(5)]
    (tmp_path / "s").write_text("\n".join(map(json.dumps, lines)))
    h = m.head_between(tmp_path / "s", 1, 3)
    assert h["slots"] == 200 and (h["certified_rate"], h["gate_closed_rate"], h["open_rate"], h["full_row_rate"]) == (.7, .1, .2, .25)
    assert m.head_between(tmp_path / "s", 4, 9) is None


def fake(gap=.01, chunks=5, fail=()):
    state = {"now": 0, "peak": 0}

    async def generate(prompt):
        state["now"] += 1
        state["peak"] = max(state["peak"], state["now"])
        try:
            if prompt["id"] in fail:
                raise ValueError("boom")
            for i in range(chunks):
                await asyncio.sleep(gap)
                yield [i, i], "x", "stop" if i == chunks - 1 else None
        finally:
            state["now"] -= 1
    return generate, state


PROMPTS = [{"id": i, "source": "ab"[i % 2]} for i in range(24)]


def test_closed_loop():
    generate, state = fake(fail={3})
    rows = asyncio.run(m.load(generate, PROMPTS, concurrency=4))
    s = m.summarize(rows, [], [], 4)
    w = s["window"]
    assert state["peak"] == 4 and s["requests"] == 24 and s["failed"] == 1 and s["tokens"] == 230
    assert w["tpot"]["p50"] == pytest.approx(.005, rel=.8) and w["ttft"]["p50"] >= .009
    assert 0 < w["tokens_per_s"] < 4 * 2 / .009 and set(w["tpot_by_source"]) == {"a", "b"}
    assert m.summarize(rows[:3], [], [], 4)["window"] is None


def test_open_loop_latency_counts_from_the_due_time():
    arrivals = m.poisson_arrivals(24, 100, 1)
    assert arrivals == m.poisson_arrivals(24, 100, 1) != m.poisson_arrivals(24, 100, 2) and arrivals[0] == 0

    async def generate(prompt):
        time.sleep(.02)  # blocks the loop: requests start late, and that delay must be in the latency
        yield [1], "x", "stop"
    rows = asyncio.run(m.load(generate, PROMPTS, arrivals=arrivals))
    assert max(m.latency(r)["ttft"] for r in rows) > .1
    w = m.summarize(rows, [], [], 4, arrival_rate=100)["window"]
    assert w["arrival_rate"] == 100 and not w["keeps_up"]


def test_a_stream_without_an_end_is_a_failure():
    async def generate(prompt):
        yield [1], "x", None
    assert "error" in asyncio.run(m.load(generate, PROMPTS[:1], concurrency=1))[0]


def test_samplers():
    program = "import time\nfor i in range(4): print('50, 1000, [N/A], 2000', flush=True); time.sleep(.02)"
    with m.GpuSampler(0, [sys.executable, "-c", program]) as g, m.Sampler(lambda: {"t": time.perf_counter()}, .02) as s:
        time.sleep(1)
    assert g.rows[0]["mem_mib"] == 1000 and g.rows[0]["power_w"] is None and g.rows[0]["clock_mhz"] == 2000
    assert len(s.rows) > 5


def test_prompts_are_spread_over_the_sources():
    prompts = [{"id": i, "source": "a" if i < 250 else "b"} for i in range(500)]
    chosen = run.pick_prompts(prompts, 100)
    assert len({p["id"] for p in chosen}) == 100 and sum(p["source"] == "a" for p in chosen) == 50
    assert chosen == run.pick_prompts(prompts, 100)


def fake_run(arm, level, rep, factor, audit=False):
    def dist(x):
        return {k: x for k in ("mean", "p50", "p95", "p99")}
    c = int(level[1:]) if level[0] == "c" else None
    speed = 100 * (c or 10) * factor * (1 + .01 * rep)
    window = {"seconds": 60, "tokens_per_s": speed, "requests_per_s": speed / 500, "tpot": dist(.01 / factor),
              "ttft": dist(.05), "e2e": dist(5 / factor), "tpot_by_source": {"math": dist(.01)}, "step_ms": 20 / factor,
              "queue_ms": 1, "preemptions": 0, "running": {"mean": c}, "waiting": {"mean": 0}, "kv": {"max": .1},
              "gpu": {"util_pct": dist(90), "power_w": dist(300), "clock_mhz": dist(2500), "mem_peak_mib": 9000}}
    if level[0] == "f":
        window.update(arrival_rate=1.0, keeps_up=True)
        window["running"] = {"mean": 5}
    if arm != "ar":
        window.update(accept_len=3.7, accept_rate=.5, accepted_tokens_per_s=80, accept_by_slot=[.9, .8, .7, .6, .5, .4, .3])
    if arm in ("bound", "gate"):
        window["head"] = {"slots": 1000, "closed": 100, "certified_rate": .7, "gate_closed_rate": .1, "open_rate": .2,
                          "full_row_rate": .22, "guess_wrong": 30, "audit_certified_wrong": 0, "audit_closed_wrong": 40}
    args = {"model": "m", "speculative_config": None if arm == "ar" else {"model": arm, "num_speculative_tokens": 7}}
    return {"arm": arm, "draft": arm, "vllm": "0.34.0", "engine_args": args, "max_tokens": 2048, "data": "d", "seed": 0,
            "prune": {"audit": audit}, "level": level, "concurrency": c, "requests": 100, "failed": 0, "truncated": 1,
            "tokens": 5, "window": window}


@pytest.fixture
def results(tmp_path):
    def save(folder, level, data, rows=None):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{level}.json").write_text(json.dumps(data))
        (folder / "done").touch()
        if rows:
            with gzip.open(folder / f"{level}.requests.jsonl.gz", "wt") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
    factor = {"ar": .4, "stock": 1, "stock_ft": 1.02, "top8": 1.05, "off": .9, "bound": 1.1, "gate": 1.2, "stock_b": 1}
    for arm, f in factor.items():
        tokens = [1, 2, 9] if arm == "gate" else [1, 2, 3]
        rows = [{"id": i, "source": "math", "tokens": tokens, "text": "so \\boxed{\\frac{1}{2}}"} for i in range(4)]
        save(tmp_path / "quality" / arm, "quality", fake_run(arm, "c16", 0, f, audit=True), rows)
        for rep in (1, 2, 3):
            if arm != "stock_b":
                for level in ("c1", "c8", "c64"):
                    save(tmp_path / f"speed/r{rep}/{arm}", level, fake_run(arm, level, rep, f))
            if arm in rp.OPEN_ARMS:
                save(tmp_path / f"open/r{rep}/{arm}", "f0.5", fake_run(arm, "f0.5", rep, f))
    return tmp_path


def test_report_complete(results):
    assert rp.report(results) == []
    text = (results / "report.md").read_text(encoding="utf-8")
    assert "没有缺口" in text and "+20.0%（+20.0% ~ +20.0%，更好）" in text and "-16.7%（-16.7% ~ -16.7%，更好）" in text
    assert "| gate | stock | 4 | 0.0% | 2 | 4/4 |" in text and "None" not in text
    assert (results / "curves.svg").read_text().count("<polyline") == 7
    assert len((results / "levels.csv").read_text().splitlines()) == 1 + 7 * 9 + 4 * 3


def test_report_names_every_gap(results):
    def edit(path, change):
        data = json.loads((results / path).read_text())
        change(data)
        (results / path).write_text(json.dumps(data))
    edit("speed/r1/gate/c8.json", lambda d: d["window"]["head"].update(certified_rate=None))
    edit("speed/r2/bound/c1.json", lambda d: d["engine_args"].update(max_num_seqs=8))
    edit("speed/r3/bound/c1.json", lambda d: d["prune"].update(audit=True))
    edit("open/r1/stock/f0.5.json", lambda d: d.update(failed=2))
    edit("quality/gate/quality.json", lambda d: d["window"]["head"].update(audit_certified_wrong=3))
    (results / "speed/r2/off/done").unlink()
    (results / "quality/ar/done").unlink()
    gaps = "\n".join(rp.report(results))
    for text in ("speed c8 r1 gate：缺 直接确定", "speed c1 r2 bound：配置与 stock 不同", "speed c1 r3 bound：测速时开着核对",
                 "open f0.5 r1 stock：2 个请求失败", "实现有错", "speed c64 r2 off：没有结果", "quality ar：没有结果"):
        assert text in gaps


def test_rates(results):
    r = subprocess.run([sys.executable, "-m", "bench.report", str(results), "--rates", "0.5 1"], capture_output=True, text=True)
    assert r.stdout.split() == ["f0.5=6.5280", "f1=13.0560"]


def test_boxed():
    assert rp.boxed("a \\boxed{1} b \\boxed{\\frac{1}{ 2}}.") == "\\frac{1}{2}"
    assert rp.boxed("none") is None and rp.boxed("\\boxed{1") is None
