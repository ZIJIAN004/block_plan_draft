"""Report of compare.sh: report.md, levels.csv and curves.svg in <root>.

Arms are compared run by run inside one repetition, then mean and range over the repetitions. "更好" / "更差" needs at
least 3 pairs that all agree. Missing runs, missing metrics and unequal set-ups are listed at the top and give exit
code 1. Usage: python -m bench.report <root> [--slo 12 20] [--rates "0.5 0.7"]
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import sys
from pathlib import Path
from statistics import mean

ARMS = ["stock", "top8", "prune", "prune_gate"]  # quality also has stock_b, stock run again
PRUNED = ("prune", "prune_gate")
TTFT_LIMIT_MS = 1000
MIN_WINDOW_S = 10

# name -> (path in the level's json, heading, digits, factor)
METRICS = {
    "tok_s": ("window.tokens_per_s", "token/秒", 0, 1), "req_s": ("window.requests_per_s", "请求/秒", 2, 1),
    "tpot_p50": ("window.tpot.p50", "TPOT P50 ms", 2, 1e3), "tpot_p95": ("window.tpot.p95", "TPOT P95 ms", 2, 1e3),
    "tpot_p99": ("window.tpot.p99", "TPOT P99 ms", 2, 1e3),
    "ttft_p50": ("window.ttft.p50", "TTFT P50 ms", 0, 1e3), "ttft_p95": ("window.ttft.p95", "TTFT P95 ms", 0, 1e3),
    "ttft_p99": ("window.ttft.p99", "TTFT P99 ms", 0, 1e3),
    "e2e_p50": ("window.e2e.p50", "整请求 P50 s", 2, 1), "e2e_p95": ("window.e2e.p95", "整请求 P95 s", 2, 1),
    "e2e_p99": ("window.e2e.p99", "整请求 P99 s", 2, 1),
    "step_ms": ("window.step_ms", "引擎步 ms", 2, 1),
    "accept_len": ("window.accept_len", "接受长度", 3, 1), "accept_rate": ("window.accept_rate", "接受率 %", 1, 100),
    "accepted_s": ("window.accepted_tokens_per_s", "接受 token/秒", 0, 1),
    "certified": ("window.head.certified_rate", "直接确定 %", 1, 100),
    "closed": ("window.head.gate_closed_rate", "门控关 %", 1, 100),
    "open": ("window.head.open_rate", "走完整头 %", 1, 100),
    "full_rows": ("window.head.full_row_rate", "实算完整头 %", 1, 100),
    "guess_wrong": ("window.head.guess_wrong_rate", "图内猜错 %", 1, 100),
    "rounds": ("window.head.repair_rounds_per_proposal", "每步补算轮数", 2, 1),
    "syncs": ("window.head.syncs_per_proposal", "每步同步次数", 2, 1),
    "repair_ms": ("window.head.repair_s_per_proposal", "每步补算 ms", 3, 1e3),
    "stats_ms": ("window.head.stats_s_per_proposal", "每步记账 ms", 3, 1e3),
    "util": ("window.gpu.util_pct.mean", "GPU %", 0, 1), "power": ("window.gpu.power_w.mean", "功率 W", 0, 1),
    "clock": ("window.gpu.clock_mhz.mean", "频率 MHz", 0, 1), "mem": ("window.gpu.mem_peak_mib", "峰值显存 MiB", 0, 1),
    "kv": ("window.kv.max", "KV 峰值 %", 1, 100), "running": ("window.running.mean", "运行中", 1, 1),
    "waiting": ("window.waiting.mean", "等待", 1, 1), "queue_ms": ("window.queue.p50", "排队 P50 ms", 1, 1e3), "queue_p95": ("window.queue.p95", "排队 P95 ms", 1, 1e3),
    "preempt": ("window.preemptions", "抢占", 0, 1), "failed": ("failed", "失败", 0, 1),
    "truncated": ("truncated", "到长度上限", 0, 1), "window_s": ("window.seconds", "窗口 s", 0, 1),
}
HEAD = {m for m, spec in METRICS.items() if spec[0].startswith("window.head.")}
LOWER_IS_BETTER = {"tpot_p95", "ttft_p95", "e2e_p95", "step_ms"}


def value(run, metric):
    path, _, _, factor = METRICS[metric]
    for key in path.split("."):
        run = run.get(key) if isinstance(run, dict) else None
    return None if run is None else run * factor


def fmt(x, digits=2):
    return "—" if x is None else f"{x:.{digits}f}"


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(r) + " |" for r in rows), ""]


def load_stage(root, stage, prefix):
    """{(arm, level name): {repetition: run}}, finished runs only"""
    out = {}
    for path in sorted(Path(root).glob(f"{stage}/r*/*/{prefix}*.json")):
        if (path.parent / "done").exists():
            out.setdefault((path.parent.name, path.stem), {})[path.parent.parent.name] = json.loads(
                path.read_text(encoding="utf-8"))
    return out


def average(runs, metric):
    values = [v for r in runs.values() if (v := value(r, metric)) is not None]
    return mean(values) if values else None


def change(runs, base, metric):
    pairs = [value(runs[r], metric) / value(base[r], metric) - 1 for r in sorted(runs.keys() & base.keys())
             if value(runs[r], metric) is not None and value(base[r], metric)]
    if not pairs:
        return "—"
    low, high, m = min(pairs), max(pairs), mean(pairs)
    word = "不确定" if len(pairs) < 3 or low <= 0 <= high else \
        "更好" if (m < 0) == (metric in LOWER_IS_BETTER) else "更差"
    return f"{m:+.1%}（{low:+.1%} ~ {high:+.1%}，{word}）"


def setup(run):
    """What the arms of one level must share; the drafter is the only thing that may differ."""
    args = {k: v for k, v in run["engine_args"].items() if k != "speculative_config"}
    block = run["engine_args"]["speculative_config"]["num_speculative_tokens"]
    return json.dumps([args, block, run["weights"], run["vllm"], run["max_tokens"], run["data"], run["requests"], run["concurrency"],
                       (run["window"] or {}).get("arrival_rate"), run["seed"]], sort_keys=True)


def check(runs, arms, levels, reps, stage):
    """Every gap between what was planned and what is there."""
    out = []
    for level in levels:
        for rep in reps:
            here = {a: runs[a, level][rep] for a in arms if rep in runs.get((a, level), {})}
            for a in arms:
                where = f"{stage} {level} {rep} {a}"
                if a not in here:
                    out.append(f"{where}：没有结果")
                    continue
                run, window = here[a], here[a]["window"]
                if not window:
                    out.append(f"{where}：没有稳态窗口")
                    continue
                lacking = [METRICS[m][1] for m in METRICS if value(run, m) is None
                           and not (m in HEAD and a not in PRUNED)]
                if lacking:
                    out.append(f"{where}：缺 {'、'.join(lacking)}")
                if not window.get("accept_by_slot"):
                    out.append(f"{where}：缺逐位置接受率")
                if run["failed"]:
                    out.append(f"{where}：{run['failed']} 个请求失败")
                if window.get("preemptions"):
                    out.append(f"{where}：发生抢占")
                if window["seconds"] < MIN_WINDOW_S:
                    out.append(f"{where}：窗口只有 {window['seconds']:.1f} 秒")
                if run["prune"].get("audit"):
                    out.append(f"{where}：测速时开着核对，数字无效")
            setups = {a: setup(r) for a, r in here.items()}
            if "stock" in setups:
                out += [f"{stage} {level} {rep} {a}：配置与 stock 不同" for a, s in setups.items()
                        if s != setups["stock"]]
    for a in arms:
        used = {r["prune"].get("gate") for (arm, _), v in runs.items() if arm == a for r in v.values()}
        if len(used) > 1:
            out.append(f"{stage} {a}：各轮用了不同的门控")
    return out


def main_table(runs, arms, levels, first):
    return table([first, "方法", "轮数", *(m[1] for m in METRICS.values())],
                 [[level, a, str(len(runs[a, level])), *(fmt(average(runs[a, level], m), METRICS[m][2]) for m in METRICS)]
                  for level in levels for a in arms if (a, level) in runs])


def change_tables(runs, arms, levels, first, metrics):
    out = []
    for i, base in enumerate(ARMS[:-1]):  # against stock, then what each further step adds
        rows = [[level, a, *(change(runs[a, level], runs[base, level], m) for m in metrics)]
                for level in levels for a in ARMS[i + 1:] if (a, level) in runs and (base, level) in runs]
        if rows:
            out += [f"相对 `{base}`（同一轮配对；均值，最小 ~ 最大；3 轮同向才下结论）", "",
                    *table([first, "方法", *(METRICS[m][1] for m in metrics)], rows)]
    return out


def capacity(runs, arm, levels, tpot_ms=None):
    """(level, tokens/s) of the best throughput whose P95 latencies stay within the limits."""
    ok = []
    for level in levels:
        r = runs.get((arm, level))
        if not r or average(r, "tok_s") is None or any(x["failed"] for x in r.values()):
            continue
        if tpot_ms is None or all(value(x, "tpot_p95") is not None and value(x, "tpot_p95") <= tpot_ms
                                  and value(x, "ttft_p95") <= TTFT_LIMIT_MS for x in r.values()):  # in every repetition
            ok.append((average(r, "tok_s"), level))
    return max(ok)[::-1] if ok else None


def capacity_table(runs, arms, levels, slos):
    if not slos:  # what stock delivers at these loads, 5 % slack
        slos = [round(1.05 * max(v), 1) for c in ("c8", "c16", "c32")
                if (v := [x for r in runs.get(("stock", c), {}).values() if (x := value(r, "tpot_p95"))])]
    limits, rows = [None, *slos], []
    for a in arms:
        row = [a]
        for limit in limits:
            best, base = capacity(runs, a, levels, limit), capacity(runs, "stock", levels, limit)
            row.append("达不到" if not best else f"{best[1]:.0f}（{best[0]}"
                       + (f"，{best[1] / base[1] - 1:+.1%}）" if base and a != "stock" else "）"))
        rows.append(row)
    last = max(levels, key=lambda x: int(x[1:]))
    note = [f"`{a}` 的最高点就在最大并发 {last}，真正的饱和点可能更高。" for a in arms
            if (best := capacity(runs, a, levels)) and best[0] == last]
    return table(["方法", "不限延迟", *(f"TPOT P95 ≤ {s} ms 且 TTFT P95 ≤ {TTFT_LIMIT_MS} ms" for s in slos)], rows) + note + [""]


def slot_table(runs, arms, levels):
    rows = []
    for a in arms:
        last = [r["window"]["accept_by_slot"] for level in levels for r in runs.get((a, level), {}).values()
                if r["window"] and r["window"].get("accept_by_slot")]
        if last:
            rows.append([a, *(fmt(100 * mean(x), 1) for x in zip(*last))])
    return table(["方法", *(f"第 {i + 1} 位" for i in range(len(rows[0]) - 1))], rows) if rows else []


def source_table(runs, arms, level):
    rows, names = [], []
    for a in arms:
        by = [r["window"]["tpot_by_source"] for r in runs.get((a, level), {}).values() if r["window"]]
        names = names or sorted({s for b in by for s in b})
        if by:
            rows.append([a, *(fmt(mean(v) * 1e3 if (v := [b[s]["p50"] for b in by if b.get(s)]) else None)
                              for s in names)])
    return table([f"{level} 的 TPOT P50 ms", *names], rows) if rows else []


def boxed(text):
    """The last \\boxed{...}, braces balanced, spaces dropped."""
    at = text.rfind("\\boxed{")
    if at < 0:
        return None
    depth, start = 0, at + 7
    for i in range(start - 1, len(text)):
        depth += (text[i] == "{") - (text[i] == "}")
        if depth == 0:
            return re.sub(r"\s", "", text[start:i])
    return None


def compare_outputs(rows, ref):
    """Greedy decoding: every arm should write what the reference wrote, up to the numeric noise stock_b shows."""
    both = [(rows[i], ref[i]) for i in sorted(rows.keys() & ref.keys()) if "error" not in rows[i] and "error" not in ref[i]]
    if not both:
        return None
    first = [next((i for i, (x, y) in enumerate(zip(a["tokens"], b["tokens"])) if x != y),
                  min(len(a["tokens"]), len(b["tokens"]))) for a, b in both if a["tokens"] != b["tokens"]]
    answers = [(boxed(a["text"]), boxed(b["text"])) for a, b in both if b["source"] in ("gsm8k", "math")]
    answers = [(x, y) for x, y in answers if y is not None]
    return {"n": len(both), "same": sum(a["tokens"] == b["tokens"] for a, b in both),
            "first": sorted(first)[len(first) // 2] if first else None,
            "answers": len(answers), "same_answers": sum(x == y for x, y in answers),
            "by_source": {s: mean(a["tokens"] == b["tokens"] for a, b in both if b["source"] == s)
                          for s in sorted({b["source"] for _, b in both})},
            "length": sum(len(a["tokens"]) for a, _ in both) / sum(len(b["tokens"]) for _, b in both)}


def quality(root, arms):
    outputs, runs, missing = {}, {}, []
    for a in [*arms, "stock_b"]:
        folder = Path(root) / "quality" / a
        if not (folder / "done").exists():
            missing.append(f"quality {a}：没有结果")
            continue
        runs[a] = json.loads((folder / "quality.json").read_text(encoding="utf-8"))
        with gzip.open(folder / "quality.requests.jsonl.gz", "rt", encoding="utf-8") as f:
            outputs[a] = {r["id"]: r for r in map(json.loads, f)}
        if runs[a]["failed"]:
            missing.append(f"quality {a}：{runs[a]['failed']} 个请求失败")
    setups = {a: setup(r) for a, r in runs.items()}
    missing += [f"quality {a}：配置与 stock 不同" for a, s in setups.items() if s != setups.get("stock", s)]
    rows = []
    for a in runs:
        if a != "stock" and "stock" in outputs and (c := compare_outputs(outputs[a], outputs["stock"])):
            rows.append([a, str(c["n"]), f"{c['same'] / c['n']:.1%}", fmt(c["first"], 0),
                         "，".join(f"{s} {v:.0%}" for s, v in c["by_source"].items()),
                         f"{c['same_answers']}/{c['answers']}", f"{c['length']:.3f}", str(runs[a]["truncated"])])
    out = table(["与 stock 比", "条数", "逐 token 相同", "首个分歧位置（中位）", "分来源逐 token 相同", "数学答案相同", "总长度比", "到长度上限"], rows)
    rows = []
    for a in PRUNED:
        if a in runs:
            head = (runs[a]["window"] or {}).get("head")
            if not runs[a]["prune"].get("audit") or not head:
                missing.append(f"quality {a}：没有核对结果")
                continue
            rows.append([a, str(head["slots"]), str(head["audit_certified_wrong"]),
                         fmt(100 * head["audit_closed_wrong"] / head["closed"] if head["closed"] else None, 1),
                         fmt(100 * head["guess_wrong"] / head["slots"], 1)])
            if head["audit_certified_wrong"]:
                missing.append(f"quality {a}：{head['audit_certified_wrong']} 个直接确定的位置与完整头不同，实现有错")
    return out + table(["方法", "核对的位置数", "直接确定但与完整头不同", "门控关闭时与完整头不同 %", "图内猜测被改写 %"], rows), missing


def curves(runs, arms, levels):
    """TPOT P95 over throughput, one line per arm. Written by hand: the environment has no matplotlib."""
    lines = {a: [(average(runs[a, c], "tok_s"), average(runs[a, c], "tpot_p95")) for c in levels if (a, c) in runs]
             for a in arms}
    lines = {a: [p for p in v if None not in p] for a, v in lines.items()}
    points = [p for v in lines.values() for p in v]
    if not points:
        return None
    w, h, left, bottom = 760, 460, 70, 50
    top_x, top_y = 1.05 * max(p[0] for p in points), 1.05 * max(p[1] for p in points)
    xy = lambda p: (left + p[0] / top_x * (w - left - 130), h - bottom - p[1] / top_y * (h - bottom - 20))  # noqa: E731
    color = dict(zip(ARMS, ["#1f5fbf", "#b07d00", "#2b8a3e", "#d1322d"]))
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" font-family="sans-serif" font-size="12">',
           f'<rect width="{w}" height="{h}" fill="#fff"/>']
    for i in range(6):
        x, y = xy((top_x * i / 5, 0))[0], xy((0, top_y * i / 5))[1]
        out += [f'<line x1="{left}" x2="{w - 130}" y1="{y:.0f}" y2="{y:.0f}" stroke="#e5e5e5"/>',
                f'<text x="{left - 6}" y="{y + 4:.0f}" text-anchor="end">{top_y * i / 5:.1f}</text>',
                f'<text x="{x:.0f}" y="{h - bottom + 18}" text-anchor="middle">{top_x * i / 5:.0f}</text>']
    for i, (a, v) in enumerate((a, v) for a, v in lines.items() if v):
        path = " ".join(f"{x:.1f},{y:.1f}" for x, y in map(xy, v))
        out += [f'<polyline points="{path}" fill="none" stroke="{color[a]}" stroke-width="2"/>',
                *(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{color[a]}"/>' for x, y in map(xy, v)),
                f'<text x="{w - 120}" y="{40 + 18 * i}" fill="{color[a]}">{a}</text>']
    return "\n".join([*out, f'<text x="{(w - 60) / 2}" y="{h - 10}" text-anchor="middle">token/s</text>',
                      f'<text x="{left}" y="14">TPOT P95 (ms)</text></svg>'])


def ordered(names):
    return sorted(set(names), key=ARMS.index)


def report(root, slos=()):
    root = Path(root)
    speed, opened = load_stage(root, "speed", "c"), load_stage(root, "open", "f")
    by_load = lambda x: float(x[1:])  # noqa: E731
    out, missing = [], []
    levels = sorted({c for _, c in speed}, key=by_load)
    reps = sorted({r for v in speed.values() for r in v})
    if len(reps) < 3:
        missing.append(f"speed：只有 {len(reps)} 轮，至少要 3 轮才能下结论")
    missing += check(speed, ARMS, levels, reps, "speed") if speed else []
    arms = ordered(a for a, _ in speed)
    if speed:
        changes = ("tok_s", "tpot_p95", "ttft_p95", "e2e_p95", "step_ms", "accept_len")
        out += ["## 1. 固定并发", "", *change_tables(speed, arms, levels, "并发", changes),
                "全部指标（各轮均值）", "", *main_table(speed, arms, levels, "并发"),
                "各位置的接受比例 %（占全部块；所有并发与轮次平均）", "", *slot_table(speed, arms, levels),
                *(line for level in levels for line in source_table(speed, arms, level)),
                "## 2. 饱和吞吐（单独一项）", "",
                "实测各并发中的最高点；延迟上限要每一轮都满足。单位 token/秒，括号内是取到该值的并发和相对 `stock` 的变化。", "", *capacity_table(speed, arms, levels, slos)]
        if svg := curves(speed, arms, levels):
            (root / "curves.svg").write_text(svg, encoding="utf-8")
            out += ["![吞吐与 TPOT P95](curves.svg)", ""]
    if opened:
        rates = sorted({c for _, c in opened}, key=by_load)
        open_reps = sorted({r for v in opened.values() for r in v})
        missing += check(opened, ARMS, rates, open_reps, "open")
        if len(open_reps) < 3:
            missing.append(f"open：只有 {len(open_reps)} 轮")
        arms_open = ordered(a for a, _ in opened)
        behind = [f"{a} {c}" for (a, c), v in sorted(opened.items())
                  if any(r["window"] and not r["window"]["keeps_up"] for r in v.values())]
        out += ["## 3. 相同到达率下的延迟", "", "f0.7 = stock 最大请求吞吐的 70%，泊松到达，同一轮各方法到达时刻相同；延迟从应到时刻算起。", "",
                *change_tables(opened, arms_open, rates, "到达率", ("tpot_p95", "ttft_p95", "e2e_p95")),
                *([f"跟不上到达率（延迟会随时间增长）：{'、'.join(behind)}", ""] if behind else []),
                *main_table(opened, arms_open, rates, "到达率")]
    else:
        missing.append("open：没有结果")
    text, lacking = quality(root, ARMS)
    missing += lacking
    out += ["## 4. 输出是否一致", "", "贪心解码理论上各方法输出相同；`stock_b` 是同一配置再跑一次，它与 `stock` 的差别就是噪声。"
            "数据没有标准答案，数学题比的是与 `stock` 的最终答案是否一致；代码题没有测试用例，正确率无法评测，只看是否逐 token 相同。", "", *text]
    notes = ["稳态窗口：第 C 个请求完成 → 最后一个请求发出；token 按到达时刻计入，延迟只算窗口内发出的请求。",
             "四组都是同一 draft 的投机解码：`stock` = 正常马尔可夫头；`top8` = vLLM 自带的前 8 截断；"
             "`prune` = 只剪枝（能直接确定的位置不走头，无损）；`prune_gate` = 剪枝 + 门控。",
             "「直接确定」= 前 8 名加偏置后的最大值大于第 9 名 + 最大偏置。「实算完整头」含猜错后重算的行。",
             "「每步补算」是图外完整头的墙钟时间；「每步记账」是评测自己的统计开销，只有剪枝组有，已算在它们的耗时里。", ""]
    head = ["# Qwen3-4B 每块 7 词：剪枝马尔可夫头评测", "",
            f"## 缺口（{len(missing)}）" if missing else "没有缺口。", "", *(f"- {m}" for m in missing), "", *notes]
    (root / "report.md").write_text("\n".join(head + out), encoding="utf-8")
    with open(root / "levels.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["stage", "level", "rep", "arm", *METRICS])
        for stage, runs in (("speed", speed), ("open", opened)):
            for (a, c), v in sorted(runs.items()):
                writer.writerows([stage, c, rep, a, *(value(r, m) for m in METRICS)] for rep, r in v.items())
    return missing


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--slo", type=float, nargs="*", default=[], help="TPOT P95 limits in ms")
    ap.add_argument("--rates", help="only print the open-loop rates: these fractions of stock's best request rate")
    args = ap.parse_args()
    if args.rates:
        speed_runs = load_stage(args.root, "speed", "c")
        best = max((average(v, "req_s") or 0 for (a, _), v in speed_runs.items() if a == "stock"), default=0)
        if not best:
            sys.exit("no stock speed runs")
        print(*(f"f{x}={float(x) * best:.4f}" for x in args.rates.split()))
        sys.exit()
    gaps = report(args.root, args.slo)
    print(f"{args.root}/report.md, {len(gaps)} gaps")
    sys.exit(bool(gaps))
