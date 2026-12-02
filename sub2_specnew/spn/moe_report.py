"""Join the latency runs and the routing run into one table (markdown on stdout).

    python -m spn.moe_report runs/moe --dense latency_dense.json --moe latency_moe.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--dense", default="latency_dense.json")
    ap.add_argument("--moe", default="latency_moe.json")
    args = ap.parse_args()
    dense = json.loads((args.run / args.dense).read_text("utf-8"))
    moe = json.loads((args.run / args.moe).read_text("utf-8"))
    rout_p = args.run / "routing.json"
    rout = json.loads(rout_p.read_text("utf-8")) if rout_p.exists() else None
    ns = sorted({int(k.split("_")[1]) for k in moe["results"]})

    def cell(r, kind, n):
        v = r["results"].get(f"{kind}_{n}")
        return f"{v['median_ms']:.1f} ({v['ratio_to_first']:.2f}x)" if v else "-"

    print(f"# verify latency, prefix {moe['prefix']} cached; median ms (ratio to N={ns[0]})\n")
    print(f"dense: {Path(dense['model']).name}; MoE: {Path(moe['model']).name}\n")
    hdr = "| N | dense, text | MoE, text | MoE, random ids |"
    if rout:
        hdr += f" MoE distinct experts per layer over N consecutive response tokens (of {rout['experts']}) |"
    print(hdr)
    print("|---" * (hdr.count("|") - 1) + "|")
    for n in ns:
        row = f"| {n} | {cell(dense, 'text', n)} | {cell(moe, 'text', n)} | {cell(moe, 'random', n)} |"
        if rout:
            u = rout["union"].get(f"consecutive_{n}")
            row += f" {u:.1f} |" if u is not None else " - |"
        print(row)


if __name__ == "__main__":
    main()
