"""Tables from a ``bpd.probe.collect`` run (markdown on stdout).

    python -m bpd.probe.report runs/probe/val.npz [--tokenizer /path/Qwen3-4B]

Slots count only when the DSpark chain drafted every earlier slot of the block correctly
("reached"), so the Markov head conditions on the true previous token and the slot can still
change the accepted length. Base = backbone argmax, final = after the Markov head.

1. per slot: how often the head changes the base top-1, the top-1 probability before/after when
   it does not, and where the new top-1 sat in the base ranking when it does
2. per slot: both right / fixed (base wrong, final right) / broken (base right, final wrong) /
   both wrong
3. accepted length when the head is applied only below a base-margin threshold
4. change / fix / break rates by base margin, previous slot's base margin, token class of the
   reference token (needs --tokenizer), language and task
5. the full chain: accepted-length histogram, rank and class of the reference token where it
   stops, a per-slot top-k bound, and mean accepted length by anchor offset, language and task
"""

from __future__ import annotations

import argparse
import json
import unicodedata
from pathlib import Path

import numpy as np

MARGIN_BINS = [0, 0.1, 0.3, 0.6, 0.9, 1.0001]
RANK_BINS = [(2, 2), (3, 4), (5, 16), (17, 256), (257, 10**9)]       # 1-based rank in the base distribution


def pct(a) -> str:
    return f"{100 * float(np.mean(a)):.1f}" if np.size(a) else "-"


def bucket(x: np.ndarray, bins) -> np.ndarray:
    return np.clip(np.digitize(x, bins) - 1, 0, len(bins) - 2)


def token_classes(tokenizer_path: str, vocab: int) -> tuple[np.ndarray, list[str]]:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_path)
    names = ["word-start", "word-cont", "newline/space", "punct", "digit", "CJK/kana/hangul", "other"]
    cls = np.full(vocab, 6, dtype=np.int8)
    for i in range(min(vocab, len(tok))):
        s = tok.decode([i])
        core = s.strip()
        if "�" in s:                  # byte piece of a multi-byte character
            c = 6
        elif not core:
            c = 2
        elif core[0].isdigit():
            c = 4
        elif unicodedata.category(core[0]).startswith(("P", "S")):
            c = 3
        elif any(n in unicodedata.name(core[0], "") for n in ("CJK", "HIRAGANA", "KATAKANA", "HANGUL")):
            c = 5
        elif core[0].isalpha():
            c = 0 if s[0] in " \n\t" else 1
        else:
            c = 6
        cls[i] = c
    return cls, names


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--tokenizer")
    args = ap.parse_args()
    d = dict(np.load(args.run))
    meta = json.loads(args.run.with_suffix(".json").read_text(encoding="utf-8"))
    n, gates = meta["block"], meta["gates"]
    y, bt, ft = d["y"], d["b_top"], d["f_top"]
    b_ok, f_ok, changed = bt == y, ft == y, bt != ft
    reached = np.concatenate([np.ones((len(y), 1), bool), np.cumprod(f_ok, 1)[:, :-1].astype(bool)], 1)
    margin = d["b_p1"].astype(np.float32) - d["b_p2"].astype(np.float32)

    print(f"# Markov head probe: {args.run.name}\n")
    print(f"blocks {len(y)}, block size {n}, records {len(meta['records'])}, "
          f"anchors dropped as inconsistent {meta['dropped_inconsistent']}\n")

    slot = np.broadcast_to(np.arange(n), y.shape)
    rows = [(str(i + 1), reached & (slot == i)) for i in range(n)] + [("all", reached)]

    print("## 1. Does the head change the base top-1 (reached slots)\n")
    rank_cols = [(f"changed: base #{a}" if a == b else f"changed: base #{a}-{b}") if b < 10**9 else f"changed: base #>={a}" for a, b in RANK_BINS]
    print("| slot | n | changed % | unchanged: base p1 | unchanged: final p1 | " + " | ".join(rank_cols) + " |")
    print("|---" * (5 + len(RANK_BINS)) + "|")
    for name, m in rows:
        un, r = m & ~changed, d["b_rank_f"][m & changed] + 1
        print(f"| {name} | {int(m.sum())} | {pct(changed[m])} | {d['b_p1'][un].astype(np.float32).mean():.3f} | "
              f"{d['f_p1'][un].astype(np.float32).mean():.3f} | "
              + " | ".join(pct((r >= a) & (r <= b)) for a, b in RANK_BINS) + " |")

    print("\n## 2. Right / fixed / broken (reached slots, % of n)\n")
    print("| slot | n | both right | fixed | broken | both wrong | base acc | final acc |")
    print("|---" * 8 + "|")
    for name, m in rows:
        bo, fo = b_ok[m], f_ok[m]
        print(f"| {name} | {int(m.sum())} | {pct(bo & fo)} | {pct(~bo & fo)} | {pct(bo & ~fo)} | {pct(~bo & ~fo)} | "
              f"{pct(bo)} | {pct(fo)} |")

    print("\n## 3. Head applied only where base margin < threshold\n")
    print("| threshold | slots with head % | mean accepted length |")
    print("|---|---|---|")
    for j, g in enumerate(gates):
        print(f"| {g} | {100 * d['n_gated'][:, j].sum() / y.size:.1f} | {d['acc'][:, j].mean():.3f} |")

    print("\n## 4. Where the head acts (reached slots)\n")
    groups: dict[str, tuple[np.ndarray, list[str]]] = {
        "base margin": (bucket(margin, MARGIN_BINS), [f"[{a}, {b:.1f})" for a, b in zip(MARGIN_BINS, MARGIN_BINS[1:])]),
    }
    prev = np.concatenate([np.full((len(y), 1), len(MARGIN_BINS) - 1), bucket(margin, MARGIN_BINS)[:, :-1]], 1)
    groups["previous slot base margin"] = (prev, groups["base margin"][1] + ["(anchor)"])
    if args.tokenizer:
        cls, names = token_classes(args.tokenizer, int(y.max()) + 1)
        groups["reference token class"] = (cls[y], names)
    recs = meta["records"]
    for key in ("lang", "task"):
        vals = sorted({r[key] for r in recs})
        per_rec = np.array([vals.index(r[key]) for r in recs])
        groups[key] = (np.repeat(per_rec[d["rec"]][:, None], n, 1), vals)
    for title, (g, names) in groups.items():
        print(f"\n### {title}\n")
        print("| value | n | changed % | fixed % | broken % | net % | base acc | final acc |")
        print("|---" * 8 + "|")
        for k, name in enumerate(names):
            m = reached & (g == k)
            if not m.any():
                continue
            bo, fo = b_ok[m], f_ok[m]
            net = float(np.mean(~bo & fo) - np.mean(bo & ~fo))
            print(f"| {name} | {int(m.sum())} | {pct(changed[m])} | {pct(~bo & fo)} | {pct(bo & ~fo)} | "
                  f"{100 * net:+.1f} | {pct(bo)} | {pct(fo)} |")

    stop_report(d, meta, n, groups.get("reference token class"))


def rank_bucket_cols(r: np.ndarray) -> str:
    """r: 1-based ranks -> percentages per STOP_RANK_BINS."""
    return " | ".join(pct((r >= a) & (r <= b)) for a, b in STOP_RANK_BINS)


STOP_RANK_BINS = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 32), (33, 10**9)]
POS_BINS = [0, 16, 64, 256, 10**9]


def stop_report(d: dict, meta: dict, n: int, cls_names) -> None:
    """Section 5: accepted length of the full DSpark chain and the slot where it stops."""
    y, f_ok = d["y"], d["f_top"] == d["y"]
    acc = np.cumprod(f_ok, 1).sum(1)                         # accepted draft tokens per block (0..n)
    rows = np.arange(len(y))
    stopped = acc < n
    s = np.minimum(acc, n - 1)                               # slot index of the first miss

    print("\n## 5. Where the DSpark chain stops\n")
    print(f"mean accepted draft tokens {acc.mean():.3f} (+1 bonus token = {acc.mean() + 1:.3f} per verify)\n")
    print("| accepted | " + " | ".join(str(k) for k in range(n + 1)) + " |")
    print("|---" * (n + 2) + "|")
    print("| blocks % | " + " | ".join(pct(acc == k) for k in range(n + 1)) + " |")

    print("\n### rank of the reference token at the stop slot (1-based; final = with Markov head)\n")
    print("| distribution | n | " + " | ".join(f"#{a}" if a == b else (f"#{a}-{b}" if b < 10**9 else f"#>={a}")
                                         for a, b in STOP_RANK_BINS) + " |")
    print("|---" * (2 + len(STOP_RANK_BINS)) + "|")
    for key, name in (("f_rank_y", "final"), ("b_rank_y", "base")):
        r = d[key][rows, s][stopped].astype(np.int64) + 1
        print(f"| {name} | {int(stopped.sum())} | {rank_bucket_cols(r)} |")

    print("\n### accepted length if every slot accepted the reference token at final rank <= k\n")
    print("Approximate: after a slot where the reference is not top-1, the next slot's ranks were "
          "computed with the chain's own (wrong) previous token, so this underestimates a real tree.\n")
    print("| k | mean accepted | blocks reaching all slots % |")
    print("|---|---|---|")
    for k in (1, 2, 4, 8):
        a = np.cumprod(d["f_rank_y"] < k, 1).sum(1)
        print(f"| {k} | {a.mean():.3f} | {pct(a == n)} |")

    if cls_names is not None:
        cls, names = cls_names
        print("\n### class of the reference token at the stop slot vs all reached slots\n")
        reached = np.concatenate([np.ones((len(y), 1), bool), np.cumprod(f_ok, 1)[:, :-1].astype(bool)], 1)
        c_stop = cls[rows, s][stopped]
        print("| class | share of stops % | share of reached slots % | miss rate when reached % |")
        print("|---|---|---|---|")
        for k, name in enumerate(names):
            m = reached & (cls == k)
            if not m.any():
                continue
            print(f"| {name} | {pct(c_stop == k)} | {pct(cls[reached] == k)} | {pct(~f_ok[m])} |")

    recs = meta["records"]
    rec = d["rec"]
    pos = d["pos"].astype(np.int64)
    last = np.zeros(int(rec.max()) + 1, dtype=np.int64)
    np.maximum.at(last, rec, pos)
    to_end = last[rec] - pos                                  # anchors before the last consistent anchor
    by: dict[str, tuple[np.ndarray, list[str]]] = {
        "anchor offset in response": (bucket(pos, POS_BINS), ["0-15", "16-63", "64-255", ">=256"]),
        "anchor distance to the last anchor of its response": (bucket(to_end, POS_BINS),
                                                               ["0-15", "16-63", "64-255", ">=256"]),
    }
    for key in ("lang", "task"):
        vals = sorted({r[key] for r in recs})
        by[key] = (np.array([vals.index(r[key]) for r in recs])[rec], vals)
    for title, (g, names) in by.items():
        print(f"\n### mean accepted length by {title}\n")
        print("| value | blocks | mean accepted | accepted 0 % | accepted all % |")
        print("|---|---|---|---|---|")
        for k, name in enumerate(names):
            m = g == k
            if m.any():
                print(f"| {name} | {int(m.sum())} | {acc[m].mean():.3f} | {pct(acc[m] == 0)} | {pct(acc[m] == n)} |")


if __name__ == "__main__":
    main()
