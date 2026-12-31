"""Compare verification-length policies offline, on the same steps and the same engine speed curves.

    PYTHONPATH=. python scripts/eval_conf_sched.py --eval-dir D/test --head dspark=runs/conf/dspark/best_calibrated.pt \
        --head prune=runs/conf/prune_only/best_calibrated.pt --out-json report.json --out-md report.md

The blocks of the collected test set are dealt into steps of R concurrent requests. Policies: every block in full, every
fixed length, each head through DSpark's Algorithm 1, and an oracle that knows the accepted lengths.

  tokens_per_ms         mean over the steps of (tokens of the step / its time), what Algorithm 1 maximises step by step.
                        No policy can beat the oracle here.
  tokens_per_ms_pooled  all tokens / all time. The oracle is not a bound for this one: it optimises each step alone.
  tau                   tokens per request and step, 1 + min(L*, l): the accepted draft tokens and the target's own one
  accepted_draft        min(L*, l) alone
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from scripts.train_conf_heads import (HEADS, estimated_hidden_bytes, load_cache, load_meta, load_shards, needs_hidden,
                                      predict_survival, predict_survival_from_dir)
from tsd.conf_sched import (SPS_PRESETS, SPSProfile, compute_survival_metrics, oracle_batches, realized, schedule_batches,
                            sps_curve)

COLUMNS = (("tokens_per_ms", "tokens/ms"), ("speedup", "vs full"), ("oracle_gap_closed", "gap closed"),
           ("tokens_per_ms_pooled", "pooled tokens/ms"), ("speedup_pooled", "pooled vs full"),
           ("verified", "verified l"), ("tau", "tau = 1+min(L*,l)"),
           ("accepted_draft", "accepted min(L*,l)"), ("wasted", "wasted l-min(L*,l)"))


def load_profiles(presets: str, table: str | Path | None) -> dict[str, SPSProfile]:
    """The named presets, plus the curves of a JSON file: {tokens: steps_per_ms},
    {"unit": ..., "table": {tokens: value}}, or several as {name: {"unit": ..., "table": {tokens: value}}}."""
    profiles = {name: SPS_PRESETS[name] for name in (s.strip() for s in presets.split(",")) if name}
    if table:
        spec = json.loads(Path(table).read_text())
        if "table" in spec and isinstance(spec["table"], dict):
            spec = {Path(table).stem: spec}
        elif not all(isinstance(v, dict) for v in spec.values()):
            spec = {Path(table).stem: {"table": spec}}
        for name, s in spec.items():
            profiles[name] = SPSProfile.from_table({int(k): v for k, v in s["table"].items()}, s.get("unit", "steps_per_ms"))
    if not profiles:
        raise ValueError("no speed curve given")
    return profiles


def policy_lengths(l_star: torch.Tensor, survival: dict[str, torch.Tensor], n: int, sps: torch.Tensor,
                   early_stop: str) -> dict[str, torch.Tensor]:
    """Lengths [G, R] of every policy; l_star [G, R], survival {head: [G, R, N]}."""
    out = {"fixed_full": torch.full_like(l_star, n), **{f"fixed_{k}": torch.full_like(l_star, k) for k in range(n)}}
    for name, q in survival.items():
        if early_stop in ("true", "both"):
            out[name] = schedule_batches(q, sps, True)[0]
        if early_stop in ("false", "both"):
            out[f"{name} (no early stop)"] = schedule_batches(q, sps, False)[0]
    out["oracle"] = oracle_batches(l_star, n, sps)
    return out


def score(lengths: dict[str, torch.Tensor], l_star: torch.Tensor, sps: torch.Tensor) -> dict[str, dict[str, float]]:
    rows = {}
    for name, l in lengths.items():
        tokens, rate = realized(l, l_star, sps)
        hit = torch.minimum(l, l_star).double()
        rows[name] = dict(tokens_per_ms=(tokens * rate).mean().item(),
                          tokens_per_ms_pooled=(tokens.sum() / (1 / rate).sum()).item(),
                          verified=l.double().mean().item(), tau=1 + hit.mean().item(), accepted_draft=hit.mean().item(),
                          wasted=(l - hit).mean().item(), wasted_total=int((l - hit).sum()))
    full, oracle = rows["fixed_full"]["tokens_per_ms"], rows["oracle"]["tokens_per_ms"]
    full_pooled = rows["fixed_full"]["tokens_per_ms_pooled"]
    for r in rows.values():
        r["speedup"] = r["tokens_per_ms"] / full
        r["speedup_pooled"] = r["tokens_per_ms_pooled"] / full_pooled
        # without a gap: 1 for matching the oracle, 0 for falling behind it
        r["oracle_gap_closed"] = ((r["tokens_per_ms"] - full) / (oracle - full) if oracle - full > 1e-12
                                  else float(oracle - r["tokens_per_ms"] <= 1e-12))
    return rows


def evaluate(eval_dir: str | Path, heads: dict[str, str | Path], concurrencies: list[int], profiles: dict[str, SPSProfile],
             *, early_stop: str = "true", only_full_valid: bool = True, seed: int = 42, device: str = "auto",
             max_ram_gb: float = 2.0) -> dict:
    """heads: {name: checkpoint}. ``results`` is nested by curve, R, source ("ALL" first) and policy."""
    reserved = [h for h in heads if h == "oracle" or h.startswith("fixed_")]
    if reserved:
        raise ValueError(f"head names {reserved} are taken by built-in policies")
    device = "cuda" if device == "auto" and torch.cuda.is_available() else device.replace("auto", "cpu")
    ckpts = {name: torch.load(path, map_location="cpu", weights_only=True) for name, path in heads.items()}
    models = {name: HEADS[c["arch"]].from_ckpt_dict(c, device) for name, c in ckpts.items()}
    need_h = any(needs_hidden(m) for m in models.values())
    meta = load_meta(eval_dir)
    if need_h and not meta["save_hidden"]:
        raise ValueError(f"{eval_dir} was collected without hidden states, which at least one head needs")
    stream_eval = need_h and estimated_hidden_bytes(meta) > int(max_ram_gb * (1024 ** 3))
    data = load_shards(eval_dir, meta["shards"], need_h and not stream_eval, total_blocks=meta["num_blocks"])
    n = meta["block_size"]
    shape = {**{k: meta[k] for k in ("block_size", "hidden_size", "markov_rank")}, "prune_dim": len(meta["prune_feats"])}
    for name, m in models.items():
        # the heads on the pruning features alone have no hidden_size or markov_rank to compare
        keys = ("block_size", "hidden_size", "markov_rank") if "hidden_size" in m.config else ("block_size", "prune_dim")
        if any(m.config[k] != shape[k] for k in keys):
            raise ValueError(f"head {name} was trained for another draft")

    keep = data["valid"].all(1) if only_full_valid else torch.ones(len(data["valid"]), dtype=torch.bool)
    idx = keep.nonzero()[:, 0]
    if not len(idx):
        raise ValueError("no complete block in the evaluation data")
    l_star, valid, z = data["l_star"][idx].long(), data["valid"][idx], data["z_surv"][idx]
    sources = [data["sources"][i] for i in idx.tolist()]
    survival = {name: (predict_survival_from_dir(m, meta, eval_dir, idx, device) if stream_eval and needs_hidden(m)
                       else predict_survival(m, meta, data, idx, device)) for name, m in models.items()}

    buckets = {"ALL": torch.arange(len(idx))}
    names = sorted(set(sources))
    if len(names) > 1:
        code = torch.tensor([names.index(s) for s in sources])
        if "ALL" in names:
            raise ValueError("a source is called ALL")
        buckets.update({s: (code == i).nonzero()[:, 0] for i, s in enumerate(names)})
    # One shuffle per bucket: the concurrent requests of a step come from different responses, and every policy, head and
    # curve sees the same steps.
    buckets = {b: i[torch.randperm(len(i), generator=torch.Generator().manual_seed(seed))] for b, i in buckets.items()}

    report = dict(
        eval_dir=str(eval_dir), block_size=n, concurrencies=concurrencies, early_stop=early_stop, seed=seed,
        blocks=dict(total=len(keep), used=len(idx), dropped_incomplete=len(keep) - len(idx),
                    dropped_share=1 - len(idx) / len(keep), by_source={b: len(i) for b, i in buckets.items()}),
        heads={name: dict(path=str(heads[name]), arch=m.arch, temperatures=m.temperatures.tolist(),
                          metrics={b: compute_survival_metrics(survival[name][i], z[i], valid[i]) for b, i in buckets.items()})
               for name, m in models.items()},
        results={}, skipped=[])
    for curve, profile in profiles.items():
        report["results"][curve] = {}
        for r in concurrencies:
            sps, by_bucket = sps_curve(profile, r, n), {}
            for b, i in buckets.items():
                g = len(i) // r
                if not g:
                    report["skipped"].append(dict(curve=curve, concurrency=r, source=b, reason=f"only {len(i)} blocks"))
                    continue
                i = i[:g * r]
                ls = l_star[i].view(g, r)
                lengths = policy_lengths(ls, {k: q[i].view(g, r, n) for k, q in survival.items()}, n, sps, early_stop)
                by_bucket[b] = dict(steps=g, unused_blocks=len(buckets[b]) - g * r, policies=score(lengths, ls, sps))
            if by_bucket:
                report["results"][curve][str(r)] = by_bucket
    if not any(report["results"].values()):
        raise ValueError(f"{len(idx)} blocks are too few for every requested concurrency")
    return report


def to_markdown(report: dict) -> str:
    b = report["blocks"]
    lines = ["# Verification-length policies", "",
             f"{b['used']} of {b['total']} blocks of {report['block_size']} tokens ({b['dropped_incomplete']} incomplete ones "
             f"dropped, {b['dropped_share']:.1%}).", "",
             "tokens/ms is the mean over steps; the oracle bounds it. Pooled tokens/ms (all tokens / all time) has no such "
             "bound. tau counts the target's own token of each step, accepted min(L*,l) does not.", ""]
    if report["heads"]:
        lines += ["## Heads", "", "| head | source | slot | n | ECE | AUROC | Brier | NLL |", "|---|---|---|---|---|---|---|---|"]
        for name, h in report["heads"].items():
            for source, m in h["metrics"].items():
                s, mean = m["per_slot"], m["macro"]
                rows = [("mean", sum(s["n"]), mean["ece"], mean["auroc"], mean["brier"], mean["nll"])]
                rows += [(i, *(s[k][i] for k in ("n", "ece", "auroc", "brier", "nll"))) for i in range(len(s["n"]))]
                lines += [f"| {name} | {source} | {r[0]} | {r[1]} | " + " | ".join(f"{v:.4f}" for v in r[2:]) + " |"
                          for r in rows]
        lines.append("")
    for curve, by_r in report["results"].items():
        for r, by_bucket in by_r.items():
            for source, res in by_bucket.items():
                lines += [f"## {curve}, R = {r}, {source} ({res['steps']} steps)", "",
                          "| policy | " + " | ".join(t for _, t in COLUMNS) + " | wasted total |",
                          "|---" * (len(COLUMNS) + 2) + "|"]
                lines += [f"| {name} | " + " | ".join(f"{row[k]:.4f}" for k, _ in COLUMNS) + f" | {row['wasted_total']} |"
                          for name, row in res["policies"].items()]
                lines.append("")
    if report["skipped"]:
        lines += ["## Skipped", ""] + [f"- {s['curve']}, R = {s['concurrency']}, {s['source']}: {s['reason']}"
                                       for s in report["skipped"]] + [""]
    return "\n".join(lines)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--head", action="append", default=[], metavar="NAME=PATH", help="repeatable")
    ap.add_argument("--concurrencies", default="1,2,4,8,16,32,64")
    ap.add_argument("--sps-preset", default="", help=f"comma-separated, of {', '.join(SPS_PRESETS)}; all of them if "
                                                     "neither this nor --sps-json is given")
    ap.add_argument("--sps-json", type=Path)
    ap.add_argument("--early-stop", choices=("true", "false", "both"), default="true")
    ap.add_argument("--only-full-valid", action=argparse.BooleanOptionalAction, default=True,
                    help="leave out the blocks that run past the end of their response")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto", help="cpu, cuda or auto")
    ap.add_argument("--out-json", type=Path)
    ap.add_argument("--out-md", type=Path)
    args = ap.parse_args(argv)
    heads = [h.split("=", 1) for h in args.head]
    if any(len(h) != 2 for h in heads) or len({h[0] for h in heads}) != len(heads):
        ap.error("--head takes NAME=PATH with distinct names")
    args.head = dict(heads)
    return args


def main(argv=None) -> dict:
    args = parse_args(argv)
    presets = args.sps_preset or ("" if args.sps_json else ",".join(SPS_PRESETS))
    report = evaluate(args.eval_dir, args.head, [int(r) for r in args.concurrencies.split(",")],
                      load_profiles(presets, args.sps_json), early_stop=args.early_stop,
                      only_full_valid=args.only_full_valid, seed=args.seed, device=args.device)
    text = to_markdown(report)
    for path, content in ((args.out_json, json.dumps(report, indent=2, allow_nan=False) + "\n"), (args.out_md, text)):
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
    if not args.out_md:
        print(text)
    return report


if __name__ == "__main__":
    main()
