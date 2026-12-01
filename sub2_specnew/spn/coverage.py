"""Coverage of the target's next greedy tokens by fixed-size candidate pools.

    python -m spn.coverage --model Qwen/Qwen3-4B --run runs/coverage

Setting. At response position i the target has produced hidden states for every
token so far and has emitted r_i (known). Each pool is a set of at most K token ids
(r_i itself never counted) built from the states at position i only. For the next
D tokens r_{i+1} .. r_{i+D} of the greedy response we report:

  recall[j]  share of positions with r_{i+1+j} in the pool
  chain[j]   share of positions with r_{i+1} .. r_{i+1+j} all in the pool
  tau        1 + sum_j chain[j]

Pools (``--pools``):
  final    top-K of the final logits
  ortho    top-K of W_U r, r = final normed state minus its projection on W_U[r_i]
           and on the top-``--ortho-top`` rows of W_U with cosine > ``--ortho-cos`` to it
  scan     for every layer l in ``--scan-layers``: top-K of lm_head(norm(h_l)) (``Lxx``),
           and top-K/2 of it plus top-K/2 of the final logits (``Lxx+final``)
  ridge    linear maps fitted in closed form on calibration responses from
           [norm(h_m); final normed state; E[r_i]] (m = ``--ridge-layer``) to the final
           normed states one and two positions later; pool = 24 from the first map,
           20 from the second, 20 from the final logits (quotas scale with K/64);
           ``ridge1`` and ``ridge2`` are the top-K of each map alone
  hybrid   16 final logits + 16 among ids of the prompt and response so far + 12 among
           the ``--freq-size`` most frequent ids of the calibration responses + 20 among
           the ``--probe-clusters`` k-means clusters of W_U rows whose centroids score
           highest; the last three rank by both ridge maps in turn

Ground truth is the target's own greedy response (``enable_thinking=False``), generated
here with batched ``generate`` and cached in the run folder. Calibration uses the
sub1 ``val`` split (no eval prompt is in it), eval uses the sub1 eval sets.
Outputs: ``<run>/coverage.json`` (every pool, every set) and ``<run>/coverage.md``.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import DEFAULT_PROMPTS, group_of, load_calib, load_eval
from .linear import Ridge, spherical_kmeans
from .model_io import generate, hidden_states, load_model
from .pools import Tally, context_mask, coverage, interleave, merge_sources, ortho_residual, topk_ids

ALL_POOLS = ("final", "ortho", "scan", "ridge", "hybrid")


def quota(x: int, k: int) -> int:
    return max(1, round(x * k / 64))


class Scorer:
    """Holds the model pieces every pool needs."""

    def __init__(self, model):
        self.model = model
        self.norm = model.model.norm
        self.lm_head = model.lm_head
        self.w_u = model.lm_head.weight                    # [V, d]
        self.emb = model.model.embed_tokens.weight         # [V, d]
        self.vocab = self.w_u.shape[0]

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.lm_head(x.to(self.w_u.dtype)).float()

    def lens(self, h: torch.Tensor) -> torch.Tensor:
        return self.logits(self.norm(h))

    def features(self, hs: dict, layer: int, tokens: torch.Tensor, n: int) -> torch.Tensor:
        return torch.cat([self.norm(hs[layer][:n]).float(), hs["final"][:n].float(), self.emb[tokens].float()], 1)


@torch.no_grad()
def fit_ridge(args, sc: Scorer, calib: list[dict]) -> tuple[Ridge, torch.Tensor]:
    """Ridge maps and the --freq-size most frequent response ids, from the calibration responses."""
    d = sc.w_u.shape[1]
    ridge = Ridge(3 * d, 2 * d, args.device)
    freq: Counter = Counter()
    dev = sc.w_u.device
    for j, t in enumerate(calib):
        p, r = t["prompt_ids"], t["response_ids"]
        n = len(r)
        freq.update(r)
        if n < 2:
            continue
        hs = hidden_states(sc.model, p + r, [args.ridge_layer], len(p) - 1)   # rows 0..n
        z = hs["final"].float()
        tok = torch.tensor(r[:n - 1], device=dev)
        ridge.add(sc.features(hs, args.ridge_layer, tok, n - 1), torch.cat([z[1:n], z[2:n + 1]], 1))
        if (j + 1) % 50 == 0:
            print(f"  calib {j + 1}/{len(calib)}", flush=True)
    ridge.solve(args.ridge_lambda)
    freq_ids = torch.tensor([i for i, _ in freq.most_common(args.freq_size)], device=dev)
    print(f"  ridge fitted on {ridge.n} positions; {len(freq)} distinct response ids", flush=True)
    return ridge, freq_ids


@torch.no_grad()
def evaluate_one(args, sc: Scorer, t: dict, tally: Tally, ridge: Ridge | None, freq_mask, clusters) -> int:
    p, r = t["prompt_ids"], t["response_ids"]
    n, D, K = len(r) - args.steps, args.steps, args.k
    if n <= 0:
        return 0
    dev = sc.w_u.device
    layers = sorted(set(args.scan_layers) | ({args.ridge_layer} if ridge is not None else set()))
    hs = hidden_states(sc.model, p + r, layers, len(p) - 1)
    rt = torch.tensor(r, device=dev)
    y1 = rt[:n]
    fut = torch.stack([rt[j + 1:j + 1 + n] for j in range(D)], 1)
    z = hs["final"][:n]
    final = sc.logits(z)
    m = K + 8

    def record(name: str, sources: list) -> None:
        pool = merge_sources(sources, K, y1, sc.vocab)
        tally.add((t["set"], name), *coverage(pool, fut))

    def src(scores, q, mask=None):
        ids, valid = topk_ids(scores, m, mask)
        return ids, valid, q

    record("final", [src(final, K)])

    if "ortho" in args.pools:
        top = final.topk(args.ortho_top, dim=1).indices
        wy, wt = sc.w_u[y1].float(), sc.w_u[top].float()
        near = (F.cosine_similarity(wt, wy[:, None], dim=-1) > args.ortho_cos) & (top != y1[:, None])
        basis = torch.cat([wy[:, None], wt], 1)
        mask = torch.cat([torch.ones_like(near[:, :1]), near], 1)
        record("ortho", [src(sc.logits(ortho_residual(z, basis, mask)), K)])

    if "scan" in args.pools:
        for l in args.scan_layers:
            lens = sc.lens(hs[l][:n])
            record(f"L{l:02d}", [src(lens, K)])
            record(f"L{l:02d}+final", [src(lens, K // 2), src(final, K - K // 2)])

    if ridge is not None:
        pred = ridge.predict(sc.features(hs, args.ridge_layer, y1, n))
        d = z.shape[1]
        s1, s2 = sc.logits(pred[:, :d]), sc.logits(pred[:, d:])
        if "ridge" in args.pools:
            record("ridge1", [src(s1, K)])
            record("ridge2", [src(s2, K)])
            record("ridge", [src(s1, quota(24, K)), src(s2, quota(20, K)), src(final, K)])
        if "hybrid" in args.pools:
            assign, cent = clusters
            c1, c2 = pred[:, :d] @ cent.T, pred[:, d:] @ cent.T
            half = max(1, args.probe_clusters // 2)
            picked = torch.cat([c1.topk(half, 1).indices, c2.topk(args.probe_clusters - half, 1).indices], 1)
            cmask = torch.zeros(n, cent.shape[0], dtype=torch.bool, device=dev)
            cmask.scatter_(1, picked, True)

            def both(mask, q):
                a, b = topk_ids(s1, m, mask), topk_ids(s2, m, mask)
                return (*interleave(a, b), q)

            ctx = context_mask(torch.tensor(p, device=dev), rt, n, sc.vocab)
            record("hybrid", [src(final, quota(16, K)), both(ctx, quota(16, K)),
                              both(freq_mask, quota(12, K)), both(cmask[:, assign], K)])
    return n


def write_report(args, summary: dict, run: Path) -> None:
    groups = [g for g in ("arena", "mgsm", "wmt", "all") if g in summary]
    pools = list(summary["all"])
    lines = [f"# coverage, K={args.k}, D={args.steps}", "",
             "tau = 1 + sum of chain; n = positions.", "",
             "| pool | " + " | ".join(f"tau {g}" for g in groups) + " | "
             + " | ".join(f"chain{j + 1} all" for j in range(args.steps)) + " | "
             + " | ".join(f"recall{j + 1} all" for j in range(args.steps)) + " |",
             "|---" * (1 + len(groups) + 2 * args.steps) + "|"]
    for pool in pools:
        a = summary["all"][pool]
        lines.append(f"| {pool} | " + " | ".join(f"{summary[g][pool]['tau']:.3f}" for g in groups) + " | "
                     + " | ".join(f"{c:.3f}" for c in a["chain"]) + " | "
                     + " | ".join(f"{c:.3f}" for c in a["recall"]) + " |")
    lines += ["", "positions: " + ", ".join(f"{g} {summary[g]['final']['n']}" for g in groups)]
    (run / "coverage.md").write_text("\n".join(lines) + "\n", "utf-8")
    print("\n".join(lines))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS, help="sub1 prompt folder")
    ap.add_argument("--run", type=Path, default=Path("runs/coverage"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--sets", nargs="*", default=None, help="eval set name prefixes, e.g. arena mgsm_en")
    ap.add_argument("--per-set", type=int, default=20)
    ap.add_argument("--calib-split", default="val")
    ap.add_argument("--calib-n", type=int, default=200)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--max-prompt", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--pools", default=",".join(ALL_POOLS))
    ap.add_argument("--scan-layers", default=None, help="comma list, 1-based; default every second layer")
    ap.add_argument("--ridge-layer", type=int, default=24)
    ap.add_argument("--ridge-lambda", type=float, default=1e-2)
    ap.add_argument("--ortho-top", type=int, default=5)
    ap.add_argument("--ortho-cos", type=float, default=0.6)
    ap.add_argument("--freq-size", type=int, default=1024)
    ap.add_argument("--clusters", type=int, default=512)
    ap.add_argument("--probe-clusters", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.pools = [s for s in args.pools.split(",") if s]
    bad = set(args.pools) - set(ALL_POOLS)
    if bad:
        ap.error(f"unknown pools {sorted(bad)}")
    return args


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    args.run.mkdir(parents=True, exist_ok=True)
    model, tok = load_model(args.model, args.device)
    n_layers = len(model.model.layers)
    args.scan_layers = ([int(s) for s in args.scan_layers.split(",")] if args.scan_layers
                        else list(range(2, n_layers, 2))) if "scan" in args.pools else []
    if not all(1 <= l <= n_layers for l in args.scan_layers + [args.ridge_layer]):
        raise ValueError(f"layers must be in 1..{n_layers}")
    sc = Scorer(model)
    t0 = time.time()

    print("eval trajectories ...", flush=True)
    eval_recs = load_eval(args.prompts, args.sets, args.per_set)
    eval_traj = generate(model, tok, eval_recs, args.run / "traj_eval.jsonl", args.max_new, args.batch_size,
                         args.max_prompt)

    ridge = freq_mask = clusters = None
    if {"ridge", "hybrid"} & set(args.pools):
        print("calibration trajectories ...", flush=True)
        calib = load_calib(args.prompts, args.calib_split, args.calib_n)
        calib_traj = generate(model, tok, calib, args.run / "traj_calib.jsonl", args.max_new, args.batch_size,
                              args.max_prompt)
        ridge, freq_ids = fit_ridge(args, sc, calib_traj)
        torch.save({**ridge.state_dict(), "freq_ids": freq_ids.cpu()}, args.run / "ridge.pt")
        freq_mask = torch.zeros(sc.vocab, dtype=torch.bool, device=sc.w_u.device)
        freq_mask[freq_ids] = True
    if "hybrid" in args.pools:
        path = args.run / f"kmeans_{args.clusters}.pt"
        if path.exists():
            c = torch.load(path)
            clusters = (c["assign"].to(args.device), c["cent"].to(args.device))
        else:
            print(f"k-means over {sc.vocab} W_U rows, {args.clusters} clusters ...", flush=True)
            clusters = spherical_kmeans(sc.w_u, args.clusters, seed=args.seed)
            torch.save({"assign": clusters[0].cpu(), "cent": clusters[1].cpu()}, path)

    print(f"scoring {len(eval_traj)} responses ...", flush=True)
    tally = Tally(args.steps)
    total = 0
    for j, t in enumerate(eval_traj):
        total += evaluate_one(args, sc, t, tally, ridge, freq_mask, clusters)
        if (j + 1) % 50 == 0:
            print(f"  {j + 1}/{len(eval_traj)}  positions {total}  {time.time() - t0:.0f}s", flush=True)

    summary = tally.summary(group_of)
    out = {"args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
           "responses": len(eval_traj), "positions": total, "summary": summary}
    (args.run / "coverage.json").write_text(json.dumps(out, indent=1), "utf-8")
    write_report(args, summary, args.run)
    print(f"\ndone in {time.time() - t0:.0f}s -> {args.run}")


if __name__ == "__main__":
    main()
