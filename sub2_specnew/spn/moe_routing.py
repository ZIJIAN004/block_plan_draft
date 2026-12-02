"""Expert routing of an MoE target on its own greedy responses.

    python -m spn.moe_routing --model /path/OLMoE-1B-7B-0125-Instruct --run runs/moe

Prompts: the English sub1 sets (eval arena_en and mgsm_en, ``--per-set`` each, plus ``--val-n``
English val prompts). Responses: the target's greedy output (cached in the run folder). One
teacher-forced forward per response; the input of every router is hooked and its logits are
recomputed from the router weight, so the expert ids match what the layer used.

Reported over response positions (``routing.md`` / ``routing.json``):
  1. union    distinct experts per layer over k consecutive positions, the same for k positions
              drawn at random from the same response, and the value for uniform independent routing
  2. by confidence   union over windows of ``--conf-window`` positions, split by the target's mean
              probability of the tokens in the window (prob of r_t given r_<t)
  3. lookahead  share of the experts of position t+j that are among the top-m router logits at t,
              and the share covered by each layer's m most used experts (a static guess)
  4. per layer  union over ``--conf-window`` positions and lookahead recall (m=16, j=1)
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import torch

from .data import DEFAULT_PROMPTS, load_calib, load_eval
from .model_io import generate, load_model
from .moe_stats import (frequency_recall, lookahead_hits, random_union, to_onehot, uniform_union, window_mean,
                        window_union)

KS = (1, 2, 4, 7, 8, 16, 32, 64)
MS = (8, 16, 32)
JS = (1, 2, 3, 4, 7)
CONF_BINS = ((0.0, 0.6), (0.6, 0.9), (0.9, 0.99), (0.99, 1.01))


def routers(model) -> list:
    out = []
    for layer in model.model.layers:
        gate = getattr(getattr(layer, "mlp", None), "gate", None)
        if gate is None or not hasattr(gate, "weight"):
            raise ValueError(f"no mlp.gate with a weight in {type(layer).__name__}")
        out.append(gate)
    return out


@contextmanager
def capture_router_inputs(gates: list):
    """Yields (inputs, outputs): router input [T, H] and raw module output per layer index."""
    store: dict[int, torch.Tensor] = {}
    outs: dict[int, object] = {}
    hooks = []
    for i, g in enumerate(gates):
        def pre(_m, args, kwargs, _i=i):
            x = args[0] if args else next(iter(kwargs.values()))
            store[_i] = x.reshape(-1, x.shape[-1])

        def post(_m, _args, out, _i=i):
            outs[_i] = out
        hooks.append(g.register_forward_pre_hook(pre, with_kwargs=True))
        hooks.append(g.register_forward_hook(post))
    try:
        yield store, outs
    finally:
        for h in hooks:
            h.remove()


def module_topk_agreement(out, logits: torch.Tensor, top_k: int) -> float | None:
    """Share of top-k expert ids shared by our logits [T, E] and the gate's own output (any float
    tensor with E columns in it, logits or probabilities); None if the output has no such tensor."""
    cands = out if isinstance(out, (tuple, list)) else (out,)
    n_exp = logits.shape[-1]
    for c in cands:
        if torch.is_tensor(c) and c.is_floating_point() and c.shape[-1] == n_exp:
            theirs = c.reshape(-1, n_exp)[-logits.shape[0]:].float().topk(top_k, -1).indices
            ours = logits.topk(top_k, -1).indices
            hit = (theirs[:, :, None] == ours[:, None, :]).any(-1).float().mean()
            return float(hit)
    return None


@torch.no_grad()
def route(model, gates, ids: list[int], start: int, top_k: int, check: bool = False):
    """Router logits [L, T, E] (float32), expert ids [L, T, k] and prob of each next token [T],
    for positions start .. len(ids)-1 (the response tokens as inputs)."""
    dev = next(model.parameters()).device
    x = torch.tensor([ids], device=dev)
    with capture_router_inputs(gates) as (store, outs):
        out = model(input_ids=x, use_cache=False)
    logits = torch.stack([(store[i][start:].float() @ g.weight.float().T) for i, g in enumerate(gates)])
    if check:
        agree = [module_topk_agreement(outs[i], logits[i], top_k) for i in range(len(gates))]
        print(f"  router check (top-{top_k} agreement with the gate output per layer): "
              f"{[None if a is None else round(a, 4) for a in agree]}", flush=True)
        if any(a is not None and a < 0.98 for a in agree):
            raise RuntimeError("recomputed experts disagree with the gate module; check the router hook")
    experts = logits.topk(top_k, dim=-1).indices
    lp = out.logits[0, start - 1:-1].float().log_softmax(-1)                 # predicts tokens start .. end
    p_tok = lp.gather(1, x[0, start:, None])[:, 0].exp()
    return logits, experts, p_tok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    ap.add_argument("--run", type=Path, default=Path("runs/moe"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--per-set", type=int, default=40)
    ap.add_argument("--val-n", type=int, default=50)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--max-prompt", type=int, default=1536)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--conf-window", type=int, default=7)
    ap.add_argument("--random-sets", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    model, tok = load_model(args.model, args.device)
    cfg = model.config
    n_exp, top_k = cfg.num_experts, cfg.num_experts_per_tok
    gates = routers(model)
    n_layers = len(gates)
    print(f"{n_layers} MoE layers, {n_exp} experts, top-{top_k}", flush=True)

    recs = load_eval(args.prompts, ["arena_en", "mgsm_en"], args.per_set)
    recs += [r for r in load_calib(args.prompts, "val", 10**6) if r["lang"] == "en"][:args.val_n]
    traj = generate(model, tok, recs, args.run / "traj_moe.jsonl", args.max_new, args.batch_size, args.max_prompt)
    print(f"{len(traj)} responses, {time.time() - t0:.0f}s", flush=True)

    gen = torch.Generator().manual_seed(args.seed)
    union = defaultdict(lambda: [0.0, 0])            # (kind, k) -> [sum of per-layer means * windows, windows]
    conf = defaultdict(lambda: [0.0, 0])             # bin -> [sum union, windows]
    look = defaultdict(lambda: [0, 0])               # (m, j) -> [hits, total]
    layer_union = torch.zeros(n_layers, dtype=torch.float64)
    layer_windows = 0
    layer_look = torch.zeros(n_layers, 2, dtype=torch.float64)
    counts = torch.zeros(n_layers, n_exp, dtype=torch.float64)
    positions = 0
    for i, t in enumerate(traj):
        p, r = t["prompt_ids"], t["response_ids"]
        if len(r) < args.conf_window + 1:
            continue
        logits, experts, p_tok = route(model, gates, p + r, len(p), top_k, check=(i == 0))
        oh = to_onehot(experts, n_exp)
        n_pos = oh.shape[1]
        positions += n_pos
        counts += oh.sum(1).double().cpu()
        for k in KS:
            if k > n_pos:
                continue
            u = window_union(oh, k).float()
            union[("consecutive", k)][0] += float(u.mean(0).sum())
            union[("consecutive", k)][1] += u.shape[1]
            ru = random_union(oh, k, args.random_sets, gen).float()
            union[("random", k)][0] += float(ru.mean(0).sum())
            union[("random", k)][1] += ru.shape[1]
        w = args.conf_window
        u = window_union(oh, w).float()
        layer_union += u.sum(1).double().cpu()
        layer_windows += u.shape[1]
        cw = window_mean(p_tok, w)
        um = u.mean(0)
        for b, (lo, hi) in enumerate(CONF_BINS):
            m = (cw >= lo) & (cw < hi)
            conf[b][0] += float(um[m].sum())
            conf[b][1] += int(m.sum())
        for m_ in MS:
            for j in JS:
                h, n = lookahead_hits(logits, oh, m_, j)
                look[(m_, j)][0] += h
                look[(m_, j)][1] += n
        for l in range(n_layers):
            h, n = lookahead_hits(logits[l:l + 1], oh[l:l + 1], 16, 1)
            layer_look[l, 0] += h
            layer_look[l, 1] += n
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(traj)}  positions {positions}  {time.time() - t0:.0f}s", flush=True)

    res = {
        "model": args.model, "layers": n_layers, "experts": n_exp, "top_k": top_k, "responses": len(traj),
        "positions": positions,
        "union": {f"{kind}_{k}": s / max(n, 1) for (kind, k), (s, n) in union.items()},
        "union_uniform": {str(k): uniform_union(n_exp, top_k, k) for k in KS},
        "union_by_confidence": {f"[{lo},{hi})": {"union": conf[b][0] / max(conf[b][1], 1), "windows": conf[b][1]}
                                for b, (lo, hi) in enumerate(CONF_BINS)},
        "lookahead": {f"m{m_}_j{j}": h / max(n, 1) for (m_, j), (h, n) in look.items()},
        "frequency_recall": {str(m_): frequency_recall(counts, m_) for m_ in MS},
        "per_layer_union": (layer_union / max(layer_windows, 1)).tolist(),
        "per_layer_lookahead_m16_j1": (layer_look[:, 0] / layer_look[:, 1].clamp_min(1)).tolist(),
    }
    (args.run / "routing.json").write_text(json.dumps(res, indent=1), "utf-8")

    w = args.conf_window
    lines = [f"# routing of {Path(args.model).name}", "",
             f"{n_layers} layers, {n_exp} experts, top-{top_k}; {len(traj)} responses, {positions} positions", "",
             "## 1. distinct experts per layer over k positions", "",
             "| k | consecutive | random positions, same response | uniform independent | consecutive / all experts |",
             "|---|---|---|---|---|"]
    for k in KS:
        c, rn = res["union"].get(f"consecutive_{k}"), res["union"].get(f"random_{k}")
        if c is None:
            continue
        lines.append(f"| {k} | {c:.1f} | {rn:.1f} | {uniform_union(n_exp, top_k, k):.1f} | {c / n_exp:.2f} |")
    lines += ["", f"## 2. distinct experts over {w} consecutive positions by mean token probability", "",
              "| mean prob of the window's tokens | windows | distinct experts per layer |", "|---|---|---|"]
    for key, v in res["union_by_confidence"].items():
        lines.append(f"| {key} | {v['windows']} | {v['union']:.1f} |")
    lines += ["", "## 3. experts of position t+j among the top-m router logits at t", "",
              "| m | " + " | ".join(f"j={j}" for j in JS) + " | m most used experts (static) |",
              "|---" * (len(JS) + 2) + "|"]
    for m_ in MS:
        lines.append(f"| {m_} | " + " | ".join(f"{res['lookahead'][f'm{m_}_j{j}']:.3f}" for j in JS)
                     + f" | {res['frequency_recall'][str(m_)]:.3f} |")
    lines += ["", f"## 4. per layer: distinct experts over {w} positions, lookahead recall m=16 j=1", "",
              "| layer | distinct | recall |", "|---|---|---|"]
    for l in range(n_layers):
        lines.append(f"| {l} | {res['per_layer_union'][l]:.1f} | {res['per_layer_lookahead_m16_j1'][l]:.3f} |")
    (args.run / "routing.md").write_text("\n".join(lines) + "\n", "utf-8")
    print("\n".join(lines))
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
