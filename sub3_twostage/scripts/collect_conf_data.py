"""Run the frozen target and draft once and store what the verification-length heads train on.

    PYTHONPATH=. python scripts/collect_conf_data.py --target ... --draft runs/X/best --data .../train.jsonl --out .../train

<out>/meta.pt holds the block shape, the frozen W1 (so W1[prev] is a lookup later on) and mumax; <out>/shard_*.pt the
blocks: the greedy draft of the losslessly pruned Markov walk, the target's greedy tokens, the accepted length, the walk's
features, the final-norm hidden states (unless --no-save-hidden) and the total-variation labels of DSpark eq. 8.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from bench.prune import chain
from tsd.dspark import DSparkDraft
from tsd.train import pick_anchors, slots, target_features


@torch.no_grad()
def collect_batch_record(draft: DSparkDraft, prune_head: chain.Head, aux: torch.Tensor, last: torch.Tensor,
                         ids: torch.Tensor, mask: torch.Tensor, anchors: torch.Tensor, *, save_hidden: bool = True,
                         tv_chunk: int = 16) -> dict[str, torch.Tensor]:
    """The blocks at ``anchors`` [B] of one response, on the CPU. aux [T, L*H] and last [T, H] are the target's features,
    ids [T], mask [T] bool. The logits stay in the dtype of the head, as in the engine: its roundings decide ties."""
    dtype = draft.lm_head.weight.dtype
    anchor_tok = ids[anchors]
    pos, _, valid = slots(ids, mask, anchors, draft.block)
    h = draft.hidden(aux.to(dtype), ids, anchors)
    base = draft.lm_head(h).to(prune_head.w2.dtype)
    toks, kind, feats = chain.walk_with_features(prune_head, base, anchor_tok)
    prev_rollout = torch.cat([anchor_tok[:, None], toks[:, :-1]], 1)

    ys, tv = [], dict(rollout=[], tf=[])
    for c in torch.arange(len(anchors), device=ids.device).split(tv_chunk):     # [chunk, N, V] tensors, a few at a time
        t_logits = draft.lm_head(last[pos[c]].to(dtype)).float()
        y = t_logits.argmax(-1)
        ys.append(y)
        p_t = t_logits.softmax(-1)
        for name, prev in (("rollout", prev_rollout[c]), ("tf", torch.cat([anchor_tok[c, None], y[:, :-1]], 1))):
            p_d = (base[c].float() + prune_head.bias(prev).float()).softmax(-1)
            tv[name].append(1 - 0.5 * (p_d - p_t).abs().sum(-1))
    y = torch.cat(ys)

    alive = ((toks == y) & valid).long().cumprod(1)
    record = dict(
        prune_feats=feats, anchor_tok=anchor_tok.int(), draft_toks=toks.int(), target_y=y.int(),
        prev_rollout=prev_rollout.int(), prev_tf=torch.cat([anchor_tok[:, None], y[:, :-1]], 1).int(),
        kind=kind.to(torch.uint8), valid=valid, l_star=alive.sum(1).to(torch.int16), z_surv=alive.bool(),
        tv_cstar_rollout=torch.cat(tv["rollout"]).clamp(0, 1).half(), tv_cstar_tf=torch.cat(tv["tf"]).clamp(0, 1).half())
    if save_hidden:
        record["h"] = h.to(torch.bfloat16)
    return {k: v.cpu() for k, v in record.items()}


def collect_from_iter(items, draft: DSparkDraft, prune_head: chain.Head, out_dir: str | Path, *, save_hidden: bool = True,
                      tv_chunk: int = 16, shard_blocks: int = 4096) -> dict:
    """Collect every response of ``items`` (dicts with aux, last, ids, mask, anchors and optionally source) into out_dir
    and return the meta data. A shard also has sample_id, the running number of the response each block comes from."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "meta.pt").exists() or any(out.glob("shard_*.pt")):
        raise FileExistsError(f"{out} already holds collected data")
    shards, pending, sources, total = [], [], [], 0

    def flush(final: bool) -> None:
        nonlocal pending, sources
        while pending and (len(sources) >= shard_blocks or final):
            data = {k: torch.cat([r[k] for r in pending]) for k in pending[0]}
            k = min(shard_blocks, len(sources))
            name = f"shard_{len(shards):04d}.pt"
            # clone: a saved slice would drag its whole storage along
            torch.save({**{key: v[:k].clone() for key, v in data.items()}, "sources": sources[:k]}, out / name)
            shards.append(name)
            sources = sources[k:]
            pending = [{key: v[k:] for key, v in data.items()}] if sources else []

    for i, item in enumerate(items):
        n = len(item["anchors"])
        if n == 0:
            continue
        record = collect_batch_record(draft, prune_head, item["aux"], item["last"], item["ids"], item["mask"],
                                      item["anchors"], save_hidden=save_hidden, tv_chunk=tv_chunk)
        pending.append({**record, "sample_id": torch.full((n,), i, dtype=torch.int32)})
        sources += [str(item.get("source", "unknown"))] * n
        total += n
        flush(final=False)
    flush(final=True)
    if not total:
        raise ValueError("no blocks to collect")
    w1 = draft.markov_head.markov_w1.weight
    meta = dict(block_size=draft.block, hidden_size=draft.cfg["hidden_size"], markov_rank=w1.shape[1],
                vocab_size=w1.shape[0], prune_feats=list(chain.PRUNE_FEATS),
                markov_w1=w1.detach().cpu().to(torch.bfloat16), mumax=prune_head.mumax.cpu(), num_blocks=total,
                shards=shards, save_hidden=save_hidden)
    torch.save(meta, out / "meta.pt")           # last: a directory with a meta.pt is complete
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True)
    ap.add_argument("--draft", required=True, help="draft directory with its trained Markov head")
    ap.add_argument("--data", type=Path, required=True, help="responses .jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-seq-len", type=int, default=6144)
    ap.add_argument("--max-anchors", type=int, default=64)
    ap.add_argument("--anchor-seed", type=int, help="random anchors instead of evenly spaced ones")
    ap.add_argument("--limit", type=int, help="only the first responses")
    ap.add_argument("--save-hidden", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--tv-chunk", type=int, default=16)
    ap.add_argument("--shard-blocks", type=int, default=4096)
    ap.add_argument("--mem-fraction", type=float, help="optional CUDA per-process memory fraction (e.g. 0.97)")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if args.mem_fraction is not None and str(args.device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(args.mem_fraction)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from tsd.dataset import ResponseDataset
    target = AutoModelForCausalLM.from_pretrained(args.target, dtype=torch.bfloat16, attn_implementation="sdpa")
    target = target.to(args.device).eval().requires_grad_(False)
    draft = DSparkDraft.load(args.draft, args.device).requires_grad_(False)
    # share frozen embed_tokens / lm_head with target when identical to save ~1.55 GB VRAM on 4B models
    for attr, get_t in (("embed_tokens", target.get_input_embeddings), ("lm_head", target.get_output_embeddings)):
        tw = get_t().weight
        dw = getattr(draft, attr).weight
        if dw.shape == tw.shape and dw.dtype == tw.dtype and torch.equal(dw, tw):
            getattr(draft, attr).weight = tw
    if str(args.device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    prune_head = chain.Head(draft.markov_head.markov_w1.weight, draft.markov_head.markov_w2.weight)
    data = ResponseDataset(args.data, AutoTokenizer.from_pretrained(args.target), max_seq_len=args.max_seq_len)
    rng = None if args.anchor_seed is None else torch.Generator().manual_seed(args.anchor_seed)
    n, t0 = min(len(data), args.limit or len(data)), time.time()

    def items():
        for i in range(n):
            raw = data[i]
            ids, mask = raw["input_ids"][0].to(args.device), raw["loss_mask"][0].to(args.device)
            anchors = pick_anchors(mask, args.max_anchors, rng)
            if len(anchors):
                aux, last = target_features(target, ids, draft.layer_ids)
                yield dict(aux=aux, last=last, ids=ids, mask=mask, anchors=anchors,
                           source=data.rows[i].get("source") or "unknown")
            if (i + 1) % 100 == 0:
                print(f"[{time.time() - t0:6.0f}s] {i + 1}/{n}", flush=True)

    meta = collect_from_iter(items(), draft, prune_head, args.out, save_hidden=args.save_hidden, tv_chunk=args.tv_chunk,
                             shard_blocks=args.shard_blocks)
    print(f"[{time.time() - t0:6.0f}s] {meta['num_blocks']} blocks in {len(meta['shards'])} shards -> {args.out}")


if __name__ == "__main__":
    main()
