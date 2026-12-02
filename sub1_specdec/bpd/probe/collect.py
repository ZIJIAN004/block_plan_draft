"""Run a released DSpark draft over target greedy responses and record, per drafted slot, what
the Markov head does to the parallel backbone's prediction.

    python -m bpd.probe.collect --target /path/Qwen3-4B --draft /path/dspark_qwen3_4b_block7 \
        --responses data/responses/val.jsonl --out runs/probe/val.npz

For every anchor position p in a response (``--stride``), the draft sees the target features of
x_<p and the anchor x_p and drafts N slots. The reference tokens are the target's own greedy
choices; anchors whose next N tokens differ from the target's argmax under bf16 re-tokenization
are dropped (count in the summary). Two decodes are recorded:

  base    argmax of the backbone logits at every slot (no Markov head)
  final   the DSpark chain: backbone logits + Markov bias of the previous drafted token

Per slot ([blocks, N] arrays): y, b_top/f_top (top-1 token), b_p1/b_p2/f_p1/f_p2 (top-2
probabilities), b_ent (base entropy), b_rank_y/f_rank_y (rank of y), b_rank_f (rank of the final
token in the base distribution), b_p_f (base probability of the final token), f_p_b (final
probability of the base token). Per block: record index, anchor offset in the response, and the
accepted length of the chain when the Markov bias is applied only at slots whose base top-1/top-2
margin is below each ``--gate`` threshold (0 = never, >1 = always).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .dspark import DSparkDraft


def rank_of(logits: torch.Tensor, tok: torch.Tensor) -> torch.Tensor:
    """0-based rank of ``tok`` in ``logits`` along the last dim (ties counted in its favour)."""
    return (logits > logits.gather(-1, tok[..., None])).sum(-1)


def slot_stats(base: torch.Tensor, final: torch.Tensor, y: torch.Tensor) -> dict[str, torch.Tensor]:
    bp, fp = base.softmax(-1), final.softmax(-1)
    b2, bi = bp.topk(2, dim=-1)
    f2, fi = fp.topk(2, dim=-1)
    b_top, f_top = bi[..., 0], fi[..., 0]
    return dict(
        y=y, b_top=b_top, f_top=f_top,
        b_p1=b2[..., 0], b_p2=b2[..., 1], f_p1=f2[..., 0], f_p2=f2[..., 1],
        b_ent=-(bp * bp.clamp_min(1e-30).log()).sum(-1),
        b_rank_y=rank_of(base, y), f_rank_y=rank_of(final, y), b_rank_f=rank_of(base, f_top),
        b_p_f=bp.gather(-1, f_top[..., None])[..., 0], f_p_b=fp.gather(-1, b_top[..., None])[..., 0],
    )


def accepted(draft: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return (draft == y).long().cumprod(1).sum(1)


@torch.no_grad()
def target_features(target, ids: torch.Tensor, layer_ids, offset: int, start: int):
    """aux [T, L*H] and the target's greedy next token at positions start-1 .. T-2."""
    out = target.model(input_ids=ids[None], output_hidden_states=True, use_cache=False)
    aux = torch.cat([out.hidden_states[k + offset][0] for k in layer_ids], dim=-1)
    last = out.last_hidden_state[0]
    nxt = torch.cat([target.lm_head(last[i:i + 1024]).argmax(-1)
                     for i in range(start - 1, ids.numel() - 1, 1024)])
    return aux, nxt


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--responses", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1, help="anchor every k-th response position")
    ap.add_argument("--chunk", type=int, default=64, help="blocks per draft forward")
    ap.add_argument("--aux-offset", type=int, default=1,
                    help="target feature k is HF hidden_states[k + offset]; 1 = output of 0-based decoder layer k "
                         "(vLLM's convention; also the better of 0/1 on a 20-record check)")
    ap.add_argument("--gate", default="0,0.05,0.1,0.2,0.3,0.5,0.7,0.9,2")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.target)
    target = AutoModelForCausalLM.from_pretrained(args.target, dtype=torch.bfloat16,
                                                  attn_implementation="sdpa").to(dev).eval()
    draft = DSparkDraft.load(args.draft, dev)
    n, gates = draft.block, [float(g) for g in args.gate.split(",")]
    offs = torch.arange(n, device=dev)

    recs = [json.loads(l) for l in args.responses.open(encoding="utf-8") if l.strip()]
    recs = recs[:args.limit] if args.limit else recs
    cols: dict[str, list[np.ndarray]] = {}
    kept = dropped = 0
    t0 = time.time()
    for ri, r in enumerate(recs):
        p_ids = tok(r["prompt_text"], add_special_tokens=False).input_ids
        r_ids = tok(r["response"], add_special_tokens=False).input_ids
        ids = torch.tensor(p_ids + r_ids, device=dev)
        start = len(p_ids)
        if len(r_ids) < n + 1:
            continue
        aux, nxt = target_features(target, ids, draft.layer_ids, args.aux_offset, start)
        # nxt[t - start + 1] is the target's choice for position t + 1
        cand = torch.arange(start, ids.numel() - n, args.stride, device=dev)
        win = cand[:, None] + offs
        ok = (ids[win + 1] == nxt[win - start + 1]).all(1)
        anchors = cand[ok]
        kept, dropped = kept + int(ok.sum()), dropped + int((~ok).sum())
        for chunk in anchors.split(args.chunk):
            y = ids[chunk[:, None] + 1 + offs]
            base = draft.base_logits(aux, ids, chunk)
            final_tok, final = draft.chain(base, ids[chunk])
            st = slot_stats(base, final, y)
            margin = st["b_p1"] - st["b_p2"]
            acc = [accepted(draft.chain(base, ids[chunk], gate=margin < g)[0], y) for g in gates]
            st.update(acc=torch.stack(acc, 1), n_gated=torch.stack([(margin < g).sum(1) for g in gates], 1),
                      rec=torch.full_like(chunk, ri), pos=chunk - start)
            for k, v in st.items():
                v = v.float().half() if v.is_floating_point() else v.int()
                cols.setdefault(k, []).append(v.cpu().numpy())
        if (ri + 1) % 20 == 0 or ri + 1 == len(recs):
            print(f"{ri + 1}/{len(recs)} records, {kept} blocks, {time.time() - t0:.0f}s", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **{k: np.concatenate(v) for k, v in cols.items()})
    meta = dict(args={k: str(v) for k, v in vars(args).items()}, block=n, gates=gates,
                kept_blocks=kept, dropped_inconsistent=dropped,
                records=[{k: r.get(k) for k in ("id", "lang", "task", "source")} for r in recs])
    args.out.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"saved {kept} blocks ({dropped} inconsistent anchors dropped) to {args.out}")


if __name__ == "__main__":
    main()
