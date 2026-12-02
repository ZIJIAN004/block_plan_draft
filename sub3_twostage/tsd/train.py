"""Train a DSpark-layout drafter for Qwen3-4B in one of three stages.

    python -m tsd.train --stage 1     --out runs/stage1 ...
    python -m tsd.train --stage 2     --out runs/stage2 --init-from runs/stage1/best ...
    python -m tsd.train --stage joint --out runs/joint ...

Model: ``bpd.probe.dspark.DSparkDraft`` (block of N query slots after the anchor, context
strictly before the anchor, vanilla Markov head ``W2 @ W1[prev]``), embeddings and lm_head
shared with the frozen target. Target features are HF ``hidden_states[k + 1]`` for each target
layer id k (vLLM's convention), so checkpoints load in ``bpd.probe`` and vLLM as they are.

  stage 1      backbone only; the loss is on the backbone logits
  stage 2      Markov head only, on a frozen backbone loaded with --init-from; the loss is on
               backbone + Markov bias (previous token = reference token)
  joint        backbone and Markov head together on backbone + Markov bias

Loss per slot i (0-based), as in the DSpark paper: 0.1 * CE on the response token
x_{p+i+1} + 0.9 * TV(target distribution, draft distribution), weighted by exp(-i / gamma).
Every run starts from random weights; only stage 2 loads the stage-1 backbone. Validation drafts greedily (the Markov head conditions on the drafted
token) and reports, per slot, backbone and final accuracy against the target argmax, how often
the head changes the backbone top-1, and the mean accepted length.

Checkpoints (``best`` by validation accepted length, ``last``) are written in the released
DSpark layout (config.json + model.safetensors) next to ``trainer_state.pt`` for --resume.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from bpd.probe.dspark import DSparkDraft
from bpd.train.dataset import ResponseDataset, collate_single

STAGES = ("1", "2", "joint")
MASK_TOKEN_ID = 151669                 # same mask id as the released Qwen3 DSpark drafts


def draft_config(target_cfg, block: int, layers: int, rank: int, layer_ids: list[int]) -> dict:
    cfg = target_cfg.to_dict()
    if "rope_parameters" not in cfg:
        cfg["rope_parameters"] = {"rope_theta": target_cfg.rope_theta, "rope_type": "default"}
    cfg.update(architectures=["Qwen3DSparkModel"], num_hidden_layers=layers,
               layer_types=["full_attention"] * layers, block_size=block, mask_token_id=MASK_TOKEN_ID,
               target_layer_ids=layer_ids, num_target_layers=target_cfg.num_hidden_layers,
               markov_rank=rank, markov_head_type="vanilla", enable_confidence_head=False,
               tie_word_embeddings=False)
    return cfg


def build(cfg: dict, target=None) -> DSparkDraft:
    """Fresh drafter; embeddings / lm_head are the target's (frozen) when ``target`` is given."""
    draft = DSparkDraft(cfg)
    if target is not None:
        draft.embed_tokens.weight = target.get_input_embeddings().weight
        draft.lm_head.weight = target.get_output_embeddings().weight
    reset_markov(draft)
    return draft


@torch.no_grad()
def reset_markov(draft: DSparkDraft) -> None:
    torch.nn.init.normal_(draft.markov_head.markov_w1.weight, std=0.02)
    torch.nn.init.zeros_(draft.markov_head.markov_w2.weight)     # starts as a no-op bias


SHARED = ("embed_tokens.", "lm_head.")


def load_weights(draft: DSparkDraft, path: str | Path, markov: bool) -> None:
    """Copy the saved drafter's own tensors (never the shared target ones; the Markov head only
    when ``markov``) into ``draft``."""
    from safetensors.torch import load_file
    skip = SHARED if markov else SHARED + ("markov_head.",)
    state = {k: v for k, v in load_file(str(Path(path) / "model.safetensors")).items() if not k.startswith(skip)}
    missing, unexpected = draft.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.startswith(skip)]
    if missing or unexpected:
        raise ValueError(f"checkpoint mismatch: missing={missing} unexpected={unexpected}")


def set_trainable(draft: DSparkDraft, stage: str) -> list[torch.nn.Parameter]:
    """stage 1: backbone; stage 2: Markov head; joint: both. Shared target tensors never."""
    for name, p in draft.named_parameters():
        markov = name.startswith("markov_head.")
        want = {"1": not markov, "2": markov, "joint": True}[stage]
        p.requires_grad_(want and not name.startswith(SHARED))
    return [p for p in draft.parameters() if p.requires_grad]


@torch.no_grad()
def target_features(target, ids: torch.Tensor, layer_ids) -> tuple[torch.Tensor, torch.Tensor]:
    """aux [T, L*H] (outputs of decoder layers ``layer_ids``) and final-norm hidden [T, H]."""
    out = target.model(input_ids=ids[None], output_hidden_states=True, use_cache=False)
    aux = torch.cat([out.hidden_states[k + 1][0] for k in layer_ids], dim=-1)
    return aux, out.last_hidden_state[0]


def pick_anchors(loss_mask: torch.Tensor, k: int, rng: torch.Generator | None) -> torch.Tensor:
    """Anchors p whose first slot predicts a response token (blocks may run past the end, as
    they do at inference near the end of a response); ``k`` random ones (``rng`` given) or
    ``k`` evenly spaced ones."""
    ok = loss_mask.nonzero().squeeze(1)
    if ok.numel() <= k:
        return ok
    if rng is not None:
        return ok[torch.randperm(ok.numel(), generator=rng)[:k].to(ok.device)].sort().values
    return ok[torch.linspace(0, ok.numel() - 1, k).round().long().to(ok.device)]


def slots(ids: torch.Tensor, loss_mask: torch.Tensor, anchors: torch.Tensor, n: int):
    """Per slot i of each block: position p+i, its reference token x_{p+i+1}, and whether it
    predicts a response token (false past the end of the response; indices there are clamped)."""
    last = ids.numel() - 1
    pos = (anchors[:, None] + torch.arange(n, device=ids.device)).clamp(max=last)
    return pos, ids[(pos + 1).clamp(max=last)], loss_mask[pos]


def block_logits(draft: DSparkDraft, aux, ids, anchors, pos, stage: str) -> torch.Tensor:
    """Training-time draft logits [B, N, V]: backbone (+ Markov bias of the reference token x_{p+i})."""
    with torch.set_grad_enabled(torch.is_grad_enabled() and stage != "2"):
        logits = draft.lm_head(draft.hidden(aux, ids, anchors)).float()
    if stage != "1":
        logits = logits + draft.markov_head(ids[pos]).float()
    return logits


def block_loss(logits, t_logits, y, valid, gamma: float, ce_w: float, tv_w: float):
    """CE on the reference token ``y`` [B, N] + TV to the target distribution over valid slots,
    slot-weighted by exp(-i / gamma)."""
    tp = t_logits.float().softmax(-1)
    logp = logits.log_softmax(-1)
    ce = -logp.gather(-1, y[..., None])[..., 0]
    tv = 0.5 * (tp - logp.exp()).abs().sum(-1)
    w = torch.exp(-torch.arange(logits.shape[1], device=logits.device) / gamma) * valid
    loss = ((ce_w * ce + tv_w * tv) * w).sum() / w.sum().clamp_min(1e-6)
    nv = valid.sum().clamp_min(1)
    return loss, ((ce * valid).sum() / nv).item(), ((tv * valid).sum() / nv).item()


@torch.no_grad()
def evaluate(draft, target, loader, args) -> dict:
    """Greedy drafting as at inference (the Markov head sees the drafted token), scored against
    the target argmax on the slots that predict response tokens."""
    n = draft.block
    s = dict(base_ok=torch.zeros(n), final_ok=torch.zeros(n), changed=torch.zeros(n), slots=torch.zeros(n),
             blocks=0, acc=0.0, ce=0.0, tv=0.0)
    for i, raw in enumerate(loader):
        if args.eval_limit and i >= args.eval_limit:
            break
        ids, mask = raw["input_ids"][0].cuda(), raw["loss_mask"][0].cuda()
        anchors = pick_anchors(mask, args.max_anchors, None)
        if anchors.numel() == 0:
            continue
        pos, ref, valid = slots(ids, mask, anchors, n)
        aux, last = target_features(target, ids, draft.layer_ids)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            base = draft.lm_head(draft.hidden(aux, ids, anchors)).float()
            t_logits = draft.lm_head(last[pos]).float()
            tf = block_logits(draft, aux, ids, anchors, pos, args.stage)
        _, ce, tv = block_loss(tf, t_logits, ref, valid, args.gamma, args.ce_weight, args.tv_weight)
        y, b_top = t_logits.argmax(-1), base.argmax(-1)
        f_top = b_top if args.stage == "1" else draft.chain(base, ids[anchors])[0]
        b, f_ok = anchors.numel(), (f_top == y) & valid
        s["base_ok"] += ((b_top == y) & valid).float().sum(0).cpu()
        s["final_ok"] += f_ok.float().sum(0).cpu()
        s["changed"] += ((f_top != b_top) & valid).float().sum(0).cpu()
        s["slots"] += valid.float().sum(0).cpu()
        s["acc"] += f_ok.long().cumprod(1).sum().item()
        s["ce"] += ce * b
        s["tv"] += tv * b
        s["blocks"] += b
    nb, ns = max(s["blocks"], 1), s["slots"].clamp_min(1)
    return {"accept_len": s["acc"] / nb, "ce": s["ce"] / nb, "tv": s["tv"] / nb, "blocks": s["blocks"],
            "base_acc": (s["base_ok"] / ns).tolist(), "final_acc": (s["final_ok"] / ns).tolist(),
            "changed": (s["changed"] / ns).tolist()}


def save(draft: DSparkDraft, out: Path, state: dict) -> None:
    draft.save(out)
    torch.save(state, out / "trainer_state.pt")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=STAGES, required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--val", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--init-from", type=Path, help="stage 2: saved stage-1 drafter whose backbone is loaded and frozen")
    ap.add_argument("--resume", type=Path, help="a saved checkpoint dir of this run (continues after its epoch)")
    ap.add_argument("--block", type=int, default=7)
    ap.add_argument("--layers", type=int, default=5)
    ap.add_argument("--markov-rank", type=int, default=256)
    ap.add_argument("--target-layers", default="1,9,17,25,33")
    ap.add_argument("--max-seq-len", type=int, default=6144,
                    help="longer prompt+response pairs get cut; 6144 is the generation's max-model-len, so none are")
    ap.add_argument("--max-anchors", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many optimizer steps (0 = all epochs)")
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.02)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ce-weight", type=float, default=0.1)
    ap.add_argument("--tv-weight", type=float, default=0.9)
    ap.add_argument("--gamma", type=float, default=7.0, help="slot weight exp(-i / gamma)")
    ap.add_argument("--eval-every", type=int, default=0, help="optimizer steps between validations (0 = epoch end)")
    ap.add_argument("--eval-limit", type=int, default=100, help="validation records (0 = all)")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if (args.stage == "2") != (args.init_from is not None):
        ap.error("--init-from is required for stage 2 and only used there")

    from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.target)
    target = AutoModelForCausalLM.from_pretrained(args.target, dtype=torch.bfloat16,
                                                  attn_implementation="sdpa").cuda().eval()
    target.requires_grad_(False)
    layer_ids = [int(x) for x in args.target_layers.split(",")]
    draft = build(draft_config(target.config, args.block, args.layers, args.markov_rank, layer_ids), target).cuda()
    if args.init_from:
        load_weights(draft, args.init_from, markov=False)
    params = set_trainable(draft, args.stage)
    draft.train()

    train_set = ResponseDataset(args.train, tok, max_seq_len=args.max_seq_len, max_samples=args.max_samples)
    val_set = ResponseDataset(args.val, tok, max_seq_len=args.max_seq_len)
    gen = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(train_set, batch_size=1, shuffle=True, collate_fn=collate_single, generator=gen, num_workers=2)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False, collate_fn=collate_single, num_workers=2)
    total = args.epochs * math.ceil(len(loader) / args.grad_accum)
    total = min(total, args.max_steps) if args.max_steps else total
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay, fused=True)
    sched = get_linear_schedule_with_warmup(opt, max(1, round(total * args.warmup_ratio)), total)

    start_epoch, step, best = 0, 0, -1.0
    if args.resume:
        load_weights(draft, args.resume, markov=True)
        st = torch.load(args.resume / "trainer_state.pt", map_location="cpu", weights_only=False)
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        gen.set_state(st["loader_rng"])
        start_epoch, step, best = st["epoch"] + 1, st["step"], st["best"]
    print(f"stage={args.stage} trainable={sum(p.numel() for p in params) / 1e6:.1f}M train={len(train_set)} "
          f"val={len(val_set)} updates={total} start_epoch={start_epoch}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    log = (args.out / "metrics.jsonl").open("a", encoding="utf-8")
    anchor_rng = torch.Generator().manual_seed(args.seed + 1)

    def validate(epoch: int) -> None:
        nonlocal best
        draft.eval()
        m = evaluate(draft, target, val_loader, args)
        draft.train()
        print(f"val epoch={epoch} step={step} accept_len={m['accept_len']:.3f} ce={m['ce']:.3f} tv={m['tv']:.3f}\n"
              f"  base_acc  {' '.join(f'{v:.3f}' for v in m['base_acc'])}\n"
              f"  final_acc {' '.join(f'{v:.3f}' for v in m['final_acc'])}\n"
              f"  changed   {' '.join(f'{v:.3f}' for v in m['changed'])}", flush=True)
        log.write(json.dumps({"type": "val", "epoch": epoch, "step": step, **m}) + "\n")
        log.flush()
        if m["accept_len"] > best:
            best = m["accept_len"]
            save(draft, args.out / "best", dict(epoch=epoch, step=step, best=best, args=vars(args)))

    t0, win = time.time(), []
    for epoch in range(start_epoch, args.epochs):
        for i, raw in enumerate(loader):
            ids, mask = raw["input_ids"][0].cuda(), raw["loss_mask"][0].cuda()
            anchors = pick_anchors(mask, args.max_anchors, anchor_rng)
            if anchors.numel():
                pos, ref, valid = slots(ids, mask, anchors, args.block)
                aux, last = target_features(target, ids, draft.layer_ids)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = block_logits(draft, aux, ids, anchors, pos, args.stage)
                    with torch.no_grad():
                        t_logits = draft.lm_head(last[pos])
                loss, ce, tv = block_loss(logits, t_logits, ref, valid, args.gamma, args.ce_weight, args.tv_weight)
                (loss / args.grad_accum).backward()
                win.append((loss.item(), ce, tv))
            if (i + 1) % args.grad_accum and i + 1 != len(loader):
                continue
            gnorm = torch.nn.utils.clip_grad_norm_(params, args.grad_clip).item()
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_every == 0 and win:
                l, c, t = (sum(x) / len(win) for x in zip(*win))
                print(f"epoch={epoch} step={step}/{total} loss={l:.4f} ce={c:.3f} tv={t:.3f} gnorm={gnorm:.2f} "
                      f"lr={sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s "
                      f"mem={torch.cuda.max_memory_allocated() / 2**30:.1f}GB", flush=True)
                log.write(json.dumps({"type": "train", "epoch": epoch, "step": step, "loss": l, "ce": c, "tv": t,
                                      "gnorm": gnorm, "sec": time.time() - t0}) + "\n")
                win = []
            if args.eval_every and step % args.eval_every == 0:
                validate(epoch)
            if step >= total:
                break
        validate(epoch)
        save(draft, args.out / "last", dict(optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                                            loader_rng=gen.get_state(), epoch=epoch, step=step, best=best,
                                            args=vars(args)))
        if step >= total:
            break
    log.close()


if __name__ == "__main__":
    main()
