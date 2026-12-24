"""Stage 2 for several sequential heads at once, to screen head designs (see ``tsd.heads``).

    python -m tsd.train_heads --target ... --train ... --val ... --init-from runs/X/stage1/best \
        --out runs/X/heads --markov-rank 64

The target and the stage-1 backbone are frozen and run once per response; each head then takes its
own loss, optimizer, learning-rate schedule and early stop. Loss, data order, anchors and defaults
are those of ``tsd.train --stage 2``, so ``vanilla`` repeats that run and serves as the control.
Every head starts from the same W1, or from the ``best.pt`` of an earlier run with --init-heads.
With --until-miss a block is trained only up to and including the first slot the head itself gets
wrong (top-1 against the target's), all with equal weight: greedy drafting discards the rest.
Each ``<out>/<head>/best.pt`` holds that head's best weights;
``<out>/last.pt`` holds everything needed for --resume and is written after every epoch.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from itertools import islice
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .dataset import ResponseDataset, collate_single
from .heads import HEADS, SeqHead
from .train import (LRControl, accepted, block_loss, build, draft_config, gate_label, load_weights, pick_anchors, slots,
                    target_features)
from .whitebox import _alive


class Run:
    """One head with its optimizer and schedule."""

    def __init__(self, name: str, draft, args) -> None:
        self.name, self.args = name, args
        self.head = SeqHead(draft.cfg["vocab_size"], draft.cfg["hidden_size"], args.markov_rank, name).cuda()
        self.head.markov.load_state_dict(draft.markov_head.state_dict())
        self.params = list(self.head.parameters())
        self.opt = torch.optim.AdamW(self.params, lr=args.lr, weight_decay=args.weight_decay, fused=True)
        self.ctl = LRControl(args.warmup_steps, args.patience, args.min_delta, args.lr_decay, args.max_decays)
        self.best, self.best_step, self.steps, self.win = -math.inf, 0, 0, []

    def update(self, step: int) -> float:
        gnorm = torch.nn.utils.clip_grad_norm_(self.params, self.args.grad_clip).item()
        for g in self.opt.param_groups:
            g["lr"] = self.args.lr * self.ctl.factor(step)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self.steps = step + 1
        return gnorm

    def state_dict(self) -> dict:
        return dict(head=self.head.state_dict(), opt=self.opt.state_dict(), ctl=self.ctl.state_dict(),
                    best=self.best, best_step=self.best_step, steps=self.steps, win=self.win)

    def load_state_dict(self, st: dict) -> None:
        self.head.load_state_dict(st["head"])
        self.opt.load_state_dict(st["opt"])
        self.ctl.load_state_dict(st["ctl"])
        self.best, self.best_step, self.steps = st["best"], st["best_step"], st["steps"]
        self.win = st.get("win", [])


@torch.no_grad()
def until_miss(logits, t_logits, valid):
    """The valid slots up to and including the first one whose top-1 misses the target's."""
    return _alive(logits.argmax(-1), t_logits.argmax(-1), valid)[0] & valid


@torch.no_grad()
def forward_frozen(draft, target, ids, anchors, pos):
    """Backbone hidden states and logits, and the target logits, for one response."""
    aux, last = target_features(target, ids, draft.layer_ids)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = draft.hidden(aux, ids, anchors)
        return h, draft.lm_head(h).float(), draft.lm_head(last[pos])


@torch.no_grad()
def evaluate(draft, target, loader, runs, args) -> dict[str, dict]:
    """Per head: ``accept_len`` (greedy drafting), ``accept_oracle`` (head only at the slots where the
    backbone misses and the head hits), per-slot accuracy given the correct previous tokens."""
    n, blocks, n_slots = draft.block, 0, torch.zeros(draft.block)
    acc = {r.name: [0, 0, torch.zeros(n)] for r in runs}
    for i, raw in enumerate(loader):
        if args.eval_limit and i >= args.eval_limit:
            break
        ids, mask = raw["input_ids"][0].cuda(), raw["loss_mask"][0].cuda()
        anchors = pick_anchors(mask, args.max_anchors, None)
        if anchors.numel() == 0:
            continue
        pos, _, valid = slots(ids, mask, anchors, n)
        h, base, t_logits = forward_frozen(draft, target, ids, anchors, pos)
        y, b_top = t_logits.argmax(-1), base.argmax(-1)
        prev = torch.cat([ids[anchors][:, None], y[:, :-1]], 1)
        blocks += anchors.numel()
        n_slots += valid.float().sum(0).cpu()
        for r in runs:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                top = (base + r.head(prev, h).float()).argmax(-1)
            a = acc[r.name]
            a[0] += accepted(r.head.chain(base, ids[anchors], h), y, valid)
            a[1] += accepted(torch.where(gate_label(b_top, top, y, valid), top, b_top), y, valid)
            a[2] += ((top == y) & valid).float().sum(0).cpu()
    return {k: dict(accept_len=a[0] / max(blocks, 1), accept_oracle=a[1] / max(blocks, 1),
                    final_acc=(a[2] / n_slots.clamp_min(1)).tolist(), blocks=blocks) for k, a in acc.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--val", type=Path, required=True)
    ap.add_argument("--init-from", type=Path, required=True, help="stage-1 checkpoint (backbone)")
    ap.add_argument("--init-heads", type=Path, help="start each head from <dir>/<head>/best.pt")
    ap.add_argument("--until-miss", action="store_true",
                    help="no loss after the head's first wrong slot; replaces the --gamma decay")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resume", type=Path, help="a last.pt of this run")
    ap.add_argument("--heads", default=",".join(HEADS))
    ap.add_argument("--markov-rank", type=int, default=64)
    ap.add_argument("--block", type=int, default=7)
    ap.add_argument("--layers", type=int, default=5)
    ap.add_argument("--target-layers", default="1,9,17,25,33")
    ap.add_argument("--max-seq-len", type=int, default=6144)
    ap.add_argument("--max-anchors", type=int, default=64)
    ap.add_argument("--max-epochs", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many updates (0 = early stop only)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-steps", type=int, default=75)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--min-delta", type=float, default=0.005)
    ap.add_argument("--lr-decay", type=float, default=0.5)
    ap.add_argument("--max-decays", type=int, default=3)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ce-weight", type=float, default=0.1)
    ap.add_argument("--tv-weight", type=float, default=0.9)
    ap.add_argument("--gamma", type=float, default=7.0)
    ap.add_argument("--eval-every", type=int, default=625)
    ap.add_argument("--eval-limit", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    names = args.heads.split(",")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.target)
    target = AutoModelForCausalLM.from_pretrained(args.target, dtype=torch.bfloat16,
                                                  attn_implementation="sdpa").cuda().eval()
    target.requires_grad_(False)
    layer_ids = [int(x) for x in args.target_layers.split(",")]
    draft = build(draft_config(target.config, args.block, args.layers, args.markov_rank, layer_ids), target).cuda()
    load_weights(draft, args.init_from, markov=False)
    draft.requires_grad_(False)
    runs = [Run(name, draft, args) for name in names]
    if args.init_heads:
        for r in runs:
            r.head.load_state_dict(torch.load(args.init_heads / r.name / "best.pt", map_location="cpu")["head"])

    train_set = ResponseDataset(args.train, tok, max_seq_len=args.max_seq_len)
    val_set = ResponseDataset(args.val, tok, max_seq_len=args.max_seq_len)
    gen = torch.Generator().manual_seed(args.seed)
    anchor_rng = torch.Generator().manual_seed(args.seed + 1)
    loader = DataLoader(train_set, batch_size=1, shuffle=True, collate_fn=collate_single, generator=gen, num_workers=2)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False, collate_fn=collate_single, num_workers=2)

    start_epoch, step, offset = 0, 0, 0
    if args.resume:
        st = torch.load(args.resume, map_location="cpu", weights_only=False)
        if list(st["runs"]) != names:
            raise ValueError(f"--resume has heads {list(st['runs'])}, not {names}")
        for r in runs:
            r.load_state_dict(st["runs"][r.name])
        gen.set_state(st["loader_rng"])
        anchor_rng.set_state(st["anchor_rng"])
        offset = st.get("offset", 0)
        if offset and (st["epoch_size"] != len(loader) or st["grad_accum"] != args.grad_accum):
            raise ValueError("Mid-epoch resume requires the original dataset size and grad_accum")
        start_epoch, step = st["epoch"] + (0 if offset else 1), st["step"]
    args.out.mkdir(parents=True, exist_ok=True)
    log = (args.out / "metrics.jsonl").open("a", encoding="utf-8")
    print(f"train={len(train_set)} val={len(val_set)} start_epoch={start_epoch} "
          + " ".join(f"{r.name}={sum(p.numel() for p in r.params) / 1e6:.2f}M" for r in runs), flush=True)

    def validate(epoch: int) -> None:
        live = [r for r in runs if not r.ctl.stop]
        for name, m in evaluate(draft, target, val_loader, live, args).items():
            r = next(r for r in live if r.name == name)
            r.ctl.observe(m["accept_len"])
            print(f"val {name} epoch={epoch} step={step} accept_len={m['accept_len']:.3f} "
                  f"accept_oracle={m['accept_oracle']:.3f} next_lr={args.lr * r.ctl.factor(step):.2e} "
                  f"decays={r.ctl.decays} stop={r.ctl.stop} "
                  f"final_acc {' '.join(f'{v:.3f}' for v in m['final_acc'])}", flush=True)
            log.write(json.dumps({"type": "val", "head": name, "epoch": epoch, "step": step, **m}) + "\n")
            if m["accept_len"] > r.best:
                r.best, r.best_step = m["accept_len"], step
                (args.out / name).mkdir(exist_ok=True)
                torch.save(dict(head=r.head.state_dict(), kind=name, rank=args.markov_rank, step=step, best=r.best),
                           args.out / name / "best.pt")
        log.flush()

    def finished() -> bool:
        return all(r.ctl.stop for r in runs) or (args.max_steps > 0 and step >= args.max_steps)

    if args.init_heads and not args.resume:
        validate(0)                             # must reproduce the score of the loaded heads
    gamma = 0.0 if args.until_miss else args.gamma
    t0, last_val = time.time(), step
    for epoch in range(start_epoch, args.max_epochs):
        if finished():
            break
        epoch_rng = gen.get_state()
        for i, raw in enumerate(islice(loader, offset, None), start=offset):
            ids, mask = raw["input_ids"][0].cuda(), raw["loss_mask"][0].cuda()
            anchors = pick_anchors(mask, args.max_anchors, anchor_rng)
            live = [r for r in runs if not r.ctl.stop]
            if anchors.numel():
                pos, ref, valid = slots(ids, mask, anchors, args.block)
                h, base, t_logits = forward_frozen(draft, target, ids, anchors, pos)
                for r in live:                  # backward head by head, so only one graph is alive
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits = base + r.head(ids[pos], h).float()
                    w = until_miss(logits, t_logits, valid) if args.until_miss else valid
                    loss, ce, tv = block_loss(logits, t_logits, ref, w, gamma, args.ce_weight, args.tv_weight)
                    (loss / args.grad_accum).backward()
                    r.win.append((loss.item(), ce, tv, (w.sum() / valid.sum().clamp_min(1)).item()))
                    del logits, loss
            if (i + 1) % args.grad_accum and i + 1 != len(loader):
                continue
            gnorm = {r.name: r.update(step) for r in live}
            step += 1
            if step % args.log_every == 0:
                for r in live:
                    if not r.win:
                        continue
                    l, c, t, u = (sum(x) / len(r.win) for x in zip(*r.win))
                    r.win = []
                    rec = dict(type="train", head=r.name, epoch=epoch, step=step, loss=l, ce=c, tv=t, used=u,
                               gnorm=gnorm[r.name], lr=r.opt.param_groups[0]["lr"], sec=time.time() - t0,
                               mem_gb=torch.cuda.max_memory_allocated() / 2**30)
                    log.write(json.dumps(rec) + "\n")
                    print(f"{r.name:8s} epoch={epoch} step={step} loss={l:.4f} ce={c:.3f} tv={t:.3f} used={u:.3f} "
                          f"gnorm={rec['gnorm']:.4f} lr={rec['lr']:.2e} {rec['sec']:.0f}s mem={rec['mem_gb']:.1f}GB",
                          flush=True)
                log.flush()
            if step % args.eval_every == 0:
                validate(epoch)
                last_val = step
            if finished() and i + 1 < len(loader):
                break
        offset = i + 1 if i + 1 < len(loader) else 0
        if not offset and last_val != step:
            validate(epoch)
            last_val = step
        torch.save(dict(runs={r.name: r.state_dict() for r in runs}, loader_rng=epoch_rng if offset else gen.get_state(),
                        offset=offset, epoch_size=len(loader), grad_accum=args.grad_accum,
                        anchor_rng=anchor_rng.get_state(), epoch=epoch, step=step), args.out / "last.pt")
    done = {r.name: dict(steps=r.steps, best=r.best, best_step=r.best_step, stopped=r.ctl.stop) for r in runs}
    (args.out / "done.json").write_text(json.dumps(done, indent=2) + "\n")
    print(f"done: {done}", flush=True)
    log.close()


if __name__ == "__main__":
    main()
