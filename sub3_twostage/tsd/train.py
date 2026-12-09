"""Train a DSpark-layout drafter for Qwen3-4B in one of four stages.

    python -m tsd.train --stage 1     --out runs/stage1 ...
    python -m tsd.train --stage 2     --out runs/stage2  --init-from runs/stage1/best ...
    python -m tsd.train --stage ft    --out runs/stageft --init-from runs/stage2/best ...
    python -m tsd.train --stage joint --out runs/joint --max-steps N ...
    python -m tsd.train --stage gate  --out runs/gate   --init-from /path/dspark_qwen3_4b_block7 ...

Model: ``bpd.probe.dspark.DSparkDraft`` (block of N query slots after the anchor, context
strictly before the anchor, vanilla Markov head ``W2 @ W1[prev]``), embeddings and lm_head
shared with the frozen target. Target features are HF ``hidden_states[k + 1]`` for each target
layer id k (vLLM's convention), so checkpoints load in ``bpd.probe`` and vLLM as they are.

  stage 1      backbone only; the loss is on the backbone logits
  stage 2      Markov head only, on a frozen backbone loaded with --init-from; the loss is on
               backbone + Markov bias (previous token = reference token)
  ft           backbone and Markov head together, both loaded with --init-from (stage-2 best)
  joint        backbone and Markov head together from random weights
  gate         frozen backbone loaded with --init-from (any DSpark-layout drafter); a fresh Markov
               head trained only on the slots whose backbone top-1 differs from the target argmax,
               and a gate (linear on the backbone hidden state and the head's rank-r feature of the
               previous token) trained with BCE on the slots where adding the head changes whether
               the top-1 is right: label 1 where it turns a wrong top-1 right, 0 where it turns a
               right one wrong (other slots carry no gate loss). Drafting applies the Markov bias
               where sigmoid(gate) > tau; validation reports the accepted length for each tau in
               --gate-taus (0 = always, >1 = never) and with an oracle gate (the head exactly where
               it turns wrong into right). The gate is saved as ``gate.pt`` next to the drafter.

Loss per slot i (0-based), as in the DSpark paper: 0.1 * CE on the response token
x_{p+i+1} + 0.9 * TV(target distribution, draft distribution), weighted by exp(-i / gamma).
Stages 1 and joint start from random weights. Validation reports the mean accepted length of
greedy drafting (the Markov head conditions on the drafted token) and, per slot, backbone and
final accuracy against the target argmax with the head given the correct previous token, the
slots it fixes and breaks, and how often it changes the backbone top-1.

Learning rate: linear warmup, then constant; after ``--patience`` validations without a gain of
``--min-delta`` in accepted length it is multiplied by ``--lr-decay``. Without --max-steps the run
stops at the next such plateau once the rate has been cut ``--max-decays`` times (or after
--max-epochs); with --max-steps it runs exactly that many updates. ``done.json`` records the
updates taken.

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

STAGES = ("1", "2", "ft", "joint", "gate")
INIT_MARKOV = {"2": False, "ft": True, "gate": False}   # stages that load --init-from, and whether with its Markov head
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


class Gate(torch.nn.Module):
    """Per-slot logit [B, N] from the final-norm backbone hidden state [B, N, H] and the Markov
    head's rank-r feature ``W1[prev]`` of the previous token [B, N, R]."""

    def __init__(self, hidden: int, rank: int) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(hidden + rank, 1)
        torch.nn.init.zeros_(self.proj.weight)
        torch.nn.init.zeros_(self.proj.bias)

    def forward(self, h: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat([h.float(), feat.float()], -1)).float().squeeze(-1)


def gate_input(draft: DSparkDraft, prev: torch.Tensor) -> torch.Tensor:
    """The Markov head's rank-r feature of the previous tokens ``prev`` [B, N], detached."""
    return draft.markov_head.markov_w1(prev).detach()


def gate_targets(base_top, head_top, y, valid):
    """Slots where adding the Markov head changes whether the top-1 matches ``y`` (``decisive``),
    and there whether it turns a wrong top-1 right (True) or a right one wrong (False)."""
    b_ok, h_ok = base_top == y, head_top == y
    return valid & (b_ok != h_ok), h_ok


def accepted(top, y, valid) -> int:
    """Summed accepted length: leading slots whose top-1 matches ``y``."""
    return ((top == y) & valid).long().cumprod(1).sum().item()


def teacher_forced_top(draft: DSparkDraft, base, anchor_tok, y):
    """Top-1 of backbone + Markov bias given the correct previous tokens (the anchor token, then
    ``y``). Inside an accepted prefix greedy drafting feeds the head exactly these tokens, so the
    accepted length of any per-slot choice between ``base`` and this top-1 is ``accepted`` of it."""
    prev = torch.cat([anchor_tok[:, None], y[:, :-1]], 1)
    return (base + draft.markov_head(prev).float()).argmax(-1), prev


def load_weights(draft: DSparkDraft, path: str | Path, markov: bool) -> None:
    """Copy the saved drafter's own tensors (never the shared target ones or a released
    drafter's confidence head; the Markov head only when ``markov``) into ``draft``."""
    from safetensors.torch import load_file
    skip = SHARED + ("confidence_head.",) + (() if markov else ("markov_head.",))
    state = {k: v for k, v in load_file(str(Path(path) / "model.safetensors")).items() if not k.startswith(skip)}
    missing, unexpected = draft.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.startswith(skip)]
    if missing or unexpected:
        raise ValueError(f"checkpoint mismatch: missing={missing} unexpected={unexpected}")


def set_trainable(draft: DSparkDraft, stage: str) -> list[torch.nn.Parameter]:
    """stage 1: backbone; stage 2 / gate: Markov head; ft / joint: both. Shared target tensors never."""
    for name, p in draft.named_parameters():
        markov = name.startswith("markov_head.")
        want = {"1": not markov, "2": markov, "gate": markov, "ft": True, "joint": True}[stage]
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


def block_logits(draft: DSparkDraft, aux, ids, anchors, pos, stage: str):
    """Training-time draft logits [B, N, V]: backbone (+ Markov bias of the reference token x_{p+i}),
    the backbone logits alone, and the final-norm backbone hidden state."""
    with torch.set_grad_enabled(torch.is_grad_enabled() and stage not in ("2", "gate")):
        h = draft.hidden(aux, ids, anchors)
        base = draft.lm_head(h).float()
    logits = base if stage == "1" else base + draft.markov_head(ids[pos]).float()
    return logits, base, h


def gate_loss(gate_logit, label, mask):
    """Mean BCE over the ``mask`` slots (see ``gate_targets``: label 1 = the head fixes the slot)."""
    bce = F.binary_cross_entropy_with_logits(gate_logit.float(), label.float(), reduction="none")
    return (bce * mask).sum() / mask.sum().clamp_min(1)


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
def evaluate(draft, target, loader, args, gate=None) -> dict:
    """Scored against the target argmax on the slots that predict response tokens. The accepted
    length drafts greedily as at inference (the Markov head sees the drafted token). The per-slot
    accuracies give the Markov head the correct previous token instead, i.e. its input inside an
    accepted prefix: backbone, backbone + head, wrong -> right (fixed), right -> wrong (broken).
    With a gate: accepted length for each tau in ``args.gate_taus`` (``accept_len`` is the best
    of them) and with the oracle gate, per-slot statistics at the best tau's gate, the share of
    slots where the head changes whether the top-1 is right (``decisive``), and the gate's accuracy
    on those at 0.5. Gated lengths are computed from teacher-forced top-1s (exact, see
    ``teacher_forced_top``); ``accept_ungated`` drafts greedily and should match tau 0."""
    n = draft.block
    taus = [float(t) for t in args.gate_taus.split(",")] if gate is not None else []
    s = dict(base_ok=torch.zeros(n), final_ok=torch.zeros(n), fixed=torch.zeros(n), broken=torch.zeros(n),
             changed=torch.zeros(n), gate_ok=torch.zeros(n), gate_on=torch.zeros(n), decisive=torch.zeros(n),
             slots=torch.zeros(n), blocks=0, acc=0.0, acc_tau=torch.zeros(len(taus)), acc_oracle=0.0, ce=0.0, tv=0.0)
    keep = []     # per batch: (b_top, tf_top_full, y, valid, gate prob) for the per-slot stats at the best tau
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
            t_logits = draft.lm_head(last[pos]).float()
            tf, base, h = block_logits(draft, aux, ids, anchors, pos, args.stage)
        y, b_top = t_logits.argmax(-1), base.argmax(-1)
        loss_valid = valid & (b_top != y) if gate is not None else valid
        _, ce, tv = block_loss(tf, t_logits, ref, loss_valid, args.gamma, args.ce_weight, args.tv_weight)
        b = anchors.numel()
        if args.stage == "1":
            f_top = tf_top = b_top
        else:
            f_top = draft.chain(base, ids[anchors])[0]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tf_top, prev = teacher_forced_top(draft, base, ids[anchors], y)
        if gate is not None:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                gp = torch.sigmoid(gate(h, gate_input(draft, prev))).float()
            decisive, fixes = gate_targets(b_top, tf_top, y, valid)
            s["decisive"] += decisive.float().sum(0).cpu()
            s["gate_ok"] += (((gp > 0.5) == fixes) & decisive).float().sum(0).cpu()
            for j, t in enumerate(taus):
                s["acc_tau"][j] += accepted(torch.where(gp > t, tf_top, b_top), y, valid)
            s["acc_oracle"] += accepted(torch.where(decisive & fixes, tf_top, b_top), y, valid)
            keep.append((b_top.cpu(), tf_top.cpu(), y.cpu(), valid.cpu(), gp.cpu()))
        s["acc"] += accepted(f_top, y, valid)
        s["ce"] += ce * b
        s["tv"] += tv * b
        s["blocks"] += b
        s["slots"] += valid.float().sum(0).cpu()
        if gate is None:
            _slot_stats(s, b_top, tf_top, y, valid)
    nb, ns = max(s["blocks"], 1), s["slots"].clamp_min(1)
    out = {"accept_len": s["acc"] / nb, "ce": s["ce"] / nb, "tv": s["tv"] / nb, "blocks": s["blocks"]}
    if gate is not None:
        acc_tau = (s["acc_tau"] / nb).tolist()
        best = max(range(len(taus)), key=lambda j: acc_tau[j])
        for b_top, tf_top, y, valid, gp in keep:
            on = gp > taus[best]
            s["gate_on"] += (on & valid).float().sum(0)
            _slot_stats(s, b_top, torch.where(on, tf_top, b_top), y, valid)
        out.update(accept_len=acc_tau[best], accept_ungated=s["acc"] / nb, tau=taus[best],
                   accept_by_tau=dict(zip(map(str, taus), acc_tau)), accept_oracle=s["acc_oracle"] / nb,
                   gate_acc=(s["gate_ok"] / s["decisive"].clamp_min(1)).tolist(),
                   decisive=(s["decisive"] / ns).tolist(), gate_on=(s["gate_on"] / ns).tolist())
    return {**out, "base_acc": (s["base_ok"] / ns).tolist(), "final_acc": (s["final_ok"] / ns).tolist(),
            "fixed": (s["fixed"] / ns).tolist(), "broken": (s["broken"] / ns).tolist(),
            "changed": (s["changed"] / ns).tolist()}


def _slot_stats(s: dict, b_top, tf_top, y, valid) -> None:
    b_ok, tf_ok = (b_top == y) & valid, (tf_top == y) & valid
    s["base_ok"] += b_ok.float().sum(0).cpu()
    s["final_ok"] += tf_ok.float().sum(0).cpu()
    s["fixed"] += (~b_ok & tf_ok).float().sum(0).cpu()
    s["broken"] += (b_ok & ~tf_ok).float().sum(0).cpu()
    s["changed"] += ((tf_top != b_top) & valid).float().sum(0).cpu()


class LRControl:
    """Warmup, then constant, cut by ``decay`` after ``patience`` validations without a gain of
    ``min_delta``; ``stop`` is set at the plateau that follows the ``max_decays``-th cut."""

    def __init__(self, warmup: int, patience: int, min_delta: float, decay: float, max_decays: int):
        self.warmup, self.patience, self.min_delta = warmup, patience, min_delta
        self.decay, self.max_decays = decay, max_decays
        self.scale, self.decays, self.bad, self.ref, self.stop = 1.0, 0, 0, -math.inf, False

    def factor(self, step: int) -> float:
        return self.scale * min(1.0, (step + 1) / max(1, self.warmup))

    def observe(self, metric: float) -> None:
        if metric > self.ref + self.min_delta:
            self.ref, self.bad = metric, 0
            return
        self.bad += 1
        if self.bad < self.patience:
            return
        self.bad = 0
        if self.decays >= self.max_decays:
            self.stop = True
        else:
            self.scale *= self.decay
            self.decays += 1

    def state_dict(self) -> dict:
        return {k: getattr(self, k) for k in ("scale", "decays", "bad", "ref", "stop")}

    def load_state_dict(self, st: dict) -> None:
        for k, v in st.items():
            setattr(self, k, v)


def grad_norm(params) -> float:
    gs = [p.grad.detach().float().norm() for p in params if p.grad is not None]
    return float(torch.stack(gs).norm()) if gs else 0.0


def save(draft: DSparkDraft, out: Path, state: dict, gate: Gate | None = None) -> None:
    draft.save(out)
    if gate is not None:
        torch.save(gate.state_dict(), out / "gate.pt")
    torch.save(state, out / "trainer_state.pt")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=STAGES, required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--val", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--init-from", type=Path,
                    help="stage 2 / gate: a drafter whose backbone is loaded and frozen; ft: stage-2 drafter (all loaded)")
    ap.add_argument("--resume", type=Path, help="a saved checkpoint dir of this run (continues after its epoch)")
    ap.add_argument("--block", type=int, default=7)
    ap.add_argument("--layers", type=int, default=5)
    ap.add_argument("--markov-rank", type=int, default=256)
    ap.add_argument("--target-layers", default="1,9,17,25,33")
    ap.add_argument("--max-seq-len", type=int, default=6144,
                    help="longer prompt+response pairs get cut; 6144 is the generation's max-model-len, so none are")
    ap.add_argument("--max-anchors", type=int, default=64)
    ap.add_argument("--max-epochs", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=0,
                    help="run exactly this many optimizer steps, no plateau stop (0 = stop at the plateau)")
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-steps", type=int, default=75)
    ap.add_argument("--patience", type=int, default=2, help="validations without a gain before the lr is cut")
    ap.add_argument("--min-delta", type=float, default=0.005, help="accepted-length gain that counts")
    ap.add_argument("--lr-decay", type=float, default=0.5)
    ap.add_argument("--max-decays", type=int, default=3)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ce-weight", type=float, default=0.1)
    ap.add_argument("--tv-weight", type=float, default=0.9)
    ap.add_argument("--gamma", type=float, default=7.0, help="slot weight exp(-i / gamma)")
    ap.add_argument("--eval-every", type=int, default=625, help="optimizer steps between validations")
    ap.add_argument("--eval-limit", type=int, default=100, help="validation records (0 = all)")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mem-fraction", type=float, default=0.97,
                    help="cap on this process's share of GPU memory: past it allocations raise OOM instead of "
                         "spilling into system memory, which the Windows/WSL driver does silently and slowly "
                         "(0 = no cap)")
    ap.add_argument("--gate-weight", type=float, default=1.0, help="gate stage: weight of the gate BCE")
    ap.add_argument("--gate-taus", default="0,0.2,0.3,0.4,0.5,0.6,0.7,0.8,2",
                    help="gate stage: thresholds scored at validation (0 = head always on, 2 = never)")
    args = ap.parse_args()
    if (args.stage in INIT_MARKOV) != (args.init_from is not None):
        ap.error("--init-from is required for stages 2, ft and gate and only used there")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.mem_fraction > 0:
        torch.cuda.set_per_process_memory_fraction(args.mem_fraction)
    tok = AutoTokenizer.from_pretrained(args.target)
    target = AutoModelForCausalLM.from_pretrained(args.target, dtype=torch.bfloat16,
                                                  attn_implementation="sdpa").cuda().eval()
    target.requires_grad_(False)
    layer_ids = [int(x) for x in args.target_layers.split(",")]
    draft = build(draft_config(target.config, args.block, args.layers, args.markov_rank, layer_ids), target).cuda()
    if args.init_from:
        load_weights(draft, args.init_from, markov=INIT_MARKOV[args.stage])
    params = set_trainable(draft, args.stage)
    groups = {"bb": [p for n, p in draft.named_parameters() if p.requires_grad and not n.startswith("markov_head.")],
              "mk": [p for n, p in draft.named_parameters() if p.requires_grad and n.startswith("markov_head.")]}
    gate = Gate(draft.cfg["hidden_size"], args.markov_rank).cuda() if args.stage == "gate" else None
    groups["gt"] = list(gate.parameters()) if gate is not None else []
    params = params + groups["gt"]
    draft.train()

    train_set = ResponseDataset(args.train, tok, max_seq_len=args.max_seq_len, max_samples=args.max_samples)
    val_set = ResponseDataset(args.val, tok, max_seq_len=args.max_seq_len)
    gen = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(train_set, batch_size=1, shuffle=True, collate_fn=collate_single, generator=gen, num_workers=2)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False, collate_fn=collate_single, num_workers=2)
    per_epoch = math.ceil(len(loader) / args.grad_accum)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay, fused=True)
    ctl = LRControl(args.warmup_steps, args.patience, args.min_delta, args.lr_decay, args.max_decays)

    start_epoch, step, best, best_step = 0, 0, -1.0, 0
    if args.resume:
        load_weights(draft, args.resume, markov=True)
        if gate is not None:
            gate.load_state_dict(torch.load(args.resume / "gate.pt", map_location="cuda"))
        st = torch.load(args.resume / "trainer_state.pt", map_location="cpu", weights_only=False)
        opt.load_state_dict(st["optimizer"])
        ctl.load_state_dict(st["lr_control"])
        anchor_state = st["anchor_rng"]
        gen.set_state(st["loader_rng"])
        start_epoch, step, best, best_step = st["epoch"] + 1, st["step"], st["best"], st["best_step"]
    budget = f"exactly {args.max_steps}" if args.max_steps else f"plateau stop, <= {args.max_epochs * per_epoch}"
    print(f"stage={args.stage} trainable={sum(p.numel() for p in params) / 1e6:.1f}M "
          f"(backbone {sum(p.numel() for p in groups['bb']) / 1e6:.1f}M, markov {sum(p.numel() for p in groups['mk']) / 1e6:.1f}M) "
          f"train={len(train_set)} val={len(val_set)} updates/epoch={per_epoch} updates: {budget} "
          f"start_epoch={start_epoch}", flush=True)

    def set_lr() -> None:
        for g in opt.param_groups:
            g["lr"] = args.lr * ctl.factor(step)

    args.out.mkdir(parents=True, exist_ok=True)
    log = (args.out / "metrics.jsonl").open("a", encoding="utf-8")
    anchor_rng = torch.Generator().manual_seed(args.seed + 1)
    if args.resume:
        anchor_rng.set_state(anchor_state)

    def validate(epoch: int) -> None:
        nonlocal best, best_step
        draft.eval()
        m = evaluate(draft, target, val_loader, args, gate)
        draft.train()
        ctl.observe(m["accept_len"])
        m["lr"] = args.lr * ctl.factor(step)
        extra = ""
        if gate is not None:
            extra = (f"  accept by tau {' '.join(f'{t}:{v:.3f}' for t, v in m['accept_by_tau'].items())} "
                     f"(best tau {m['tau']}) oracle {m['accept_oracle']:.3f} ungated {m['accept_ungated']:.3f}\n"
                     f"  decisive  {' '.join(f'{v:.3f}' for v in m['decisive'])}\n"
                     f"  gate_acc  {' '.join(f'{v:.3f}' for v in m['gate_acc'])}\n"
                     f"  gate_on   {' '.join(f'{v:.3f}' for v in m['gate_on'])}\n")
        print(f"val epoch={epoch} step={step} accept_len={m['accept_len']:.3f} ce={m['ce']:.3f} tv={m['tv']:.3f} "
              f"next_lr={m['lr']:.2e} decays={ctl.decays} stop={ctl.stop}\n{extra}"
              f"  base_acc  {' '.join(f'{v:.3f}' for v in m['base_acc'])}\n"
              f"  final_acc {' '.join(f'{v:.3f}' for v in m['final_acc'])}\n"
              f"  fixed     {' '.join(f'{v:.3f}' for v in m['fixed'])}\n"
              f"  broken    {' '.join(f'{v:.3f}' for v in m['broken'])}\n"
              f"  changed   {' '.join(f'{v:.3f}' for v in m['changed'])}", flush=True)
        log.write(json.dumps({"type": "val", "epoch": epoch, "step": step, **m}) + "\n")
        log.flush()
        if m["accept_len"] > best:
            best, best_step = m["accept_len"], step
            save(draft, args.out / "best", dict(epoch=epoch, step=step, best=best, tau=m.get("tau"),
                                                args=vars(args)), gate)

    def finished() -> bool:
        return step >= args.max_steps if args.max_steps else ctl.stop

    t0, win, last_val = time.time(), [], -1
    for epoch in range(start_epoch, 10**9 if args.max_steps else args.max_epochs):
        if finished():
            break
        for i, raw in enumerate(loader):
            ids, mask = raw["input_ids"][0].cuda(), raw["loss_mask"][0].cuda()
            anchors = pick_anchors(mask, args.max_anchors, anchor_rng)
            if anchors.numel():
                pos, ref, valid = slots(ids, mask, anchors, args.block)
                aux, last = target_features(target, ids, draft.layer_ids)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits, base, h = block_logits(draft, aux, ids, anchors, pos, args.stage)
                    with torch.no_grad():
                        t_logits = draft.lm_head(last[pos])
                if gate is None:
                    loss, ce, tv = block_loss(logits, t_logits, ref, valid, args.gamma, args.ce_weight, args.tv_weight)
                    g_l = 0.0
                else:
                    y, b_top = t_logits.argmax(-1), base.argmax(-1)
                    wrong = valid & (b_top != y)
                    loss, ce, tv = block_loss(logits, t_logits, ref, wrong, args.gamma, args.ce_weight, args.tv_weight)
                    decisive, fixes = gate_targets(b_top, logits.detach().argmax(-1), y, valid)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        g = gate_loss(gate(h.detach(), gate_input(draft, ids[pos])), fixes, decisive)
                    loss, g_l = loss + args.gate_weight * g, g.item()
                (loss / args.grad_accum).backward()
                win.append((loss.item(), ce, tv, g_l))
            if (i + 1) % args.grad_accum and i + 1 != len(loader):
                continue
            g_bb, g_mk, g_gt = grad_norm(groups["bb"]), grad_norm(groups["mk"]), grad_norm(groups["gt"])
            gnorm = torch.nn.utils.clip_grad_norm_(params, args.grad_clip).item()
            set_lr()
            lr = opt.param_groups[0]["lr"]
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_every == 0 and win:
                l, c, t, gl = (sum(x) / len(win) for x in zip(*win))
                print(f"epoch={epoch} step={step} loss={l:.4f} ce={c:.3f} tv={t:.3f} gate_bce={gl:.4f} "
                      f"gnorm={gnorm:.3f} (bb {g_bb:.3f} mk {g_mk:.4f} gt {g_gt:.4f}) lr={lr:.2e} "
                      f"{time.time() - t0:.0f}s mem={torch.cuda.max_memory_allocated() / 2**30:.1f}GB", flush=True)
                log.write(json.dumps({"type": "train", "epoch": epoch, "step": step, "loss": l, "ce": c, "tv": t,
                                      "gate_bce": gl, "gnorm": gnorm, "gnorm_bb": g_bb, "gnorm_mk": g_mk,
                                      "gnorm_gt": g_gt, "lr": lr, "sec": time.time() - t0,
                                      "mem_gb": torch.cuda.max_memory_allocated() / 2**30}) + "\n")
                log.flush()
                win = []
            if step % args.eval_every == 0:
                validate(epoch)
                last_val = step
            if finished():
                break
        if last_val != step:
            validate(epoch)
            last_val = step
        save(draft, args.out / "last", dict(optimizer=opt.state_dict(), lr_control=ctl.state_dict(),
                                            loader_rng=gen.get_state(), anchor_rng=anchor_rng.get_state(),
                                            epoch=epoch, step=step, best=best, best_step=best_step,
                                            args=vars(args)), gate)
    (args.out / "done.json").write_text(json.dumps(dict(steps=step, best=best, best_step=best_step,
                                                        decays=ctl.decays, stopped=ctl.stop,
                                                        final_lr=args.lr * ctl.scale)) + "\n")
    print(f"done: {step} updates, best accept_len {best:.3f} at step {best_step}", flush=True)
    log.close()


if __name__ == "__main__":
    main()
