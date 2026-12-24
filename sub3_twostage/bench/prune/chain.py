"""Greedy DSpark drafting with a pruned Markov head. No vLLM import.

At slot k the full head picks argmax_v base[v] + W1[prev]·W2[v] over the whole draft vocabulary. The probe scores only
the backbone's top 8 and bounds every other token by z9 + mumax[prev], mumax[x] = max_v W1[x]·W2[v]:
  certified  best top-8 score > bound: the full head must pick the same token, no full head needed (lossless)
  closed     not certified, gate says the head is not worth it: keep the backbone's argmax (prune_gate only, lossy)
  open       everything else: the full head decides
The certificate compares the bound with the best corrected top-8 score, whichever of the 8 holds it. tsd/whitebox.py's
feasible() certifies only when the backbone's top-1 stays the winner, a subset of these slots.

This is the reference, slot by slot in plain torch. The benchmark runs kernels.py, the same walk on the GPU.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import torch

K = 8
KINDS = ("certified", "closed", "open")


@dataclass
class Head:
    w1: torch.Tensor  # [V, r]
    w2: torch.Tensor  # [V, r]
    gate: "Gate | None" = None

    def __post_init__(self):
        self.slack = dot_slack(self.w1, self.w2)
        self.mumax = compute_mumax(self.w1, self.w2)
        self.w2_mean = self.w2.float().mean(0)

    def bias(self, prev):
        return torch.nn.functional.linear(self.w1[prev], self.w2)


@contextmanager
def exact_float32():
    """The bounds below assume true float32 products: no TF32, no autocast, whatever the engine has switched on."""
    precision = torch.get_float32_matmul_precision()  # also holds what allow_tf32 was set to
    torch.set_float32_matmul_precision("highest")
    try:
        with torch.autocast("cuda", enabled=False), torch.autocast("cpu", enabled=False):
            yield
    finally:
        torch.set_float32_matmul_precision(precision)


@torch.no_grad()
def dot_slack(w1, w2):
    """Per previous token: how far two float32 evaluations of W1[x]·W2[v] can be apart, whatever their summation order.
    Each is within r·2^-24·|W1[x]|·|W2[v]| of the exact value (bfloat16 products are exact in float32);
    the 0.001 covers the higher-order terms and the norms' own rounding up to the rank checked here."""
    if w1.shape[1] > 1024:
        raise ValueError("the rounding slack is only shown for ranks up to 1024")
    w1, w2 = w1.float(), w2.float()
    return 2.001 * w1.shape[1] * 2 ** -24 * w1.norm(dim=-1) * w2.norm(dim=-1).max()


@torch.no_grad()
def compute_mumax(w1, w2, chunk=512):
    """max_v W1[x]·W2[v] for every x, raised by more than the float32 accumulation error of the head's own matmul."""
    slack = dot_slack(w1, w2)
    w1, w2 = w1.float(), w2.float()
    with exact_float32():
        top = torch.cat([(w1[s:s + chunk] @ w2.T).max(-1).values for s in range(0, w1.shape[0], chunk)])
    return top + slack


class Gate:
    """MicroGate of tsd/whitebox.py: 11 standardised features + slot one-hot -> MLP."""

    def __init__(self, ckpt, block, device, threshold=0.0):
        state = {k: v.float().to(device) for k, v in ckpt["state"].items()}
        self.mu, self.sd = ckpt["mu"].float().to(device), ckpt["sd"].float().clamp_min(1e-6).to(device)
        self.ln, self.l1, self.l2 = ((state[f"net.{i}.weight"], state[f"net.{i}.bias"]) for i in (0, 1, 3))
        width = self.l1[0].shape[1]
        if self.mu.numel() != 11 or width != 11 + block:
            raise ValueError(f"gate is for blocks of {width - self.mu.numel()} slots, the draft has {block}")
        self.eye, self.threshold = torch.eye(block, device=device), threshold

    def opens(self, features, k):
        x = torch.cat([(features - self.mu) / self.sd, self.eye[k].expand(len(features), -1)], -1)
        x = torch.nn.functional.layer_norm(x, x.shape[-1:], *self.ln)
        x = torch.nn.functional.silu(torch.nn.functional.linear(x, *self.l1))
        return torch.nn.functional.linear(x, *self.l2).squeeze(-1) > self.threshold


def _slot(head, k, base, z, idx, stats, prev, surv):
    """(token, certified, closed, open, survival after k) of slot k for all rows, given the previous tokens."""
    u, dtype = head.w1[prev], base.dtype
    delta = (head.w2[idx[:, :K]].float() * u.float().unsqueeze(1)).sum(-1)
    mu = head.mumax[prev]
    # The same roundings as the full head (matmul -> dtype, sum -> dtype). Rounding is monotone, so the bound holds for
    # rounded scores. Ties: equal to the bound = not certified; inside the top 8 the lowest id wins, as argmax does.
    score = z[:, :K] + delta.to(dtype)
    best = score.max(-1, keepdim=True).values
    token = idx[:, :K].masked_fill(score != best, torch.iinfo(torch.int64).max).min(-1).values
    certified = best.squeeze(-1) > z[:, K] + mu.to(dtype)
    opens, closed = ~certified, torch.zeros_like(certified)
    if head.gate is not None:
        # the gate's features, as whitebox.probe8 (float32, relative to the backbone's top-1)
        zf, (m, m5, p1, h16, lse) = z.float(), stats.unbind(-1)
        s = zf[:, :K] + delta
        gap8 = s[:, 1:].max(-1).values - s[:, 0]
        p = (zf[:, :K] - lse.unsqueeze(-1)).exp()
        w = p * (delta - (u.float() * head.w2_mean).sum(-1, keepdim=True)).clamp(max=60).exp()
        phat = torch.maximum(p1, w.max(-1).values / ((1 - p.sum(-1)).clamp_min(0) + w.sum(-1)).clamp_min(1e-12))
        features = torch.stack([m, m5, p1, h16, delta[:, 0], gap8, (gap8 > 0).float(), zf[:, K] + mu - s[:, 0],
                                zf[:, 1] + mu - s[:, 0], u.float().norm(dim=-1), surv], -1)
        opens = head.gate.opens(features, k) & ~certified
        closed, surv = ~certified & ~opens, surv * phat
        # a closed slot keeps the full argmax of the backbone, lowest id on ties
        top = idx[:, :K].masked_fill(z[:, :K] != z[:, :1], torch.iinfo(torch.int64).max).min(-1).values
        token = torch.where(closed, top, token)
    full = (base + head.bias(prev)).argmax(-1)
    return torch.where(opens, full, token), certified, closed, opens, surv


def walk(head, base, prev):
    """(tokens, kind) of a batch of blocks, both [B, N]; kind indexes KINDS. base [B, N, V] in the head's dtype."""
    z, idx = (x[..., :16] for x in base.sort(dim=-1, descending=True, stable=True))  # the lowest id first among equals
    zf, lse = z.float(), base.float().logsumexp(-1)
    q = zf.softmax(-1)
    stats = torch.stack([zf[..., 0] - zf[..., 1], zf[..., 0] - zf[..., 4], (zf[..., 0] - lse).exp(),
                         -(q * q.clamp_min(1e-12).log()).sum(-1), lse], -1)
    surv, toks, kinds = torch.ones(len(base), device=base.device), [], []
    for k in range(base.shape[1]):
        prev, _, closed, opens, surv = _slot(head, k, base[:, k], z[:, k], idx[:, k], stats[:, k], prev, surv)
        toks.append(prev)
        kinds.append(closed + 2 * opens)
    return torch.stack(toks, 1), torch.stack(kinds, 1)
