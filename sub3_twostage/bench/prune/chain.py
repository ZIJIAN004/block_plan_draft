"""Greedy DSpark drafting with a pruned Markov head. Pure torch, no vLLM import (CPU tests: bench/test_prune.py).

At slot k the full head picks argmax_v base[v] + W1[prev]·W2[v] over the whole draft vocabulary. The probe scores only
the backbone's top 8 and bounds every other token by z9 + mumax[prev], mumax[x] = max_v W1[x]·W2[v]:
  certified  best top-8 score > bound: the full head must pick the same token, no full head needed (lossless)
  closed     not certified, gate says the head is not worth it: keep the backbone's argmax (prune_gate only, lossy)
  open       everything else: the full head decides
The certificate compares the bound with the best corrected top-8 score, whichever of the 8 holds it. tsd/whitebox.py's
feasible() certifies only when the backbone's top-1 stays the winner, a subset of these slots.

A CUDA graph cannot skip work depending on data, so drafting is split:
  first_pass  fixed shapes, captured with the backbone: the whole chain, every open slot guessing its top-8 winner
  repair      eager: the full head on the open slots only, all at once; behind a wrong guess the chain is redone
The result equals the slot-by-slot walk exactly.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import torch

K = 8
COUNTERS = ("slots", "certified", "closed", "open", "guess_wrong", "audit_certified_wrong", "audit_closed_wrong")


@dataclass
class Head:
    w1: torch.Tensor  # [V_target, r]
    w2: torch.Tensor  # [V, r]
    bias: Callable[[torch.Tensor], torch.Tensor]  # target ids [n] -> [n, V], the drafter's own full head
    to_target: Callable[[torch.Tensor], torch.Tensor]  # draft ids -> target ids
    mumax: torch.Tensor = None  # [V_target] float32, see compute_mumax
    w2_mean: torch.Tensor = None
    gate: "Gate | None" = None
    argmax: Callable[[torch.Tensor], torch.Tensor] = lambda logits: logits.argmax(-1)  # must take the lowest id on ties

    def __post_init__(self):
        self.mumax = compute_mumax(self.w1, self.w2)
        self.w2_mean = self.w2.float().mean(0)


@torch.no_grad()
def compute_mumax(w1, w2, chunk=512):
    """max_v W1[x]·W2[v] for every x, raised by more than the float32 accumulation error of the head's own matmul."""
    w1, w2 = w1.float(), w2.float()
    top = torch.cat([(w1[s:s + chunk] @ w2.T).max(-1).values for s in range(0, w1.shape[0], chunk)])
    return top + 1e-5 * w1.norm(dim=-1) * w2.norm(dim=-1).max()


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


@dataclass
class Draft:
    """State of one batch of blocks, every tensor [B, N, ...]. Fixed buffers, so a graph can write into them."""
    base: torch.Tensor  # [B, N, V] backbone logits in the head's dtype
    prev0: torch.Tensor  # [B] target id of the anchor token
    z: torch.Tensor  # [B, N, 9] top base logits
    idx: torch.Tensor  # [B, N, 9]
    stats: torch.Tensor  # [B, N, 5] gate only: z1-z2, z1-z5, p1, H16, logsumexp
    toks: torch.Tensor  # [B, N] draft ids
    certified: torch.Tensor
    closed: torch.Tensor
    open: torch.Tensor
    surv: torch.Tensor  # [B, N + 1] gate only: estimated probability that the chain is still accepted

    @classmethod
    def buffers(cls, batch, block, vocab, dtype, device):
        def zeros(*shape, dtype=torch.float32):
            return torch.zeros(batch, *shape, dtype=dtype, device=device)
        return cls(zeros(block, vocab, dtype=dtype), zeros(dtype=torch.int64), zeros(block, K + 1, dtype=dtype),
                   zeros(block, K + 1, dtype=torch.int64), zeros(block, 5), zeros(block, dtype=torch.int64),
                   *(zeros(block, dtype=torch.bool) for _ in range(3)), zeros(block + 1))

    def rows(self, index):
        """A slice shares memory with the buffers; an index tensor copies."""
        return Draft(*(getattr(self, name)[index] for name in self.__dataclass_fields__))


def _slot(head, d, k, prev):
    """(token, certified, closed, open, survival after k) of slot k for all rows, given the previous target ids."""
    u = head.w1[prev]
    z, idx, dtype = d.z[:, k], d.idx[:, k], d.base.dtype
    delta = (head.w2[idx[:, :K]].float() * u.float().unsqueeze(1)).sum(-1)
    mu = head.mumax[prev]
    # The same roundings as the full head (matmul -> dtype, sum -> dtype). Rounding is monotone, so the bound holds for
    # rounded scores. Ties: equal to the bound = not certified; inside the top 8 the lowest id wins, as argmax does.
    score = z[:, :K] + delta.to(dtype)
    best = score.max(-1, keepdim=True).values
    token = idx[:, :K].masked_fill(score != best, torch.iinfo(torch.int64).max).min(-1).values
    certified = best.squeeze(-1) > z[:, K] + mu.to(dtype)
    if head.gate is None:
        return token, certified, torch.zeros_like(certified), ~certified, d.surv[:, k]
    # the gate's features, as whitebox.probe8 (float32, relative to the backbone's top-1)
    zf, (m, m5, p1, h16, lse) = z.float(), d.stats[:, k].unbind(-1)
    s = zf[:, :K] + delta
    gap8 = s[:, 1:].max(-1).values - s[:, 0]
    p = (zf[:, :K] - lse.unsqueeze(-1)).exp()
    w = p * (delta - (u.float() * head.w2_mean).sum(-1, keepdim=True)).clamp(max=60).exp()
    phat = torch.maximum(p1, w.max(-1).values / ((1 - p.sum(-1)).clamp_min(0) + w.sum(-1)).clamp_min(1e-12))
    features = torch.stack([m, m5, p1, h16, delta[:, 0], gap8, (gap8 > 0).float(), zf[:, K] + mu - s[:, 0],
                            zf[:, 1] + mu - s[:, 0], u.float().norm(dim=-1), d.surv[:, k]], -1)
    opens = head.gate.opens(features, k) & ~certified
    closed = ~certified & ~opens
    # a closed slot keeps the full argmax of the backbone, lowest id on ties
    top = idx[:, :K].masked_fill(z[:, :K] != z[:, :1], torch.iinfo(torch.int64).max).min(-1).values
    return torch.where(closed, top, token), certified, closed, opens, d.surv[:, k] * phat


def _chain(head, d, after=None, first_slot=0):
    """Walk the slots; with `after` [B], only slots > after[b] are rewritten."""
    for k in range(first_slot, d.toks.shape[1]):
        prev = d.prev0 if k == 0 else head.to_target(d.toks[:, k - 1])
        new = _slot(head, d, k, prev)
        targets = (d.toks[:, k], d.certified[:, k], d.closed[:, k], d.open[:, k], d.surv[:, k + 1])
        for target, value in zip(targets, new):
            target.copy_(value if after is None else torch.where(k > after, value, target))


def first_pass(head, d, base, prev0):
    d.base.copy_(base)
    d.prev0.copy_(prev0)
    z, idx = d.base.topk(16 if head.gate is not None else K + 1, -1)
    d.z.copy_(z[..., :K + 1])
    d.idx.copy_(idx[..., :K + 1])
    d.surv[:, 0].fill_(1.0)
    if head.gate is not None:
        z, lse = z.float(), d.base.float().logsumexp(-1)
        q = z.softmax(-1)
        d.stats.copy_(torch.stack([z[..., 0] - z[..., 1], z[..., 0] - z[..., 4], (z[..., 0] - lse).exp(),
                                   -(q * q.clamp_min(1e-12).log()).sum(-1), lse], -1))
    _chain(head, d)


def _previous(head, d, b, k):
    return torch.where(k == 0, d.prev0[b], head.to_target(d.toks[b, (k - 1).clamp_min(0)]))


def repair(head, d):
    """Decide the open slots with the full head. Returns (full-head rows computed, rounds, host syncs, seconds).
    The seconds start when the first sync returns: before that the host only waits for the graph."""
    settled = torch.zeros_like(d.open)
    rows = rounds = syncs = 0
    start = None
    while True:
        b, k = (d.open & ~settled).nonzero(as_tuple=True)
        syncs += 1
        start = start or time.perf_counter()
        if len(b) == 0:
            break
        rounds, rows = rounds + 1, rows + len(b)
        full = head.argmax(d.base[b, k] + head.bias(_previous(head, d, b, k)))
        n = d.toks.shape[1]
        wrong_at = torch.where(full != d.toks[b, k], k, n)
        first = torch.full((len(d.toks),), n, device=k.device).scatter_reduce_(0, b, wrong_at, "amin")
        # up to the first wrong guess of a row, every guess had the right prefix: those slots are final
        settled[b, k] = k <= first[b]
        d.toks[b, k] = torch.where(k == first[b], full, d.toks[b, k])
        host = first.tolist()
        syncs += 1
        redo = [r for r, slot in enumerate(host) if slot < n - 1]
        if redo:
            index = torch.tensor(redo, device=k.device)
            part = d.rows(index)
            _chain(head, part, first[index], min(host[r] for r in redo) + 1)
            for name in ("toks", "certified", "closed", "open", "surv"):
                getattr(d, name)[index] = getattr(part, name)
        if min(host) >= n:
            break
    return rows, rounds, syncs, time.perf_counter() - start


def count(head, d, guesses, audit=False):
    """COUNTERS of one batch as a device tensor. audit: also run the full head on every slot (costs what stock does)."""
    out = [torch.tensor(d.toks.numel(), device=d.toks.device), d.certified.sum(), d.closed.sum(), d.open.sum(),
           (guesses != d.toks).sum()]
    if audit:
        n = d.toks.shape[1]
        b, k = (x.flatten() for x in torch.meshgrid(torch.arange(len(d.toks), device=d.toks.device),
                                                   torch.arange(n, device=d.toks.device), indexing="ij"))
        wrong = (head.argmax(d.base[b, k] + head.bias(_previous(head, d, b, k))) != d.toks[b, k]).view_as(d.toks)
        out += [(wrong & d.certified).sum(), (wrong & d.closed).sum()]
    else:
        out += [out[0] * 0] * 2
    return torch.stack(out)
