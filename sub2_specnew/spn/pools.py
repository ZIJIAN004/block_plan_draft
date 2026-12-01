"""Tensor helpers for candidate pools and their coverage (torch only, no model code).

Shapes: ``n`` positions, ``V`` vocabulary, ``d`` hidden size, ``D`` future steps.
A pool is a bool mask ``[n, V]``; every pool leaves out the token already known at
the position (``exclude``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


def first_occurrence(cand: torch.Tensor) -> torch.Tensor:
    """[n, m] ids -> [n, m] bool, True where the id has not appeared earlier in its row."""
    srt, idx = cand.sort(dim=1, stable=True)
    first_sorted = torch.ones_like(srt, dtype=torch.bool)
    first_sorted[:, 1:] = srt[:, 1:] != srt[:, :-1]
    out = torch.empty_like(first_sorted)
    out.scatter_(1, idx, first_sorted)
    return out


def topk_ids(scores: torch.Tensor, m: int, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-m ids of ``scores`` [n, V] restricted to ``mask`` ([V] or [n, V]); returns (ids, valid)."""
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    m = min(m, scores.shape[1])
    val, ids = scores.topk(m, dim=1)
    return ids, torch.isfinite(val)


def interleave(*ranked: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Round-robin merge of several (ids [n, m], valid [n, m]) lists of equal width."""
    ids = torch.stack([r[0] for r in ranked], dim=2).flatten(1)
    valid = torch.stack([r[1] for r in ranked], dim=2).flatten(1)
    return ids, valid


def merge_sources(sources: list[tuple[torch.Tensor, torch.Tensor, int]], k: int, exclude: torch.Tensor,
                  vocab_size: int) -> torch.Tensor:
    """Build pools of at most ``k`` ids per row.

    ``sources`` is a list of (ids [n, m], valid [n, m], quota). Each source in order adds
    up to ``quota`` new ids (skipping ``exclude`` [n], invalid entries and ids already
    taken). If the pool is still below ``k``, the leftovers of the sources fill it in
    the same order.
    """
    n = exclude.shape[0]
    dev = exclude.device
    chosen = torch.zeros(n, vocab_size, dtype=torch.bool, device=dev)
    count = torch.zeros(n, dtype=torch.long, device=dev)

    def take(ids: torch.Tensor, valid: torch.Tensor, limit: torch.Tensor) -> None:
        nonlocal count
        ok = valid & (ids != exclude[:, None]) & first_occurrence(ids) & ~chosen.gather(1, ids)
        sel = ok & (ok.long().cumsum(1) <= limit[:, None])
        rows, cols = sel.nonzero(as_tuple=True)
        chosen[rows, ids[rows, cols]] = True
        count = count + sel.sum(1)

    for ids, valid, quota in sources:
        take(ids, valid, torch.clamp(torch.minimum(torch.full_like(count, quota), k - count), min=0))
    for ids, valid, _ in sources:
        take(ids, valid, torch.clamp(k - count, min=0))
    return chosen


def coverage(chosen: torch.Tensor, futures: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """chosen [n, V], futures [n, D] -> (hit [n, D], chain [n, D]); chain[:, j] = hit[:, :j+1].all()."""
    hit = chosen.gather(1, futures)
    chain = hit.long().cumprod(dim=1).bool()
    return hit, chain


def ortho_residual(q: torch.Tensor, basis: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Remove from q [n, d] its projection on span{basis[:, j] : mask[:, j]} (basis [n, b, d]).

    Modified Gram-Schmidt in float32; directions with ``mask`` False or (numerically)
    already in the span are skipped.
    """
    q = q.float()
    basis = basis.float()
    units: list[torch.Tensor] = []
    r = q
    for j in range(basis.shape[1]):
        v = basis[:, j]
        for u in units:
            v = v - (v * u).sum(-1, keepdim=True) * u
        nv = v.norm(dim=-1, keepdim=True)
        keep = mask[:, j:j + 1] & (nv > eps * q.norm(dim=-1, keepdim=True).clamp_min(1.0))
        u = torch.where(keep, v / nv.clamp_min(eps), torch.zeros_like(v))
        units.append(u)
        r = r - (r * u).sum(-1, keepdim=True) * u
    return r


def context_mask(prompt_ids: torch.Tensor, resp_ids: torch.Tensor, n_pos: int, vocab_size: int) -> torch.Tensor:
    """[n_pos, V] bool: row i marks every id in the prompt or in resp_ids[: i + 1]."""
    dev = resp_ids.device
    in_prompt = torch.zeros(vocab_size, dtype=torch.bool, device=dev)
    in_prompt[prompt_ids] = True
    big = torch.iinfo(torch.long).max
    first = torch.full((vocab_size,), big, dtype=torch.long, device=dev)
    first.scatter_reduce_(0, resp_ids, torch.arange(len(resp_ids), device=dev), reduce="amin")
    rows = torch.arange(n_pos, device=dev)[:, None]
    return in_prompt[None, :] | (first[None, :] <= rows)


@dataclass
class Tally:
    """Running sums of hit and chain counts per (eval set, pool)."""
    steps: int
    n: dict = field(default_factory=dict)
    hit: dict = field(default_factory=dict)
    chain: dict = field(default_factory=dict)

    def add(self, key: tuple[str, str], hit: torch.Tensor, chain: torch.Tensor) -> None:
        if key not in self.n:
            self.n[key] = 0
            self.hit[key] = [0] * self.steps
            self.chain[key] = [0] * self.steps
        self.n[key] += hit.shape[0]
        for j, (h, c) in enumerate(zip(hit.sum(0).tolist(), chain.sum(0).tolist())):
            self.hit[key][j] += h
            self.chain[key][j] += c

    def summary(self, group_of) -> dict:
        """{group: {pool: {n, recall[D], chain[D], tau}}}; ``group_of(set_name)`` names the group."""
        sums: dict = {}
        for (set_name, pool), n in self.n.items():
            for g in (set_name, group_of(set_name), "all"):
                s = sums.setdefault(g, {}).setdefault(pool, {"n": 0, "hit": [0] * self.steps,
                                                             "chain": [0] * self.steps})
                s["n"] += n
                s["hit"] = [a + b for a, b in zip(s["hit"], self.hit[(set_name, pool)])]
                s["chain"] = [a + b for a, b in zip(s["chain"], self.chain[(set_name, pool)])]
        out: dict = {}
        for g, pools in sums.items():
            for pool, s in pools.items():
                rec = [h / s["n"] for h in s["hit"]]
                ch = [c / s["n"] for c in s["chain"]]
                out.setdefault(g, {})[pool] = {"n": s["n"], "recall": rec, "chain": ch, "tau": 1 + sum(ch)}
        return out
