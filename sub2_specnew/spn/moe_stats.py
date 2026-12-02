"""Routing statistics on expert-id tensors (torch only, no model code).

Shapes: ``L`` MoE layers, ``T`` positions, ``E`` experts, ``k`` experts per token.
``ids`` [L, T, k] are the experts each position uses; ``onehot`` [L, T, E] bool.
"""

from __future__ import annotations

import torch


def to_onehot(ids: torch.Tensor, n_experts: int) -> torch.Tensor:
    oh = torch.zeros(*ids.shape[:2], n_experts, dtype=torch.bool, device=ids.device)
    oh.scatter_(2, ids, True)
    return oh


def window_union(onehot: torch.Tensor, k: int) -> torch.Tensor:
    """[L, T, E] -> [L, T - k + 1]: distinct experts per layer over positions t .. t+k-1."""
    c = torch.cat([torch.zeros_like(onehot[:, :1], dtype=torch.int32), onehot.int().cumsum(1, dtype=torch.int32)], 1)
    return ((c[:, k:] - c[:, :-k]) > 0).sum(-1)


def random_union(onehot: torch.Tensor, k: int, n_sets: int, gen: torch.Generator) -> torch.Tensor:
    """[L, n_sets]: distinct experts over k positions drawn without replacement from the same sequence."""
    t = onehot.shape[1]
    idx = torch.stack([torch.randperm(t, generator=gen)[:k] for _ in range(n_sets)]).to(onehot.device)   # [S, k]
    return onehot[:, idx].any(2).sum(-1)


def uniform_union(n_experts: int, top_k: int, k: int) -> float:
    """Expected distinct experts over k tokens that each pick top_k of n_experts uniformly at random."""
    return n_experts * (1 - (1 - top_k / n_experts) ** k)


def window_mean(x: torch.Tensor, k: int) -> torch.Tensor:
    """[T] -> [T - k + 1] mean over t .. t+k-1."""
    c = torch.cat([x.new_zeros(1), x.cumsum(0)])
    return (c[k:] - c[:-k]) / k


def lookahead_hits(logits: torch.Tensor, onehot: torch.Tensor, m: int, j: int) -> tuple[int, int]:
    """Experts of position t+j that are among the top-m router logits at position t.

    logits [L, T, E], onehot [L, T, E]; returns (hits, total experts of t+j) summed over L and t.
    """
    t = logits.shape[1]
    if j >= t:
        return 0, 0
    top = logits[:, :t - j].topk(m, dim=-1).indices
    pred = torch.zeros_like(onehot[:, :t - j])
    pred.scatter_(2, top, True)
    tgt = onehot[:, j:]
    return int((pred & tgt).sum()), int(tgt.sum())


def frequency_recall(counts: torch.Tensor, m: int) -> float:
    """counts [L, E] expert use; share of uses covered by each layer's m most used experts."""
    return float(counts.sort(dim=1, descending=True).values[:, :m].sum() / counts.sum())
