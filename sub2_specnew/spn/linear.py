"""Closed-form ridge regression from streamed sums, and spherical k-means (torch only)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


class Ridge:
    """y ~ x W + b, fitted from accumulated X^T X and X^T Y in float64."""

    def __init__(self, d_in: int, d_out: int, device: torch.device | str):
        self.xtx = torch.zeros(d_in + 1, d_in + 1, dtype=torch.float64, device=device)
        self.xty = torch.zeros(d_in + 1, d_out, dtype=torch.float64, device=device)
        self.n = 0
        self.w: torch.Tensor | None = None

    def add(self, x: torch.Tensor, y: torch.Tensor) -> None:
        x = torch.cat([x.double(), torch.ones(x.shape[0], 1, dtype=torch.float64, device=x.device)], dim=1)
        self.xtx += x.T @ x
        self.xty += x.T @ y.double()
        self.n += x.shape[0]

    def solve(self, lam: float) -> torch.Tensor:
        """``lam`` is relative to the mean diagonal of X^T X; the bias is not penalized."""
        a = self.xtx.clone()
        d = a.shape[0] - 1
        a[range(d), range(d)] += lam * a.diagonal()[:d].mean()
        self.w = torch.linalg.solve(a, self.xty).float()
        return self.w

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        assert self.w is not None, "call solve() first"
        return x.float() @ self.w[:-1] + self.w[-1]

    def state_dict(self) -> dict:
        return {"w": self.w, "n": self.n}


@torch.no_grad()
def spherical_kmeans(w: torch.Tensor, k: int, iters: int = 10, seed: int = 0,
                     chunk: int = 16384) -> tuple[torch.Tensor, torch.Tensor]:
    """Cluster the rows of w [V, d] by cosine (k-means++ seeding); returns (assign [V], unit centroids [k, d])."""
    x = F.normalize(w.float(), dim=-1)
    g = torch.Generator().manual_seed(seed)
    picks = [int(torch.randint(x.shape[0], (1,), generator=g))]
    best = x @ x[picks[0]]
    for _ in range(1, k):
        dist = (1 - best).clamp_min(0) ** 2
        picks.append(int(torch.multinomial(dist.cpu() + 1e-12, 1, generator=g)))
        best = torch.maximum(best, x @ x[picks[-1]])
    cent = x[picks].clone()
    assign = torch.empty(x.shape[0], dtype=torch.long, device=x.device)
    for _ in range(iters):
        for s in range(0, x.shape[0], chunk):
            assign[s:s + chunk] = (x[s:s + chunk] @ cent.T).argmax(1)
        sums = torch.zeros_like(cent).index_add_(0, assign, x)
        counts = torch.bincount(assign, minlength=k)
        cent = torch.where((counts > 0)[:, None], F.normalize(sums, dim=-1), cent)
    for s in range(0, x.shape[0], chunk):
        assign[s:s + chunk] = (x[s:s + chunk] @ cent.T).argmax(1)
    return assign, cent
