"""Sequential heads that add a logit bias to the block backbone, all of the form ``W2 @ feature``.

  vanilla   feature = W1[prev]                          (the Markov head in ``tsd.dspark``)
  ctx       feature = silu(e + A @ h)                   (previous token and backbone hidden state)
  rnn       DSpark's RNN head (arXiv 2607.05147, eq. 6): z = [s; e; h],
            s' = sig(G z) * s + (1 - sig(G z)) * tanh(C z), feature = tanh(O z), s = 0 at slot 0

In ctx and rnn the inputs start balanced (not in the paper): ``e`` is W1[prev] / 0.02, i.e. unit RMS
at initialisation, ``h`` is scaled to unit RMS per slot, and the projections are initialised so that
each input contributes the same variance whatever its width. Otherwise the 2560 entries of ``h``
drown the 64 small ones of W1[prev], the only input that is new to the backbone. ``W2`` starts at
zero, so every head starts as a no-op.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .dspark import MarkovHead

HEADS = ("vanilla", "ctx", "rnn")
W1_STD = 0.02


def unit_rms(h: torch.Tensor) -> torch.Tensor:
    h = h.float()
    return h / h.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()


class SeqHead(nn.Module):
    """``step`` handles one slot; ``forward`` runs it over a block with known previous tokens."""

    def __init__(self, vocab: int, hidden: int, rank: int, kind: str) -> None:
        super().__init__()
        if kind not in HEADS:
            raise ValueError(f"unknown head {kind}")
        self.kind, self.rank = kind, rank
        self.markov = MarkovHead(vocab, rank)
        nn.init.normal_(self.markov.markov_w1.weight, std=W1_STD)
        nn.init.zeros_(self.markov.markov_w2.weight)
        if kind == "ctx":
            self.proj = nn.Linear(hidden, rank, bias=False)
            nn.init.normal_(self.proj.weight, std=hidden ** -0.5)
        elif kind == "rnn":
            self.proj = nn.Linear(2 * rank + hidden, 3 * rank)
            for w in self.proj.weight.detach().split((rank, rank, hidden), 1):
                nn.init.normal_(w, std=(3 * w.shape[1]) ** -0.5)
            nn.init.zeros_(self.proj.bias)

    def feature(self, prev, h, state):
        """prev [B], h [B, H] (unit RMS), state [B, r] -> feature [B, r], next state."""
        e = self.markov.markov_w1(prev)
        if self.kind == "vanilla":
            return e, state
        e = e / W1_STD
        if self.kind == "ctx":
            return F.silu(e + self.proj(h)), state
        g, c, o = self.proj(torch.cat([state, e, h], -1)).chunk(3, -1)
        g = torch.sigmoid(g)
        return torch.tanh(o), g * state + (1 - g) * torch.tanh(c)

    def init_state(self, b: int, device) -> torch.Tensor:
        return torch.zeros(b, self.rank, device=device)

    def forward(self, prev: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Teacher forcing: prev [B, N], h [B, N, H] -> bias [B, N, V]."""
        if self.kind == "vanilla":
            return self.markov(prev)
        h = unit_rms(h)
        if self.kind == "ctx":
            return self.markov.markov_w2(self.feature(prev, h, None)[0])
        state, feats = self.init_state(prev.shape[0], prev.device), []
        for i in range(prev.shape[1]):
            f, state = self.feature(prev[:, i], h[:, i], state)
            feats.append(f)
        return self.markov.markov_w2(torch.stack(feats, 1))

    @torch.no_grad()
    def chain(self, base: torch.Tensor, anchor_tok: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Greedy left-to-right drafting, as at inference -> drafted tokens [B, N]."""
        h, prev, toks = unit_rms(h), anchor_tok, []
        state = self.init_state(prev.shape[0], prev.device)
        for i in range(base.shape[1]):
            f, state = self.feature(prev, h[:, i], state)
            prev = (base[:, i] + self.markov.markov_w2(f).float()).argmax(-1)
            toks.append(prev)
        return torch.stack(toks, 1)
