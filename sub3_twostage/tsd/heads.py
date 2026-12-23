"""Sequential heads built on a trained Markov head: bias = W2 @ (W1[prev] + extra).

  vanilla   extra = 0                                   (the Markov head in ``tsd.dspark``)
  ctx       extra = U @ silu(M @ [e; h])                (previous token and backbone hidden state)
  rnn       z = [e; h; s], g, c, o = M @ z, extra = U @ tanh(o),
            s' = sig(g) * s + (1 - sig(g)) * tanh(c), s = 0 at slot 0
            (the gated update of DSpark's RNN head, arXiv 2607.05147 eq. 6)

U starts at zero, so every head starts exactly as the trained Markov head and can only differ from
it through the added inputs. Inside M the inputs are balanced: ``e`` is W1[prev] times a constant
that makes its RMS about 1 (``set_token_scale``), ``h`` is scaled to unit RMS per slot, and M is
initialised so that each input contributes the same variance whatever its width. Without this the
2560 entries of ``h`` drown the 64 small ones of W1[prev], the only input new to the backbone.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .dspark import MarkovHead

HEADS = ("vanilla", "ctx", "rnn")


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
        self.register_buffer("token_scale", torch.ones(()))
        if kind == "vanilla":
            return
        widths = (rank, hidden) if kind == "ctx" else (rank, hidden, rank)      # e, h(, s)
        self.mix = nn.Linear(sum(widths), rank if kind == "ctx" else 3 * rank)
        self.up = nn.Linear(rank, rank, bias=False)
        with torch.no_grad():
            for w in self.mix.weight.split(widths, 1):
                w.normal_(std=(len(widths) * w.shape[1]) ** -0.5)
            self.mix.bias.zero_()
            self.up.weight.zero_()

    def new_params(self) -> list[nn.Parameter]:
        """Everything but the Markov head's W1 and W2."""
        return [p for n, p in self.named_parameters() if not n.startswith("markov.")]

    @torch.no_grad()
    def set_token_scale(self, tokens: torch.Tensor) -> None:
        """Scale so that W1[prev] has unit RMS over ``tokens`` (typical previous tokens)."""
        self.token_scale.fill_(self.markov.markov_w1(tokens).float().pow(2).mean().clamp_min(1e-12).rsqrt())

    def step(self, prev, h, state):
        """prev [B], h [B, H] (unit RMS), state [B, r] -> feature [B, r], next state."""
        e = self.markov.markov_w1(prev)
        if self.kind == "vanilla":
            return e, state
        x = e * self.token_scale
        if self.kind == "ctx":
            return e + self.up(F.silu(self.mix(torch.cat([x, h], -1)))), state
        g, c, o = self.mix(torch.cat([x, h, state], -1)).chunk(3, -1)
        g = torch.sigmoid(g)
        return e + self.up(torch.tanh(o)), g * state + (1 - g) * torch.tanh(c)

    def init_state(self, b: int, device) -> torch.Tensor:
        return torch.zeros(b, self.rank, device=device)

    def forward(self, prev: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Teacher forcing: prev [B, N], h [B, N, H] -> bias [B, N, V]."""
        if self.kind == "vanilla":
            return self.markov(prev)
        h = unit_rms(h)
        if self.kind == "ctx":
            return self.markov.markov_w2(self.step(prev, h, None)[0])
        state, feats = self.init_state(prev.shape[0], prev.device), []
        for i in range(prev.shape[1]):
            f, state = self.step(prev[:, i], h[:, i], state)
            feats.append(f)
        return self.markov.markov_w2(torch.stack(feats, 1))

    @torch.no_grad()
    def chain(self, base: torch.Tensor, anchor_tok: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Greedy left-to-right drafting, as at inference -> drafted tokens [B, N]."""
        h, prev, toks = unit_rms(h), anchor_tok, []
        state = self.init_state(prev.shape[0], prev.device)
        for i in range(base.shape[1]):
            f, state = self.step(prev, h[:, i], state)
            prev = (base[:, i] + self.markov.markov_w2(f).float()).argmax(-1)
            toks.append(prev)
        return torch.stack(toks, 1)
