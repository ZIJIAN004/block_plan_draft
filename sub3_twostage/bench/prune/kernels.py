"""chain.walk on the GPU, inside the draft's CUDA graph: the full head runs once per round, not once per slot.

  light pass  all slots of a block in one kernel: certificate and gate; an open slot is guessed from the top 8
  full head   all open slots of all blocks, packed into one scan of W2
  light pass  again with the true tokens. A slot whose previous token did not change keeps its full-head result, so only
              the slots behind a changed token are computed anew, and a round without such slots costs nothing
The rounds end at the slot-by-slot result. A graph cannot skip a launch, but the kernels of idle rounds return at once.
"""
from __future__ import annotations

import torch

from vllm.triton_utils import tl, triton

BLOCK, SPAN = 128, 4096  # ids per block maximum / per program of _blocks


@triton.jit
def _blocks(X, TOP, LSE, V, SX, NB, WITH_LSE: tl.constexpr, SPAN: tl.constexpr, BLOCK: tl.constexpr):
    row, part = tl.program_id(0).to(tl.int64), tl.program_id(1)
    col = part * SPAN + tl.arange(0, SPAN)
    x = tl.reshape(tl.load(X + row * SX + col, col < V, float("-inf")).to(tl.float32), (SPAN // BLOCK, BLOCK))
    out = row * NB + part * (SPAN // BLOCK) + tl.arange(0, SPAN // BLOCK)
    top = tl.max(x, axis=1)
    tl.store(TOP + out, top)
    if WITH_LSE:
        high = tl.max(top, axis=0)
        total = tl.sum(tl.sum(tl.exp(x - high), axis=1), axis=0)
        tl.store(LSE + row * (NB // (SPAN // BLOCK)) + part, high + tl.log(total))


def top_logits(base, k, with_lse):
    """(values, ids, logsumexp or None) of base.topk(k): the top k ids lie in the k blocks with the highest maxima."""
    rows, vocab = base.shape
    if vocab % BLOCK:
        raise ValueError(f"the vocabulary must be a multiple of {BLOCK}")
    parts = triton.cdiv(vocab, SPAN)
    n = parts * (SPAN // BLOCK)
    top = torch.empty((rows, n), device=base.device)
    lse = torch.empty((rows, parts), device=base.device)
    _blocks[(rows, parts)](base, top, lse, vocab, base.stride(0), n, with_lse, SPAN, BLOCK, num_warps=4)
    ids = (top.topk(k, -1, sorted=False).indices.unsqueeze(-1) * BLOCK
           + torch.arange(BLOCK, device=base.device)).flatten(1)
    z, at = base.gather(1, ids).topk(k, -1)
    return z, ids.gather(1, at), lse.logsumexp(-1) if with_lse else None


@triton.jit
def _light(W1, W2, MUMAX, MEAN, NORM, ANCHOR, Z, IDX, STATS, G, FULLPREV, FULLTOK, COUNT, TOK, KIND, NEED, WANT, KT, THRESHOLD,
           N: tl.constexpr, GATE: tl.constexpr, R: tl.constexpr, F: tl.constexpr, H: tl.constexpr):
    if tl.load(COUNT) > 0:  # zero: the last round found nothing to compute, everything is final
        row = tl.program_id(0)
        prev, surv = tl.load(ANCHOR + row), 1.0
        r, c, i, h = tl.arange(0, R), tl.arange(0, 8), tl.arange(0, F), tl.arange(0, H)
        big = 1 << 62
        for k in range(0, N):
            slot = row * N + k
            z, idx = tl.load(Z + slot * KT + c), tl.load(IDX + slot * KT + c)
            u = tl.load(W1 + prev * R + r).to(tl.float32)
            w = tl.load(W2 + idx[:, None] * R + r[None, :]).to(tl.float32)
            delta = tl.sum(w * u[None, :], axis=1)
            mu, z9 = tl.load(MUMAX + prev), tl.load(Z + slot * KT + 8)
            # the full head's own roundings, see chain._slot
            score = (z.to(tl.float32) + delta.to(z.dtype).to(tl.float32)).to(z.dtype).to(tl.float32)
            best = tl.max(score, axis=0)
            tok = tl.min(tl.where(score == best, idx, big), axis=0)
            certified = best > (z9.to(tl.float32) + mu.to(z.dtype).to(tl.float32)).to(z.dtype).to(tl.float32)
            opens = certified == 0
            if GATE:
                zf, stats = z.to(tl.float32), STATS + slot * 5
                m, m5, p1, h16, lse = (tl.load(stats), tl.load(stats + 1), tl.load(stats + 2), tl.load(stats + 3),
                                       tl.load(stats + 4))
                z1, z2 = tl.sum(tl.where(c == 0, zf, 0.0), axis=0), tl.sum(tl.where(c == 1, zf, 0.0), axis=0)
                d1 = tl.sum(tl.where(c == 0, delta, 0.0), axis=0)
                gap8 = tl.max(tl.where(c == 0, float("-inf"), zf + delta), axis=0) - (z1 + d1)
                p = tl.exp(zf - lse)
                pw = p * tl.exp(tl.minimum(delta - tl.load(MEAN + prev), 60.0))
                rest = tl.maximum(1.0 - tl.sum(p, axis=0), 0.0)
                phat = tl.maximum(p1, tl.max(pw, axis=0) / tl.maximum(rest + tl.sum(pw, axis=0), 1e-12))
                f = tl.where(i == 0, m, 0.0) + tl.where(i == 1, m5, 0.0) + tl.where(i == 2, p1, 0.0)
                f += tl.where(i == 3, h16, 0.0) + tl.where(i == 4, d1, 0.0) + tl.where(i == 5, gap8, 0.0)
                f += tl.where((i == 6) & (gap8 > 0), 1.0, 0.0) + tl.where(i == 7, z9.to(tl.float32) + mu - (z1 + d1), 0.0)
                f += tl.where(i == 8, z2 + mu - (z1 + d1), 0.0) + tl.where(i == 9, tl.load(NORM + prev), 0.0)
                f += tl.where(i == 10, surv, 0.0)
                width = 11 + N
                x = (f - tl.load(G + i)) * tl.load(G + F + i) + tl.where(i == 11 + k, 1.0, 0.0)
                mean = tl.sum(x, axis=0) / width
                x = tl.where(i < width, x - mean, 0.0)
                x = x / tl.sqrt(tl.sum(x * x, axis=0) / width + 1e-5) * tl.load(G + 2 * F + i) + tl.load(G + 3 * F + i)
                y = tl.sum(tl.load(G + 4 * F + h[:, None] * F + i[None, :]) * x[None, :], axis=1)
                y += tl.load(G + 4 * F + H * F + h)
                y = y / (1.0 + tl.exp(-y))
                logit = tl.sum(y * tl.load(G + 4 * F + H * F + H + h), axis=0) + tl.load(G + 4 * F + H * F + 2 * H)
                opens = opens & (logit > THRESHOLD)
                tok = tl.where(certified | opens, tok, tl.min(tl.where(zf == z1, idx, big), axis=0))
                surv = surv * phat
            known = tl.load(FULLPREV + slot) == prev
            tok = tl.where(opens & known, tl.load(FULLTOK + slot), tok)
            tl.store(NEED + slot, (opens & (known == 0)).to(tl.int32))
            tl.store(WANT + slot, prev)
            tl.store(TOK + slot, tok)
            tl.store(KIND + slot, tl.where(certified, 0, tl.where(opens, 2, 1)).to(tl.int64))
            prev = tok


@triton.jit
def _pack(NEED, SLOTS, COUNT, WORK, TOTAL, SIZE: tl.constexpr):
    if tl.load(COUNT) > 0:
        s = tl.arange(0, SIZE)
        need = tl.load(NEED + s, s < TOTAL, 0)
        n = tl.sum(need, axis=0)
        tl.store(SLOTS + tl.cumsum(need, axis=0) - 1, s, need > 0)
        tl.store(COUNT, n)
        tl.store(WORK, tl.load(WORK) + n)
        tl.store(WORK + 1, tl.load(WORK + 1) + (n > 0).to(tl.int64))


@triton.jit
def _scan(W2, W1, X, WANT, SLOTS, COUNT, PV, PI, V, PARTS, R: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr):
    n = tl.load(COUNT)
    if n > 0:
        part = tl.program_id(0)
        col, r, c = part * BLOCK + tl.arange(0, BLOCK), tl.arange(0, R), tl.arange(0, C)
        w = tl.load(W2 + col[:, None] * R + r[None, :])
        for s in range(0, n, C):
            slot = tl.load(SLOTS + s + c, s + c < n, 0).to(tl.int64)
            u = tl.load(W1 + tl.load(WANT + slot)[:, None] * R + r[None, :])
            x = tl.load(X + slot[None, :] * V + col[:, None])
            bias = tl.dot(w, tl.trans(u), out_dtype=tl.float32).to(x.dtype).to(tl.float32)
            y = (x.to(tl.float32) + bias).to(x.dtype).to(tl.float32)
            tl.store(PV + (s + c) * PARTS + part, tl.max(y, axis=0), s + c < n)
            tl.store(PI + (s + c) * PARTS + part, (part * BLOCK + tl.argmax(y, axis=0)).to(tl.int32), s + c < n)


@triton.jit
def _finish(PV, PI, SLOTS, COUNT, WANT, FULLPREV, FULLTOK, PARTS, SIZE: tl.constexpr):
    s = tl.program_id(0)
    if s < tl.load(COUNT):
        p = tl.arange(0, SIZE)
        part = tl.argmax(tl.load(PV + s * PARTS + p, p < PARTS, float("-inf")), axis=0)
        slot = tl.load(SLOTS + s)
        tl.store(FULLTOK + slot, tl.load(PI + s * PARTS + part).to(tl.int64))
        tl.store(FULLPREV + slot, tl.load(WANT + slot))


class Tables:
    """Per previous token: what _decide would otherwise recompute at every slot; and the gate's weights in one buffer."""

    def __init__(self, head):
        w1 = head.w1.float()
        self.mean, self.norm = w1 @ head.w2_mean, w1.norm(dim=-1)
        self.f = self.h = 1
        self.gate = self.mean[:1]
        if head.gate is not None:
            g = head.gate
            hidden, width = g.l1[0].shape
            f, h = self.f, self.h = triton.next_power_of_2(width), triton.next_power_of_2(hidden)

            def pad(x, *shape):
                out = torch.zeros(shape, device=w1.device)
                out[tuple(slice(0, n) for n in x.shape)] = x
                return out.flatten()
            inverse = torch.cat([1 / g.sd, torch.ones(width - len(g.sd), device=w1.device)])
            self.gate = torch.cat([pad(g.mu, f), pad(inverse, f), pad(g.ln[0], f), pad(g.ln[1], f), pad(g.l1[0], h, f),
                                   pad(g.l1[1], h), pad(g.l2[0][0], h), g.l2[1].flatten()])


def walk(head, tables, base, prev, toks, kind, work):
    """Writes chain.walk(head, base, prev) into toks and kind, both int64 [B, N], and (full-head slots computed, rounds)
    into work, int64 [2]."""
    b, n, vocab = base.shape
    gated, device, rank, total = head.gate is not None, base.device, head.w2.shape[1], b * n
    kt = 16 if gated else 9
    base = base.reshape(total, vocab)
    z, idx, lse = top_logits(base, kt, gated)
    stats = z
    if gated:
        zf = z.float()
        q = zf.softmax(-1)
        stats = torch.stack([zf[:, 0] - zf[:, 1], zf[:, 0] - zf[:, 4], (zf[:, 0] - lse).exp(),
                             -(q * q.clamp_min(1e-12).log()).sum(-1), lse], -1)
    anchor = prev.long()
    tok, kinds, want, full_tok = (torch.empty(total, dtype=torch.int64, device=device) for _ in range(4))
    full_prev = torch.full((total,), -1, dtype=torch.int64, device=device)
    need, slots = (torch.empty(total, dtype=torch.int32, device=device) for _ in range(2))
    count = torch.ones(1, dtype=torch.int32, device=device)
    work.zero_()
    parts = vocab // BLOCK
    pv = torch.empty((total, parts), device=device)
    pi = torch.empty((total, parts), dtype=torch.int32, device=device)

    def light():
        _light[(b,)](head.w1, head.w2, head.mumax, tables.mean, tables.norm, anchor, z, idx, stats, tables.gate, full_prev,
                     full_tok, count, tok, kinds, need, want, kt, head.gate.threshold if gated else 0.0, n, gated, rank,
                     tables.f, tables.h, num_warps=4)
    for _ in range(n):  # each round settles at least one more slot of every unfinished block
        light()
        _pack[(1,)](need, slots, count, work, total, triton.next_power_of_2(total), num_warps=4)
        _scan[(parts,)](head.w2, head.w1, base, want, slots, count, pv, pi, vocab, parts, rank, 8 if b <= 2 else 16, BLOCK,
                        num_warps=4, num_stages=1)
        _finish[(total,)](pv, pi, slots, count, want, full_prev, full_tok, parts, triton.next_power_of_2(parts), num_warps=4)
    light()
    toks.copy_(tok.view(b, n))
    kind.copy_(kinds.view(b, n))
