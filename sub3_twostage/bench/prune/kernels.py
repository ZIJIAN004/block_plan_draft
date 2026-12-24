"""chain.walk on the GPU, inside the draft's CUDA graph: the full head runs once per round, not once per slot.

  light pass  all slots of a block in one kernel: certificate and gate; an open slot is guessed from the top 8
  full head   all open slots of all blocks in one kernel over W2. It reads only the ids that can still win: a block of
              ids is skipped when its best backbone score + the largest bias there is below the slot's best top-8 score
  light pass  again with the true tokens. A slot whose previous token did not change keeps its full-head result, so only
              the slots behind a changed token are computed anew, and a round without such slots costs nothing
The rounds end at the slot-by-slot result. A graph cannot skip a launch, but the kernels of idle rounds return at once.
"""
from __future__ import annotations

import torch

from vllm.triton_utils import tl, triton

from . import chain

BLOCK, SPAN, GROUP = 128, 4096, 1024  # ids per block maximum / per program of _blocks / per entry of Tables.bound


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


@triton.jit
def _top(X, TOP, Z, IDX, SX, NB, K: tl.constexpr, SIZE: tl.constexpr, BLOCK: tl.constexpr):
    """The K largest of a row, best first, the lowest id first among equals. Only the blocks holding them are read."""
    row = tl.program_id(0).to(tl.int64)
    p, c = tl.arange(0, SIZE), tl.arange(0, BLOCK)
    top = tl.load(TOP + row * NB + p, p < NB, float("-inf"))  # the best score of each block that is not taken yet
    last, last_id = float("inf"), -1
    for k in range(0, K):
        v = tl.max(top, axis=0)
        b = tl.min(tl.where(top == v, p, SIZE), axis=0)
        x = tl.load(X + row * SX + b * BLOCK + c).to(tl.float32)
        free = (x < v) | ((x == v) & ((v < last) | (b * BLOCK + c > last_id)))
        at = tl.min(tl.where(free & (x == v), c, BLOCK), axis=0)
        top = tl.where(p == b, tl.max(tl.where(free & (c != at), x, float("-inf")), axis=0), top)
        last, last_id = v, b * BLOCK + at
        tl.store(Z + row * K + k, v)
        tl.store(IDX + row * K + k, last_id)


def top_logits(base, k, with_lse):
    """(values, ids, logsumexp or None, block maxima) of base.topk(k)."""
    rows, vocab = base.shape
    if vocab % BLOCK:
        raise ValueError(f"the vocabulary must be a multiple of {BLOCK}")
    parts = triton.cdiv(vocab, SPAN)
    n = parts * (SPAN // BLOCK)
    top = torch.empty((rows, n), device=base.device)
    lse = torch.empty((rows, parts), device=base.device)
    _blocks[(rows, parts)](base, top, lse, vocab, base.stride(0), n, with_lse, SPAN, BLOCK, num_warps=4)
    z = torch.empty((rows, k), dtype=base.dtype, device=base.device)
    ids = torch.empty((rows, k), dtype=torch.int64, device=base.device)
    _top[(rows,)](base, top, z, ids, base.stride(0), n, k, triton.next_power_of_2(n), BLOCK, num_warps=4)
    return z, ids, lse.logsumexp(-1) if with_lse else None, top


@triton.jit
def _light(W1, W2, MUMAX, SLACK, MEAN, NORM, ANCHOR, Z, IDX, STATS, G, PREV, BEST, KEY, SLOTS, COUNTS, WORK, TOK, KIND, V,
           KT, THRESHOLD, ROUND, N: tl.constexpr, GATE: tl.constexpr, R: tl.constexpr, F: tl.constexpr, H: tl.constexpr):
    # COUNTS[r + 1]: slots that round r sends to the full head. Zero: everything is final, the later rounds do nothing.
    if tl.load(COUNTS + ROUND) > 0:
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
            known = tl.load(PREV + slot) == prev
            tok = tl.where(opens & known, V - 1 - (tl.load(KEY + slot) & 0xFFFFFFFF), tok)
            if opens & (known == 0):
                tl.store(PREV + slot, prev)
                # what _scan's own dot product gives at least: it may round differently
                low = (delta - tl.load(SLACK + prev)).to(z.dtype).to(tl.float32)
                tl.store(BEST + slot, tl.max((z.to(tl.float32) + low).to(z.dtype).to(tl.float32), axis=0))
                tl.store(KEY + slot, -(1 << 63))
                at = tl.atomic_add(COUNTS + ROUND + 1, 1)
                tl.store(SLOTS + at, slot)
                tl.atomic_add(WORK, 1)
                if at == 0:
                    tl.atomic_add(WORK + 1, 1)
            tl.store(TOK + slot, tok)
            tl.store(KIND + slot, tl.where(certified, 0, tl.where(opens, 2, 1)).to(tl.int64))
            prev = tok


@triton.jit
def _scan(W2, W1, BOUND, X, TOP, PREV, BEST, KEY, SLOTS, COUNTS, LIST, V, NB, GROUPS, ROUND, TOTAL, SIZE: tl.constexpr,
          R: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr, PER: tl.constexpr):
    n = tl.load(COUNTS + ROUND + 1)
    if n > 0:
        part, q = tl.program_id(0), tl.arange(0, SIZE)
        slots = tl.load(SLOTS + q, q < n, 0).to(tl.int64)
        # Rounded as the scores are, so the bound holds for the rounded scores. Equal to the best: a lower id could win.
        mu = tl.load(BOUND + tl.load(PREV + slots, q < n, 0) * GROUPS + part // PER, q < n, 0.0)
        high = (tl.load(TOP + slots * NB + part, q < n, 0.0) + mu.to(tl.float32)).to(mu.dtype).to(tl.float32)
        keep = ((q < n) & (high >= tl.load(BEST + slots, q < n, 0.0))).to(tl.int32)
        m = tl.sum(keep, axis=0)
        if m > 0:
            tl.store(LIST + part * TOTAL + tl.cumsum(keep, axis=0) - 1, slots, keep > 0)
            tl.debug_barrier()
            col, r, c = part * BLOCK + tl.arange(0, BLOCK), tl.arange(0, R), tl.arange(0, C)
            w = tl.load(W2 + col[:, None] * R + r[None, :])
            for s in range(0, m, C):
                mine = s + c < m
                slot = tl.load(LIST + part * TOTAL + s + c, mine, 0)
                u = tl.load(W1 + tl.load(PREV + slot, mine, 0)[:, None] * R + r[None, :])
                x = tl.load(X + slot[None, :] * V + col[:, None])
                bias = tl.dot(w, tl.trans(u), out_dtype=tl.float32).to(x.dtype).to(tl.float32)
                y = (x.to(tl.float32) + bias).to(x.dtype).to(tl.float32)
                # score and id in one integer: a higher score wins, then the lower id
                best = tl.max(y, axis=0)
                bits = tl.where(best == 0, 0.0, best).to(tl.int32, bitcast=True)
                order = (bits ^ ((bits >> 31) & 0x7FFFFFFF)).to(tl.int64)
                key = (order << 32) | (V - 1 - (part * BLOCK + tl.argmax(y, axis=0))).to(tl.int64)
                tl.atomic_max(KEY + slot, tl.where(mine, key, -(1 << 63)))


class Tables:
    """Per previous token: what _light would otherwise recompute at every slot, and the largest bias in every GROUP of ids
    (45 MB for Qwen3); and the gate's weights in one buffer."""

    def __init__(self, head):
        w1, w2 = head.w1.float(), head.w2.float()
        groups = w2.split(GROUP)
        self.bound = torch.empty((len(w1), len(groups)), dtype=head.w2.dtype, device=w1.device)
        with chain.exact_float32():
            for g, ids in enumerate(groups):
                self.bound[:, g] = ((w1 @ ids.T).amax(-1) + head.slack).to(head.w2.dtype)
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
    z, idx, lse, top = top_logits(base, kt, gated)
    stats = z
    if gated:
        zf = z.float()
        q = zf.softmax(-1)
        stats = torch.stack([zf[:, 0] - zf[:, 1], zf[:, 0] - zf[:, 4], (zf[:, 0] - lse).exp(),
                             -(q * q.clamp_min(1e-12).log()).sum(-1), lse], -1)
    anchor = prev.long()
    tok, kinds, key, slots = (torch.empty(total, dtype=torch.int64, device=device) for _ in range(4))
    want = torch.full((total,), -1, dtype=torch.int64, device=device)  # the previous token of each full-head result
    best = torch.empty(total, device=device)
    counts = torch.zeros(n + 2, dtype=torch.int32, device=device)
    counts[:1].fill_(1)
    work.zero_()
    parts = vocab // BLOCK
    kept = torch.empty((parts, total), dtype=torch.int64, device=device)

    def light(i):
        _light[(b,)](head.w1, head.w2, head.mumax, head.slack, tables.mean, tables.norm, anchor, z, idx, stats, tables.gate,
                     want, best, key, slots, counts, work, tok, kinds, vocab, kt, head.gate.threshold if gated else 0.0, i, n, gated,
                     rank, tables.f, tables.h, num_warps=4)
    for i in range(n):  # each round settles at least one more slot of every unfinished block
        light(i)
        _scan[(parts,)](head.w2, head.w1, tables.bound, base, top, want, best, key, slots, counts, kept, vocab, top.shape[1],
                        tables.bound.shape[1], i, total, triton.next_power_of_2(total), rank, 8 if b <= 2 else 16, BLOCK,
                        GROUP // BLOCK, num_warps=4, num_stages=1)
    light(n)
    toks.copy_(tok.view(b, n))
    kind.copy_(kinds.view(b, n))
