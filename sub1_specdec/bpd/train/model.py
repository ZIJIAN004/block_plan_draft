"""Self-contained block drafter for Qwen3-4B (pure PyTorch + transformers)."""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class DraftConfig:
    hidden_size: int = 2560
    intermediate_size: int = 9728
    num_hidden_layers: int = 5
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    vocab_size: int = 151936
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    max_position_embeddings: int = 40960
    block_size: int = 16
    target_layer_ids: tuple[int, ...] = (1, 9, 17, 25, 33)
    markov_mode: str = "full"       # "none" | "full" | "sub"
    markov_rank: int = 256
    markov_sub_k: int = 1024        # active vocabulary size when markov_mode == "sub"
    cond_mode: str = "none"         # "none" | "topk" | "oracle"
    cond_topk: int = 32

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["target_layer_ids"] = list(self.target_layer_ids)
        return d

    @classmethod
    def from_target_config(cls, target_cfg, **overrides) -> "DraftConfig":
        n_layers = int(target_cfg.num_hidden_layers)
        # 5 evenly-spaced 1-based layer indices across the target decoder.
        default_layers = tuple(
            max(1, min(n_layers, round(1 + i * (n_layers - 4) / 4))) for i in range(5)
        )
        base = dict(
            hidden_size=int(target_cfg.hidden_size),
            intermediate_size=int(target_cfg.intermediate_size),
            num_attention_heads=int(target_cfg.num_attention_heads),
            num_key_value_heads=int(target_cfg.num_key_value_heads),
            head_dim=int(getattr(target_cfg, "head_dim", target_cfg.hidden_size // target_cfg.num_attention_heads)),
            vocab_size=int(target_cfg.vocab_size),
            rms_norm_eps=float(target_cfg.rms_norm_eps),
            rope_theta=float(getattr(target_cfg, "rope_theta", 1_000_000.0)),
            max_position_embeddings=int(getattr(target_cfg, "max_position_embeddings", 40960)),
            target_layer_ids=default_layers,
        )
        base.update(overrides)
        return cls(**base)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x_f = x.float()
        x_f = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * self.weight.float()).to(dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, theta: float = 1_000_000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        # position_ids: [1, L] -> cos, sin: [1, 1, L, dim]
        freqs = position_ids.float().unsqueeze(-1) * self.inv_freq.view(1, 1, -1)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(dtype).unsqueeze(1), emb.sin().to(dtype).unsqueeze(1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [1, H, L, D]
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rotated = torch.cat((-x2, x1), dim=-1)
    return (x * cos) + (rotated * sin)


class BlockCrossSelfAttention(nn.Module):
    """DFlash-style GQA: block queries attend to [target context, block tokens]."""

    def __init__(self, cfg: DraftConfig) -> None:
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        ctx: torch.Tensor,
        cos_q: torch.Tensor,
        sin_q: torch.Tensor,
        cos_k: torch.Tensor,
        sin_k: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        # x: [1, Lq, D], ctx: [1, T, D]
        lq = x.shape[1]
        kv_in = torch.cat([ctx, x], dim=1)
        lk = kv_in.shape[1]

        q = self.q_proj(x).view(1, lq, self.num_heads, self.head_dim)
        k = self.k_proj(kv_in).view(1, lk, self.num_kv_heads, self.head_dim)
        v = self.v_proj(kv_in).view(1, lk, self.num_kv_heads, self.head_dim)

        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        q = apply_rope(q, cos_q, sin_q)
        k = apply_rope(k, cos_k, sin_k)

        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, enable_gqa=(self.num_heads != self.num_kv_heads)
        )
        out = out.transpose(1, 2).contiguous().view(1, lq, self.num_heads * self.head_dim)
        return self.o_proj(out)


class SwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DraftDecoderLayer(nn.Module):
    def __init__(self, cfg: DraftConfig) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = BlockCrossSelfAttention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = SwiGLUMLP(cfg.hidden_size, cfg.intermediate_size)

    def forward(self, x, ctx, cos_q, sin_q, cos_k, sin_k, attn_mask) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), ctx, cos_q, sin_q, cos_k, sin_k, attn_mask)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class LowRankMarkovHead(nn.Module):
    """Low-rank first-order conditional bigram bias over full or sub-vocabulary."""

    def __init__(self, vocab_size: int, hidden_size: int, rank: int) -> None:
        super().__init__()
        self.w1 = nn.Embedding(vocab_size, rank)
        self.h_proj = nn.Linear(hidden_size, rank, bias=False)
        self.w2 = nn.Linear(rank, vocab_size, bias=False)
        nn.init.normal_(self.w1.weight, std=0.02)
        nn.init.normal_(self.h_proj.weight, std=0.02)
        nn.init.zeros_(self.w2.weight)  # starts as identity perturbation

    def feature(self, prev_token_ids: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        # prev_token_ids: [B, S], hidden_states: [B, S, D] -> [B, S, R]
        return F.silu(self.w1(prev_token_ids) + self.h_proj(hidden_states))

    def full_bias(self, prev_token_ids: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.w2(self.feature(prev_token_ids, hidden_states))

    def sub_bias(
        self,
        prev_token_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        cand_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Compute bias only on ``cand_ids`` [B, M] -> returns [B, S, M]."""
        feat = self.feature(prev_token_ids, hidden_states)  # [B, S, R]
        # Gather W2 rows for each block's candidate tokens: [B, M, R]
        w_sub = F.embedding(cand_ids, self.w2.weight)
        return torch.einsum("bsr,bmr->bsm", feat, w_sub)


def build_block_attn_mask(anchor_positions: torch.Tensor, seq_len: int, block_size: int) -> torch.Tensor:
    """Boolean SDPA mask [1, 1, B*S, T + B*S]:
    query in block b attends to target context j <= anchor_positions[b] and all S tokens in block b.
    """
    device = anchor_positions.device
    num_blocks = anchor_positions.shape[0]
    lq = num_blocks * block_size

    # Context part: [B, T] -> repeat each block S times -> [B*S, T]
    ctx_pos = torch.arange(seq_len, device=device).unsqueeze(0)          # [1, T]
    ctx_ok = ctx_pos <= anchor_positions.unsqueeze(1)                    # [B, T]
    ctx_ok = ctx_ok.unsqueeze(1).expand(num_blocks, block_size, seq_len).reshape(lq, seq_len)

    # Block-diagonal self-attention part: [B*S, B*S]
    block_ids = torch.arange(num_blocks, device=device).repeat_interleave(block_size)
    blk_ok = block_ids.unsqueeze(1) == block_ids.unsqueeze(0)

    mask = torch.cat([ctx_ok, blk_ok], dim=1)
    return mask.unsqueeze(0).unsqueeze(0)


class BlockDrafter(nn.Module):
    """5-layer block drafter with optional conditioning and optional Markov head."""

    def __init__(self, cfg: DraftConfig, allocate_verifier_tensors: bool = True) -> None:
        super().__init__()
        self.cfg = cfg
        self.block_size = cfg.block_size
        self.vocab_size = cfg.vocab_size

        # Frozen verifier-owned tensors (shared from target model when attach_target is called)
        if allocate_verifier_tensors:
            self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
            self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
            self.verifier_norm: nn.Module = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        else:
            self.embed_tokens = nn.Embedding(1, 1)
            self.lm_head = nn.Linear(1, 1, bias=False)
            self.verifier_norm = nn.Identity()

        # Trainable drafter components
        self.fc = nn.Linear(len(cfg.target_layer_ids) * cfg.hidden_size, cfg.hidden_size, bias=False)
        self.hidden_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mask_embedding = nn.Parameter(torch.randn(cfg.hidden_size) * 0.02)
        self.rotary_emb = RotaryEmbedding(cfg.head_dim, cfg.rope_theta)
        self.layers = nn.ModuleList([DraftDecoderLayer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

        self.cond_proj: nn.Linear | None = None
        if cfg.cond_mode in ("topk", "oracle"):
            self.cond_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=True)
            nn.init.zeros_(self.cond_proj.weight)
            nn.init.zeros_(self.cond_proj.bias)

        self.markov_head: LowRankMarkovHead | None = None
        if cfg.markov_mode in ("full", "sub"):
            self.markov_head = LowRankMarkovHead(cfg.vocab_size, cfg.hidden_size, cfg.markov_rank)

        self._freeze_verifier_tensors()

    def _freeze_verifier_tensors(self) -> None:
        self.embed_tokens.weight.requires_grad_(False)
        self.lm_head.weight.requires_grad_(False)
        for p in self.verifier_norm.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def attach_target(self, target: nn.Module) -> None:
        embed = target.get_input_embeddings().weight
        head = target.get_output_embeddings().weight
        if embed.shape != (self.vocab_size, self.cfg.hidden_size):
            raise ValueError(f"embed shape mismatch: {embed.shape} vs {(self.vocab_size, self.cfg.hidden_size)}")
        if head.shape != (self.vocab_size, self.cfg.hidden_size):
            raise ValueError(f"lm_head shape mismatch: {head.shape} vs {(self.vocab_size, self.cfg.hidden_size)}")
        # Share frozen verifier tensors directly to avoid duplicating ~1.5 GB of embeddings/head.
        self.embed_tokens.weight = embed
        self.embed_tokens.num_embeddings, self.embed_tokens.embedding_dim = embed.shape
        self.lm_head.weight = head
        self.lm_head.out_features, self.lm_head.in_features = head.shape
        self.verifier_norm = target.model.norm
        self._freeze_verifier_tensors()

    def _select_anchors(self, loss_mask: torch.Tensor, max_anchors: int) -> torch.Tensor:
        # loss_mask: [1, T] bool; valid anchor p has loss_mask[0, p] == True and p + block_size <= T
        seq_len = loss_mask.shape[1]
        limit = seq_len - self.block_size
        if limit <= 0:
            return torch.zeros(0, dtype=torch.long, device=loss_mask.device)
        valid = torch.nonzero(loss_mask[0, :limit], as_tuple=False).squeeze(-1)
        if valid.numel() <= max_anchors:
            return valid
        perm = torch.randperm(valid.numel(), device=loss_mask.device)[:max_anchors]
        return valid[perm].sort().values

    def _build_condition(
        self,
        anchor_pos: torch.Tensor,
        input_ids: torch.Tensor,
        verifier_last_hidden: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Compute conditioning vector [B, D] and (when needed) anchor logits [B, V]."""
        need_anchor_logits = self.cfg.cond_mode == "topk" or self.cfg.markov_mode == "sub"
        anchor_logits = None
        if need_anchor_logits:
            with torch.no_grad():
                h_anchor = self.verifier_norm(verifier_last_hidden[0, anchor_pos])
                anchor_logits = self.lm_head(h_anchor)  # [B, V]

        if self.cfg.cond_mode == "none":
            return None, anchor_logits

        if self.cfg.cond_mode == "topk":
            with torch.no_grad():
                vals, ids = torch.topk(anchor_logits.float(), k=self.cfg.cond_topk, dim=-1)
                probs = F.softmax(vals, dim=-1).to(self.embed_tokens.weight.dtype)  # [B, K]
                embs = self.embed_tokens(ids)                                       # [B, K, D]
                pooled = torch.einsum("bk,bkd->bd", probs, embs)
        elif self.cfg.cond_mode == "oracle":
            with torch.no_grad():
                # Future 15 tokens: input_ids[p+1 .. p+block_size-1]
                offsets = torch.arange(1, self.block_size, device=anchor_pos.device)
                future_idx = anchor_pos.unsqueeze(1) + offsets.unsqueeze(0)         # [B, S-1]
                future_ids = input_ids[0, future_idx]                               # [B, S-1]
                pooled = self.embed_tokens(future_ids).mean(dim=1)                  # [B, D]
        else:
            raise ValueError(f"unknown cond_mode: {self.cfg.cond_mode}")

        assert self.cond_proj is not None
        return self.cond_proj(pooled.to(self.cond_proj.weight.dtype)), anchor_logits

    def forward_blocks(
        self,
        aux_hidden: torch.Tensor,
        input_ids: torch.Tensor,
        loss_mask: torch.Tensor,
        verifier_last_hidden: torch.Tensor,
        max_anchors: int = 64,
    ) -> dict[str, torch.Tensor] | None:
        """Run the drafter on sampled anchor blocks and return hidden states + metadata."""
        anchor_pos = self._select_anchors(loss_mask, max_anchors)
        if anchor_pos.numel() == 0:
            return None

        device = input_ids.device
        seq_len = input_ids.shape[1]
        num_blocks = anchor_pos.shape[0]
        bs = self.block_size

        # Project target aux hidden states -> [1, T, D]
        ctx = self.hidden_norm(self.fc(aux_hidden))

        # Build block inputs [B, S, D]: slot 0 = anchor token embedding, slots 1..S-1 = mask (+ optional cond)
        anchor_tokens = input_ids[0, anchor_pos]
        x = self.mask_embedding.to(ctx.dtype).view(1, 1, -1).expand(num_blocks, bs, -1).clone()
        x[:, 0, :] = self.embed_tokens(anchor_tokens).to(ctx.dtype)

        cond_vec, anchor_logits = self._build_condition(anchor_pos, input_ids, verifier_last_hidden)
        if cond_vec is not None:
            x[:, 1:, :] = x[:, 1:, :] + cond_vec.to(ctx.dtype).unsqueeze(1)

        # Flatten blocks -> [1, B*S, D]
        x = x.reshape(1, num_blocks * bs, -1)

        # Position IDs for RoPE
        ctx_pos_ids = torch.arange(seq_len, device=device).unsqueeze(0)
        offsets = torch.arange(bs, device=device).unsqueeze(0)
        block_indices = (anchor_pos.unsqueeze(1) + offsets).reshape(-1)  # [B*S]
        q_pos_ids = block_indices.unsqueeze(0)
        k_pos_ids = torch.cat([ctx_pos_ids, q_pos_ids], dim=1)

        cos_q, sin_q = self.rotary_emb(q_pos_ids, ctx.dtype)
        cos_k, sin_k = self.rotary_emb(k_pos_ids, ctx.dtype)
        attn_mask = build_block_attn_mask(anchor_pos, seq_len, bs)

        for layer in self.layers:
            x = layer(x, ctx, cos_q, sin_q, cos_k, sin_k, attn_mask)
        hidden = self.norm(x).view(num_blocks, bs, -1)

        # Sub-vocabulary candidate IDs per block when markov_mode == "sub"
        sub_cand_ids = None
        if self.cfg.markov_mode == "sub":
            assert anchor_logits is not None
            with torch.no_grad():
                k_sub = min(self.cfg.markov_sub_k, self.vocab_size)
                sub_cand_ids = torch.topk(anchor_logits.float(), k=k_sub, dim=-1).indices  # [B, M]

        block_tokens = input_ids[0, block_indices].view(num_blocks, bs)
        block_valid = loss_mask[0, block_indices].view(num_blocks, bs)
        verifier_blocks = verifier_last_hidden[0, block_indices].view(num_blocks, bs, -1)

        return {
            "hidden": hidden,                       # [B, S, D]
            "block_tokens": block_tokens,           # [B, S]
            "block_valid": block_valid,             # [B, S] bool
            "verifier_blocks": verifier_blocks,     # [B, S, D] (pre-norm)
            "sub_cand_ids": sub_cand_ids,           # [B, M] or None
            "num_anchors": num_blocks,
        }

    def _chunk_draft_logits(
        self,
        h_c: torch.Tensor,
        tok_c: torch.Tensor,
        sub_c: torch.Tensor | None,
    ) -> torch.Tensor:
        d_logits = self.lm_head(h_c.to(self.lm_head.weight.dtype))
        if self.markov_head is not None:
            if self.cfg.markov_mode == "full":
                d_logits = d_logits + self.markov_head.full_bias(tok_c, h_c).to(d_logits.dtype)
            elif self.cfg.markov_mode == "sub":
                assert sub_c is not None
                sub_b = self.markov_head.sub_bias(tok_c, h_c, sub_c)
                idx = sub_c.unsqueeze(1).expand(-1, h_c.shape[1], -1)
                d_logits = d_logits.scatter_add(-1, idx, sub_b.to(d_logits.dtype))
        return d_logits

    def _chunk_loss_value(
        self,
        h_c: torch.Tensor,
        ver_c: torch.Tensor,
        tok_c: torch.Tensor,
        slot_w: torch.Tensor,
        total_weight: torch.Tensor,
        ce_weight: float,
        tv_weight: float,
        sub_c: torch.Tensor | None,
    ) -> torch.Tensor:
        with torch.no_grad():
            t_logits = self.lm_head(self.verifier_norm(ver_c)).float()
            t_probs = F.softmax(t_logits, dim=-1)
        d_logits_f = self._chunk_draft_logits(h_c, tok_c, sub_c).float()
        d_log_probs = F.log_softmax(d_logits_f, dim=-1)
        d_probs = d_log_probs.exp()
        ce_tok = -(t_probs * d_log_probs).sum(dim=-1)
        tv_tok = 0.5 * (t_probs - d_probs).abs().sum(dim=-1)
        return ((ce_weight * ce_tok + tv_weight * tv_tok) * slot_w).sum() / total_weight

    def compute_loss_and_metrics(
        self,
        out: dict[str, torch.Tensor],
        ce_weight: float = 0.1,
        tv_weight: float = 0.9,
        gamma: float = 4.0,
        loss_chunk_blocks: int = 16,
        eval_greedy_rollout: bool = False,
        checkpoint_chunks: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Chunked CE + TV loss over blocks (checkpointed when training to cap logit VRAM) + metrics."""
        from torch.utils.checkpoint import checkpoint as grad_checkpoint

        hidden = out["hidden"]                      # [B, S, D]
        block_tokens = out["block_tokens"]          # [B, S]
        block_valid = out["block_valid"]            # [B, S]
        verifier_blocks = out["verifier_blocks"]    # [B, S, D]
        sub_cand_ids = out["sub_cand_ids"]

        num_blocks, bs, _ = hidden.shape
        device = hidden.device
        pos_w = torch.exp(-torch.arange(bs, device=device, dtype=torch.float32) / gamma)  # [S]

        total_weight = (block_valid.float() * pos_w.unsqueeze(0)).sum().clamp_min(1.0)
        total_loss = torch.zeros((), device=device, dtype=torch.float32)

        ce_sum = 0.0
        tv_sum = 0.0
        w_sum = 0.0
        eal_sum = 0.0
        accept_len_sum = 0.0
        n_valid_blocks = 0.0
        pos_correct = torch.zeros(bs, device=device, dtype=torch.float32)
        pos_total = torch.zeros(bs, device=device, dtype=torch.float32)

        for start in range(0, num_blocks, loss_chunk_blocks):
            end = min(start + loss_chunk_blocks, num_blocks)
            h_c = hidden[start:end]                          # [b, S, D]
            tok_c = block_tokens[start:end]                  # [b, S]
            val_c = block_valid[start:end]                   # [b, S]
            ver_c = verifier_blocks[start:end]               # [b, S, D]
            sub_c = None if sub_cand_ids is None else sub_cand_ids[start:end]
            slot_w = val_c.float() * pos_w.unsqueeze(0)      # [b, S]

            if checkpoint_chunks and torch.is_grad_enabled() and h_c.requires_grad:
                chunk_loss = grad_checkpoint(
                    self._chunk_loss_value,
                    h_c,
                    ver_c,
                    tok_c,
                    slot_w,
                    total_weight,
                    ce_weight,
                    tv_weight,
                    sub_c,
                    use_reentrant=False,
                )
            else:
                chunk_loss = self._chunk_loss_value(
                    h_c, ver_c, tok_c, slot_w, total_weight, ce_weight, tv_weight, sub_c
                )
            total_loss = total_loss + chunk_loss

            with torch.no_grad():
                t_logits = self.lm_head(self.verifier_norm(ver_c)).float()
                t_probs = F.softmax(t_logits, dim=-1)
                t_argmax = t_logits.argmax(dim=-1)
                d_logits_f = self._chunk_draft_logits(h_c.detach(), tok_c, sub_c).float()
                d_log_probs = F.log_softmax(d_logits_f, dim=-1)
                d_probs = d_log_probs.exp()
                ce_tok = -(t_probs * d_log_probs).sum(dim=-1)
                tv_tok = 0.5 * (t_probs - d_probs).abs().sum(dim=-1)

                ce_sum += float((ce_tok * slot_w).sum().item())
                tv_sum += float((tv_tok * slot_w).sum().item())
                w_sum += float(slot_w.sum().item())

                # Greedy prediction (serial rollout during eval when Markov head is active)
                if eval_greedy_rollout and self.markov_head is not None:
                    base_logits = self.lm_head(h_c.detach().to(self.lm_head.weight.dtype))  # [b, S, V]
                    pred_ids = torch.empty_like(t_argmax)
                    prev_tok = tok_c[:, 0]  # known anchor token for slot 0
                    for s in range(bs):
                        h_s = h_c.detach()[:, s : s + 1, :]
                        p_s = prev_tok.unsqueeze(1)
                        lg_s = base_logits[:, s : s + 1, :]
                        if self.cfg.markov_mode == "full":
                            lg_s = lg_s + self.markov_head.full_bias(p_s, h_s).to(lg_s.dtype)
                        else:
                            assert sub_c is not None
                            sb = self.markov_head.sub_bias(p_s, h_s, sub_c)
                            lg_s = lg_s.scatter_add(-1, sub_c.unsqueeze(1), sb.to(lg_s.dtype))
                        nxt = lg_s[:, 0, :].argmax(dim=-1)
                        pred_ids[:, s] = nxt
                        prev_tok = nxt
                else:
                    pred_ids = d_logits_f.argmax(dim=-1)

                match = (pred_ids == t_argmax) & val_c                       # [b, S]
                pos_correct += match.float().sum(dim=0)
                pos_total += val_c.float().sum(dim=0)

                # Consecutive prefix matches per block (greedy EAL)
                prefix_ok = torch.cumprod(match.long(), dim=1).float()       # [b, S]
                blk_ok = val_c[:, 0].float()
                eal_sum += float((prefix_ok.sum(dim=1) * blk_ok).sum().item())
                n_valid_blocks += float(blk_ok.sum().item())

                # Rejection-sampling expected acceptance length: sum_k prod_{j<=k} (1 - TV_j)
                acc_prob = (1.0 - tv_tok).clamp(0.0, 1.0) * val_c.float()
                cum_acc = torch.cumprod(acc_prob, dim=1)
                accept_len_sum += float((cum_acc.sum(dim=1) * blk_ok).sum().item())

        metrics: dict[str, float] = {
            "loss_sum": float(total_loss.detach().item()) * max(w_sum, 1.0),
            "loss_total": max(w_sum, 1.0),
            "ce_sum": ce_sum,
            "ce_total": max(w_sum, 1.0),
            "tv_sum": tv_sum,
            "tv_total": max(w_sum, 1.0),
            "eal_sum": eal_sum,
            "eal_total": max(n_valid_blocks, 1.0),
            "accept_len_sum": accept_len_sum,
            "accept_len_total": max(n_valid_blocks, 1.0),
        }
        for s in range(bs):
            metrics[f"pos_{s}_acc_sum"] = float(pos_correct[s].item())
            metrics[f"pos_{s}_acc_total"] = float(pos_total[s].item())
        return total_loss, metrics


class TargetFeatureExtractor:
    """Hooks Qwen3-4B's base model to capture aux layer outputs and pre-norm final hidden states."""

    def __init__(self, target: nn.Module, layer_ids: tuple[int, ...] | list[int]) -> None:
        self.base = target.model
        self.layer_ids = list(layer_ids)
        self._captured: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def __call__(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self._captured = {}
        handles = []

        def make_hook(k: int):
            def hook(_mod, _args, output):
                h = output[0] if isinstance(output, (tuple, list)) else output
                self._captured[f"aux{k}"] = h
            return hook

        for k in self.layer_ids:
            handles.append(self.base.layers[k - 1].register_forward_hook(make_hook(k)))

        def norm_pre_hook(_mod, args):
            self._captured["last"] = args[0]

        handles.append(self.base.norm.register_forward_pre_hook(norm_pre_hook))
        try:
            self.base(input_ids=input_ids, use_cache=False, return_dict=True)
        finally:
            for h in handles:
                h.remove()

        aux = torch.cat([self._captured[f"aux{k}"] for k in self.layer_ids], dim=-1)
        last = self._captured["last"]
        self._captured = {}
        return aux, last
