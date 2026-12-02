"""Released DSpark drafts (``Qwen3DSparkModel`` checkpoints) in plain PyTorch, for offline analysis.

Follows vLLM's implementation (model_executor/models/qwen3_dspark.py, qwen3_dflash.py and
v1/worker/gpu/spec_decode/dspark/speculator.py, sample_from_anchor path):

* context: ``hidden_norm(fc(concat of target aux hidden states))`` at positions 0 .. p-1
* block: N query slots at positions p .. p+N-1; slot 0 embeds the anchor token x_p, the others
  embed ``mask_token_id``; non-causal inside the block; slot i predicts x_{p+i+1}
* base logits: ``lm_head(norm(h))``; Markov head: ``logits_i = base_i + W2 @ W1[x_{i}]`` where
  x_0 is the anchor and x_i the token drafted at slot i-1, decoded left to right
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from ..train.model import DraftConfig, DraftDecoderLayer, RMSNorm, RotaryEmbedding


def block_mask(anchors: torch.Tensor, n_ctx: int, n: int) -> torch.Tensor:
    """[1, 1, B*N, n_ctx + B*N] bool: block b sees context j < anchors[b] and all of its own block."""
    b = anchors.numel()
    ctx_ok = torch.arange(n_ctx, device=anchors.device)[None] < anchors[:, None]       # [B, n_ctx]
    ctx_ok = ctx_ok.repeat_interleave(n, dim=0)                                         # [B*N, n_ctx]
    blk = torch.arange(b, device=anchors.device).repeat_interleave(n)
    return torch.cat([ctx_ok, blk[:, None] == blk[None]], dim=1)[None, None]


class MarkovHead(nn.Module):
    def __init__(self, vocab: int, rank: int) -> None:
        super().__init__()
        self.markov_w1 = nn.Embedding(vocab, rank)
        self.markov_w2 = nn.Linear(rank, vocab, bias=False)

    def forward(self, prev: torch.Tensor) -> torch.Tensor:
        return self.markov_w2(self.markov_w1(prev))


class DSparkDraft(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        self.cfg = cfg
        self.block = cfg["block_size"]
        self.mask_id = cfg["mask_token_id"]
        self.layer_ids = tuple(cfg["target_layer_ids"])
        h, v = cfg["hidden_size"], cfg["vocab_size"]
        dc = DraftConfig(hidden_size=h, intermediate_size=cfg["intermediate_size"],
                         num_hidden_layers=cfg["num_hidden_layers"], num_attention_heads=cfg["num_attention_heads"],
                         num_key_value_heads=cfg["num_key_value_heads"], head_dim=cfg["head_dim"], vocab_size=v,
                         rms_norm_eps=cfg["rms_norm_eps"], rope_theta=cfg["rope_parameters"]["rope_theta"])
        self.embed_tokens = nn.Embedding(v, h)
        self.fc = nn.Linear(len(self.layer_ids) * h, h, bias=False)
        self.hidden_norm = RMSNorm(h, dc.rms_norm_eps)
        self.layers = nn.ModuleList([DraftDecoderLayer(dc) for _ in range(dc.num_hidden_layers)])
        self.norm = RMSNorm(h, dc.rms_norm_eps)
        self.lm_head = nn.Linear(h, v, bias=False)
        self.markov_head = MarkovHead(v, cfg["markov_rank"])
        self.rope = RotaryEmbedding(dc.head_dim, dc.rope_theta)

    @classmethod
    def load(cls, path: str | Path, device, dtype=torch.bfloat16) -> "DSparkDraft":
        from safetensors.torch import load_file
        path = Path(path)
        model = cls(json.loads((path / "config.json").read_text()))
        state = load_file(str(path / "model.safetensors"))
        missing, unexpected = model.load_state_dict(state, strict=False)
        unexpected = [k for k in unexpected if not k.startswith("confidence_head.")]
        if missing or unexpected:
            raise ValueError(f"checkpoint mismatch: missing={missing} unexpected={unexpected}")
        return model.to(device=device, dtype=dtype).eval()

    def save(self, path: str | Path, dtype=torch.bfloat16) -> None:
        """Write ``config.json`` + ``model.safetensors`` in the layout ``load`` (and vLLM) reads."""
        from safetensors.torch import save_file
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        state = {k: v.detach().to("cpu", dtype).contiguous() for k, v in self.state_dict().items()}
        save_file(state, str(path / "model.safetensors"))
        (path / "config.json").write_text(json.dumps(self.cfg, indent=2, default=str) + "\n")

    @torch.no_grad()
    def base_logits(self, aux: torch.Tensor, ids: torch.Tensor, anchors: torch.Tensor) -> torch.Tensor:
        """aux [T, L*H] target features, ids [T], anchors [B] -> base logits [B, N, V] (float32)."""
        return self.lm_head(self.hidden(aux, ids, anchors)).float()

    def hidden(self, aux: torch.Tensor, ids: torch.Tensor, anchors: torch.Tensor) -> torch.Tensor:
        """Final-norm block hidden states [B, N, H] (differentiable)."""
        n, b = self.block, anchors.numel()
        n_ctx = int(anchors.max())
        ctx = self.hidden_norm(self.fc(aux[:n_ctx])).unsqueeze(0)
        tok = torch.full((b, n), self.mask_id, device=ids.device)
        tok[:, 0] = ids[anchors]
        x = self.embed_tokens(tok)
        q_pos = (anchors[:, None] + torch.arange(n, device=ids.device)).reshape(1, -1)
        k_pos = torch.cat([torch.arange(n_ctx, device=ids.device)[None], q_pos], dim=1)
        cos_q, sin_q = self.rope(q_pos, x.dtype)
        cos_k, sin_k = self.rope(k_pos, x.dtype)
        mask = block_mask(anchors, n_ctx, n)
        x = x.reshape(1, b * n, -1)
        for layer in self.layers:
            x = layer(x, ctx, cos_q, sin_q, cos_k, sin_k, mask)
        return self.norm(x).view(b, n, -1)

    @torch.no_grad()
    def chain(self, base: torch.Tensor, anchor_tok: torch.Tensor, gate: torch.Tensor | None = None):
        """Greedy left-to-right decode. ``gate`` [B, N] bool applies the Markov bias only where True
        (None: everywhere). Returns drafted tokens [B, N] and the logits each was taken from."""
        prev, toks, logits = anchor_tok, [], []
        for i in range(self.block):
            lg = base[:, i] + self.markov_head(prev).float()
            if gate is not None:
                lg = torch.where(gate[:, i, None], lg, base[:, i])
            prev = lg.argmax(-1)
            toks.append(prev)
            logits.append(lg)
        return torch.stack(toks, 1), torch.stack(logits, 1)
