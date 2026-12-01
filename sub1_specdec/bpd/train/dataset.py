"""Dataset of Qwen3-4B (prompt, response) trajectories for online drafter training."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset


class ResponseDataset(Dataset):
    """Loads generated JSONL responses and produces (input_ids, loss_mask, lang).

    ``loss_mask[t]`` is True iff position ``t`` predicts a response token ``t + 1``
    (including the closing EOS token when ``finish_reason == "stop"``).
    """

    def __init__(
        self,
        jsonl_path: str | Path,
        tokenizer,
        max_seq_len: int = 2048,
        min_response_tokens: int = 16,
        max_samples: int = 0,
    ) -> None:
        self.path = Path(jsonl_path)
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.min_response_tokens = min_response_tokens
        self.eos_id = tokenizer.eos_token_id

        rows: list[dict[str, Any]] = []
        with self.path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if not rec.get("response"):
                    continue
                rows.append(rec)
                if max_samples and len(rows) >= max_samples:
                    break
        if not rows:
            raise ValueError(f"no usable rows found in {self.path}")
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.rows[idx]
        prompt_ids = self.tokenizer(rec["prompt_text"], add_special_tokens=False).input_ids
        resp_ids = self.tokenizer(rec["response"], add_special_tokens=False).input_ids
        if rec.get("finish_reason") == "stop" and self.eos_id is not None:
            if not resp_ids or resp_ids[-1] != self.eos_id:
                resp_ids = resp_ids + [self.eos_id]

        # If prompt + response exceeds max_seq_len, keep the tail of the prompt or trim response
        # so at least min_response_tokens remain when possible.
        if len(prompt_ids) + len(resp_ids) > self.max_seq_len:
            max_prompt = max(1, self.max_seq_len - min(len(resp_ids), max(self.min_response_tokens, 256)))
            if len(prompt_ids) > max_prompt:
                prompt_ids = prompt_ids[:max_prompt]
            resp_ids = resp_ids[: self.max_seq_len - len(prompt_ids)]

        n_prompt = len(prompt_ids)
        full_ids = prompt_ids + resp_ids
        seq_len = len(full_ids)

        loss_mask = torch.zeros(seq_len, dtype=torch.bool)
        if len(resp_ids) > 0 and n_prompt > 0:
            # Position n_prompt - 1 predicts resp_ids[0]; position seq_len - 2 predicts full_ids[-1].
            loss_mask[n_prompt - 1 : seq_len - 1] = True

        return {
            "input_ids": torch.tensor(full_ids, dtype=torch.long).unsqueeze(0),
            "loss_mask": loss_mask.unsqueeze(0),
            "lang": rec.get("lang", "unk"),
            "id": rec.get("id", str(idx)),
        }


def collate_single(batch: list[dict[str, Any]]) -> dict[str, Any]:
    if len(batch) != 1:
        raise ValueError(f"expected batch_size=1, got {len(batch)}")
    return batch[0]
