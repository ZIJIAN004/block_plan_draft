"""Unit tests for bpd.train (tiny synthetic tensors on CPU; no model weights needed).

    python -m unittest discover -s tests
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    import torch
except ImportError as exc:
    raise unittest.SkipTest("torch not installed") from exc

from bpd.train.dataset import ResponseDataset, collate_single
from bpd.train.model import BlockDrafter, DraftConfig, build_block_attn_mask
from bpd.train.train import VARIANTS, accumulate_metrics, reduce_metrics, save_checkpoint, trainable_state


class DummyTokenizer:
    eos_token_id = 99

    def __call__(self, text: str, add_special_tokens: bool = False):
        ids = [10 + (ord(ch) % 50) for ch in text]
        return SimpleNamespace(input_ids=ids)


class DatasetTest(unittest.TestCase):
    def test_loss_mask_alignment_and_eos(self):
        tok = DummyTokenizer()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "resp.jsonl"
            rows = [
                {"id": "1", "lang": "en", "prompt_text": "abc", "response": "defgh", "finish_reason": "stop"},
                {"id": "2", "lang": "zh", "prompt_text": "abcd", "response": "efghi", "finish_reason": "length"},
            ]
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            ds = ResponseDataset(p, tok, max_seq_len=64)
            self.assertEqual(len(ds), 2)

            s0 = collate_single([ds[0]])
            # prompt len=3, resp len=5 + 1 eos = 6 -> total 9; loss_mask True on indices 2..7 (6 slots)
            self.assertEqual(s0["input_ids"].shape, (1, 9))
            self.assertEqual(int(s0["input_ids"][0, -1]), tok.eos_token_id)
            self.assertEqual(s0["loss_mask"][0].tolist(), [False, False, True, True, True, True, True, True, False])

            s1 = collate_single([ds[1]])
            # length finish_reason: no EOS appended -> prompt 4 + resp 5 = 9; loss_mask True on 3..7 (5 slots)
            self.assertEqual(s1["input_ids"].shape, (1, 9))
            self.assertNotEqual(int(s1["input_ids"][0, -1]), tok.eos_token_id)
            self.assertEqual(s1["loss_mask"][0].tolist(), [False, False, False, True, True, True, True, True, False])


class ModelVariantsTest(unittest.TestCase):
    def _tiny_cfg(self, variant: str) -> DraftConfig:
        spec = VARIANTS[variant]
        return DraftConfig(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            vocab_size=128,
            block_size=4,
            target_layer_ids=(1, 2),
            markov_mode=spec["markov_mode"],
            markov_rank=16,
            markov_sub_k=16,
            cond_mode=spec["cond_mode"],
            cond_topk=8,
        )

    def test_block_attn_mask_causality(self):
        anchors = torch.tensor([2, 5])
        mask = build_block_attn_mask(anchors, seq_len=10, block_size=3)[0, 0]
        self.assertEqual(mask.shape, (6, 16))
        # Block 0 (anchor=2) sees ctx 0..2 and block 0 slots (10..12), not ctx 3..9 or block 1 slots (13..15)
        self.assertTrue(bool(mask[0, :3].all()))
        self.assertFalse(bool(mask[0, 3:10].any()))
        self.assertTrue(bool(mask[0, 10:13].all()))
        self.assertFalse(bool(mask[0, 13:16].any()))
        # Block 1 (anchor=5) sees ctx 0..5 and block 1 slots (13..15)
        self.assertTrue(bool(mask[4, :6].all()))
        self.assertFalse(bool(mask[4, 6:10].any()))
        self.assertFalse(bool(mask[4, 10:13].any()))
        self.assertTrue(bool(mask[4, 13:16].all()))

    def test_all_five_variants_forward_backward_and_eval(self):
        torch.manual_seed(0)
        seq_len = 24
        input_ids = torch.randint(0, 128, (1, seq_len))
        loss_mask = torch.zeros(1, seq_len, dtype=torch.bool)
        loss_mask[0, 4:22] = True
        aux = torch.randn(1, seq_len, 2 * 32)
        last = torch.randn(1, seq_len, 32)

        for v in ("a", "b", "c", "d", "e"):
            cfg = self._tiny_cfg(v)
            model = BlockDrafter(cfg)
            out = model.forward_blocks(aux, input_ids, loss_mask, last, max_anchors=5)
            self.assertIsNotNone(out)
            loss, metrics = model.compute_loss_and_metrics(
                out, loss_chunk_blocks=2, eval_greedy_rollout=False, checkpoint_chunks=True
            )
            self.assertTrue(torch.isfinite(loss), f"non-finite loss for variant {v}")
            loss.backward()

            # Verifier tensors must remain frozen
            self.assertIsNone(model.embed_tokens.weight.grad)
            self.assertIsNone(model.lm_head.weight.grad)
            # Backbone must receive gradients
            self.assertIsNotNone(model.fc.weight.grad)
            self.assertGreater(float(model.fc.weight.grad.abs().sum()), 0.0)
            if cfg.cond_mode != "none":
                self.assertIsNotNone(model.cond_proj.weight.grad)
            if cfg.markov_mode != "none":
                self.assertIsNotNone(model.markov_head.w2.weight.grad)

            # Eval mode with serial greedy rollout
            model.eval()
            with torch.no_grad():
                out_e = model.forward_blocks(aux, input_ids, loss_mask, last, max_anchors=6)
                _, m_e = model.compute_loss_and_metrics(
                    out_e, loss_chunk_blocks=2, eval_greedy_rollout=True, checkpoint_chunks=False
                )
            sums: dict[str, float] = {}
            accumulate_metrics(sums, m_e)
            red = reduce_metrics(sums)
            self.assertIn("eal", red)
            self.assertGreaterEqual(red["eal"], 0.0)
            self.assertLessEqual(red["eal"], float(cfg.block_size))

    def test_checkpoint_save_and_reload(self):
        cfg = self._tiny_cfg("c")
        m1 = BlockDrafter(cfg)
        with tempfile.TemporaryDirectory() as d:
            save_checkpoint(Path(d) / "ckpt", m1, {"variant": "c"})
            st = torch.load(Path(d) / "ckpt" / "model.pt", map_location="cpu", weights_only=False)
            m2 = BlockDrafter(cfg)
            m2.load_state_dict(st["trainable"], strict=False)
            for k, v in trainable_state(m1).items():
                self.assertTrue(torch.equal(v, trainable_state(m2)[k]), k)


if __name__ == "__main__":
    unittest.main()
