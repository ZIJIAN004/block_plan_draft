"""CPU tests on a tiny drafter (no model weights needed).

    PYTHONPATH=.:../sub1_specdec python -m unittest tests.test_twostage
"""

import tempfile
import unittest

import torch

from bpd.probe.dspark import DSparkDraft
from tsd.train import block_logits, block_loss, build, load_weights, pick_anchors, set_trainable

CFG = dict(block_size=4, mask_token_id=7, target_layer_ids=[1, 2], hidden_size=16, vocab_size=32,
           intermediate_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
           head_dim=4, rms_norm_eps=1e-6, rope_parameters={"rope_theta": 10000.0}, markov_rank=8)


def batch():
    torch.manual_seed(0)
    ids = torch.randint(0, 32, (20,))
    return torch.randn(20, 32), ids, torch.tensor([5, 9, 14]), torch.randn(3, 4, 32)


def step(draft, stage):
    params = set_trainable(draft, stage)
    opt = torch.optim.SGD(params, lr=0.1)
    aux, ids, anchors, t_logits = batch()
    y = ids[anchors[:, None] + torch.arange(4) + 1]
    loss, _, _ = block_loss(block_logits(draft, aux, ids, anchors, stage), t_logits, y, 4.0, 0.1, 0.9)
    loss.backward()
    opt.step()
    return loss


def snapshot(draft):
    return {k: v.detach().clone() for k, v in draft.state_dict().items()}


class TwoStageTest(unittest.TestCase):
    def test_anchors_cover_only_response_slots(self):
        mask = torch.zeros(20, dtype=torch.bool)
        mask[3:15] = True
        ok = pick_anchors(mask, 4, 100, None)
        self.assertEqual(ok.tolist(), list(range(3, 12)))
        self.assertEqual(pick_anchors(mask, 4, 3, None).tolist(), [3, 7, 11])
        some = pick_anchors(mask, 4, 5, torch.Generator().manual_seed(0))
        self.assertTrue(set(some.tolist()) <= set(ok.tolist()) and len(some) == 5)
        self.assertEqual(pick_anchors(mask[:2], 4, 5, None).numel(), 0)

    def test_stage1_leaves_markov_head_alone(self):
        d = build(CFG)
        before = snapshot(d)
        step(d, "1")
        after = snapshot(d)
        self.assertFalse(torch.equal(before["fc.weight"], after["fc.weight"]))
        for k in before:
            if k.startswith(("markov_head.", "embed_tokens.", "lm_head.")):
                self.assertTrue(torch.equal(before[k], after[k]), k)

    def test_stage2_trains_only_markov_head(self):
        d = build(CFG)
        before = snapshot(d)
        step(d, "2")
        after = snapshot(d)
        self.assertFalse(torch.equal(before["markov_head.markov_w2.weight"], after["markov_head.markov_w2.weight"]))
        for k in before:
            if not k.startswith("markov_head."):
                self.assertTrue(torch.equal(before[k], after[k]), k)

    def test_joint_trains_both(self):
        d = build(CFG)
        before = snapshot(d)
        step(d, "joint")
        after = snapshot(d)
        for k in ("fc.weight", "markov_head.markov_w2.weight"):
            self.assertFalse(torch.equal(before[k], after[k]), k)

    def test_fresh_markov_head_is_a_no_op(self):
        d = build(CFG)
        aux, ids, anchors, _ = batch()
        with torch.no_grad():
            torch.testing.assert_close(block_logits(d, aux, ids, anchors, "1"), block_logits(d, aux, ids, anchors, "2"))

    def test_save_load_roundtrip_and_init_from(self):
        d = build(CFG)
        step(d, "joint")
        with tempfile.TemporaryDirectory() as t:
            d.save(t, dtype=torch.float32)
            full = DSparkDraft.load(t, "cpu", torch.float32)
            for k, v in d.state_dict().items():
                torch.testing.assert_close(full.state_dict()[k], v)
            fresh = build(CFG)
            load_weights(fresh, t, markov=False)
            for k, v in d.state_dict().items():
                if k.startswith("markov_head."):
                    continue
                if not k.startswith(("embed_tokens.", "lm_head.")):
                    torch.testing.assert_close(fresh.state_dict()[k], v)
            self.assertEqual(float(fresh.markov_head.markov_w2.weight.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
