"""CPU tests on a tiny drafter (no model weights needed).

    PYTHONPATH=.:../sub1_specdec python -m unittest tests.test_twostage
"""

import tempfile
import unittest

import torch

from bpd.probe.dspark import DSparkDraft
from tsd.train import (Gate, LRControl, accepted, block_logits, block_loss, build, fix_weights, gate_label, gate_loss,
                       load_weights, pick_anchors, serial_depth, set_trainable, slots, teacher_forced_top)

CFG = dict(block_size=4, mask_token_id=7, target_layer_ids=[1, 2], hidden_size=16, vocab_size=32,
           intermediate_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
           head_dim=4, rms_norm_eps=1e-6, rope_parameters={"rope_theta": 10000.0}, markov_rank=8)


def batch():
    """20 tokens, response predicted from position 3 to 18; the last anchor's block runs past the end."""
    torch.manual_seed(0)
    ids = torch.randint(0, 32, (20,))
    mask = torch.zeros(20, dtype=torch.bool)
    mask[3:19] = True
    return torch.randn(20, 32), ids, mask, torch.tensor([5, 9, 17]), torch.randn(3, 4, 32)


def step(draft, stage):
    params = set_trainable(draft, stage)
    opt = torch.optim.SGD(params, lr=0.1)
    aux, ids, mask, anchors, t_logits = batch()
    pos, ref, valid = slots(ids, mask, anchors, 4)
    loss, _, _ = block_loss(block_logits(draft, aux, ids, anchors, pos, stage)[0], t_logits, ref, valid, 4.0, 0.1, 0.9)
    loss.backward()
    opt.step()
    return loss


def snapshot(draft):
    return {k: v.detach().clone() for k, v in draft.state_dict().items()}


class TwoStageTest(unittest.TestCase):
    def test_anchors_and_tail_slots(self):
        _, ids, mask, _, _ = batch()
        ok = pick_anchors(mask, 100, None)
        self.assertEqual(ok.tolist(), list(range(3, 19)))          # every response position, tail included
        self.assertEqual(pick_anchors(mask, 4, None).tolist(), [3, 8, 13, 18])
        some = pick_anchors(mask, 5, torch.Generator().manual_seed(0))
        self.assertTrue(set(some.tolist()) <= set(ok.tolist()) and len(some) == 5)
        pos, ref, valid = slots(ids, mask, torch.tensor([3, 17]), 4)
        self.assertEqual(pos.tolist(), [[3, 4, 5, 6], [17, 18, 19, 19]])
        self.assertEqual(valid.tolist(), [[True] * 4, [True, True, False, False]])
        self.assertEqual(ref[0].tolist(), ids[4:8].tolist())
        self.assertEqual(ref[1, :2].tolist(), ids[18:20].tolist())

    def test_invalid_slots_carry_no_loss(self):
        logits, t_logits = torch.randn(2, 4, 32), torch.randn(2, 4, 32)
        y = torch.randint(0, 32, (2, 4))
        valid = torch.tensor([[True] * 4, [True, True, False, False]])
        loss, _, _ = block_loss(logits, t_logits, y, valid, 4.0, 0.1, 0.9)
        logits2 = logits.clone()
        logits2[1, 2:] += torch.randn(2, 32) * 10
        y2 = y.clone()
        y2[1, 2:] = 0
        torch.testing.assert_close(loss, block_loss(logits2, t_logits, y2, valid, 4.0, 0.1, 0.9)[0])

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

    def test_joint_and_ft_train_both(self):
        for stage in ("joint", "ft"):
            d = build(CFG)
            before = snapshot(d)
            step(d, stage)
            after = snapshot(d)
            for k in ("fc.weight", "markov_head.markov_w2.weight"):
                self.assertFalse(torch.equal(before[k], after[k]), (stage, k))
            for k in ("embed_tokens.weight", "lm_head.weight"):
                self.assertTrue(torch.equal(before[k], after[k]), (stage, k))

    def test_lr_control_plateau(self):
        c = LRControl(warmup=4, patience=2, min_delta=0.01, decay=0.5, max_decays=1)
        self.assertEqual([c.factor(s) for s in range(5)], [0.25, 0.5, 0.75, 1.0, 1.0])
        for m in (0.5, 0.6, 0.605):          # gain, gain, too small
            c.observe(m)
        self.assertEqual((c.scale, c.decays, c.stop), (1.0, 0, False))
        c.observe(0.59)                      # second miss: first cut
        self.assertEqual((c.scale, c.decays, c.stop), (0.5, 1, False))
        c.observe(0.62)                      # gain resets the count
        c.observe(0.62)
        self.assertFalse(c.stop)
        c.observe(0.62)                      # plateau after the last allowed cut: stop
        self.assertEqual((c.scale, c.stop), (0.5, True))
        c2 = LRControl(4, 2, 0.01, 0.5, 1)
        c2.load_state_dict(c.state_dict())
        self.assertEqual(c2.state_dict(), c.state_dict())

    def test_fresh_markov_head_is_a_no_op(self):
        d = build(CFG)
        aux, ids, mask, anchors, _ = batch()
        pos = slots(ids, mask, anchors, 4)[0]
        with torch.no_grad():
            torch.testing.assert_close(block_logits(d, aux, ids, anchors, pos, "1")[0],
                                       block_logits(d, aux, ids, anchors, pos, "2")[0])

    def test_gate_stage_trains_only_the_gate(self):
        d = build(CFG)
        torch.nn.init.normal_(d.markov_head.markov_w2.weight, std=1.0)
        gate = Gate(16)
        before, g_before = snapshot(d), {k: v.clone() for k, v in gate.state_dict().items()}
        self.assertEqual(set_trainable(d, "gate"), [])
        params = list(gate.parameters())
        aux, ids, mask, anchors, t_logits = batch()
        pos, ref, valid = slots(ids, mask, anchors, 4)
        logits, base, h = block_logits(d, aux, ids, anchors, pos, "gate")
        self.assertFalse(logits.requires_grad or base.requires_grad or h.requires_grad)
        lab = gate_label(base.argmax(-1), logits.argmax(-1), t_logits.argmax(-1), valid)
        gate_loss(gate(h), lab, valid).backward()
        torch.optim.SGD(params, lr=0.1).step()
        after = snapshot(d)
        for k in before:
            self.assertTrue(torch.equal(before[k], after[k]), k)
        self.assertFalse(torch.equal(g_before["proj.bias"], gate.proj.bias))

    def test_gate_label_only_where_the_head_fixes(self):
        y = torch.tensor([[1, 2, 3, 4, 5, 6]])
        base = torch.tensor([[1, 0, 3, 0, 0, 0]])
        head = torch.tensor([[1, 2, 0, 9, 0, 6]])
        valid = torch.tensor([[True, True, True, True, True, False]])
        # both right / fixed / broken / changed but wrong / unchanged wrong / past the end
        self.assertEqual(gate_label(base, head, y, valid).tolist(), [[False, True, False, False, False, False]])
        logit = torch.randn(1, 6)
        l1 = gate_loss(logit, gate_label(base, head, y, valid), valid)
        logit2 = logit.clone()
        logit2[0, 5] += 5.0                  # invalid slots carry no loss
        torch.testing.assert_close(l1, gate_loss(logit2, gate_label(base, head, y, valid), valid))

    def test_fix_stage_trains_only_markov_head(self):
        d = build(CFG)
        before = snapshot(d)
        step(d, "fix")
        after = snapshot(d)
        self.assertFalse(torch.equal(before["markov_head.markov_w2.weight"], after["markov_head.markov_w2.weight"]))
        for k in before:
            if not k.startswith("markov_head."):
                self.assertTrue(torch.equal(before[k], after[k]), k)

    def test_fix_weights(self):
        y = torch.tensor([[1, 2, 3, 4, 5, 6]])
        base = torch.tensor([[1, 0, 3, 0, 0, 0]])
        ref = torch.tensor([[1, 2, 0, 9, 0, 6]])
        valid = torch.tensor([[True, True, True, True, True, False]])
        # both right / fixed / broken / changed but wrong / unchanged wrong / past the end
        self.assertEqual(fix_weights(base, ref, y, valid, "bbwrong", 0.0).tolist(), [[0, 1, 0, 1, 1, 0]])
        self.assertEqual(fix_weights(base, ref, y, valid, "c3", 0.0).tolist(), [[0, 0, 0, 1, 1, 0]])
        torch.testing.assert_close(fix_weights(base, ref, y, valid, "bbwrong", 0.1),
                                   torch.tensor([[0.1, 1, 0.1, 1, 1, 0]]))
        # zero-weight slots carry no loss
        logits, t_logits = torch.randn(1, 6, 32), torch.randn(1, 6, 32)
        w = fix_weights(base, ref, y, valid, "c3", 0.0)
        l1 = block_loss(logits, t_logits, y, w, 4.0, 0.1, 0.9)[0]
        logits2 = logits.clone()
        logits2[0, :3] += torch.randn(3, 32) * 10
        torch.testing.assert_close(l1, block_loss(logits2, t_logits, y, w, 4.0, 0.1, 0.9)[0])

    def test_serial_depth(self):
        on = torch.tensor([[False] * 4, [True, False, True, False], [True, True, False, True], [True] * 4])
        self.assertEqual(serial_depth(on), 0 + 1 + 2 + 4)

    def test_teacher_forced_accept_matches_greedy_chain(self):
        d = build(CFG)
        torch.nn.init.normal_(d.markov_head.markov_w2.weight, std=1.0)
        aux, ids, mask, anchors, _ = batch()
        pos, _, valid = slots(ids, mask, anchors, 4)
        with torch.no_grad():
            base = block_logits(d, aux, ids, anchors, pos, "1")[1]
            for g in (None, torch.rand(3, 4) > 0.5):
                chain_top = d.chain(base, ids[anchors], gate=g)[0]
                y = chain_top.clone()          # agree on a prefix, then differ
                y[0, 2] = (y[0, 2] + 1) % 32
                y[1, 0] = (y[1, 0] + 1) % 32
                tf_top, _ = teacher_forced_top(d, base, ids[anchors], y)
                b_top = base.argmax(-1)
                picked = tf_top if g is None else torch.where(g, tf_top, b_top)
                self.assertEqual(accepted(chain_top, y, valid), accepted(picked, y, valid))
                self.assertEqual(accepted(chain_top, y, valid), 2 + 0 + 2)

    def test_load_ignores_released_confidence_head(self):
        from safetensors.torch import save_file
        d = build(CFG)
        with tempfile.TemporaryDirectory() as t:
            d.save(t, dtype=torch.float32)
            state = {k: v.contiguous() for k, v in d.state_dict().items()}
            state["confidence_head.proj.weight"] = torch.zeros(1, 24)
            save_file(state, f"{t}/model.safetensors")
            load_weights(build(CFG), t, markov=False)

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
            ft = build(CFG)                  # ft starts from everything, Markov head included
            load_weights(ft, t, markov=True)
            for k, v in d.state_dict().items():
                if not k.startswith(("embed_tokens.", "lm_head.")):
                    torch.testing.assert_close(ft.state_dict()[k], v)


if __name__ == "__main__":
    unittest.main()
