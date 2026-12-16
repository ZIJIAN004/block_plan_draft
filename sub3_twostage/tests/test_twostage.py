"""CPU tests on a tiny drafter (no model weights needed).

    PYTHONPATH=.:../sub1_specdec python -m unittest tests.test_twostage
"""

import tempfile
import unittest

import torch

from bpd.probe.dspark import DSparkDraft
from tsd.train import (Gate, LRControl, accepted, block_logits, block_loss, build, fix_weights, gate_label, gate_loss,
                       load_weights, pick_anchors, serial_depth, set_trainable, slots, teacher_forced_top)
from tsd.whitebox import (NEW_FEATS, MicroGate, WhiteBoxGate, base_stats, compute_mumax, feasible, gate_fix_weights,
                          head_tensors, probe8, tsg_parallel, tsg_walk, w2_anchor_loss)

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


def random_head(seed=0):
    torch.manual_seed(seed)
    d = build(CFG)
    torch.nn.init.normal_(d.markov_head.markov_w2.weight, std=1.0)
    return d


def fake_gate(t, bias=0.0, in_dim=len(NEW_FEATS) + 4):
    """gate ckpt with random weights; returns (path, WhiteBoxGate)."""
    torch.manual_seed(1)
    g = MicroGate(in_dim)
    torch.nn.init.constant_(g.net[-1].bias, bias)
    path = f"{t}/gate_{in_dim}.pt"
    torch.save(dict(state=g.state_dict(), mu=torch.zeros(len(NEW_FEATS)), sd=torch.ones(len(NEW_FEATS)),
                    lam=0.0, feats=list(NEW_FEATS), train_prev="y"), path)
    return path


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

    def test_compute_mumax_and_feasible_exactness(self):
        d = random_head()
        h = d.markov_head
        w1, w2, w2m = head_tensors(h)
        torch.testing.assert_close(compute_mumax(h, chunk=5), (w1 @ w2.T).max(-1).values)
        torch.manual_seed(2)
        base = torch.randn(64, 4, 32) * 3
        base[:32, 0, :2] = 12.0              # tied top-2 far above the rest: prunable
        prev = torch.randint(0, 32, (64, 4))
        mumax = compute_mumax(h)
        _, slack, gap8, slack8, _, win = probe8(base_stats(base), prev, w1, w2, w2m, mumax)
        with torch.no_grad():
            full = (base + h(prev)).argmax(-1)
        pruned = ~feasible(slack, gap8, slack8)
        self.assertTrue(pruned.any())
        self.assertTrue(torch.equal(win[pruned], full[pruned]))

    def test_whitebox_gate_ckpt_and_parallel_walk_equivalence(self):
        d = random_head()
        torch.manual_seed(3)
        base = torch.randn(6, 4, 32) * 2
        anchor = torch.randint(0, 32, (6,))
        valid = torch.ones(6, 4, dtype=torch.bool)
        valid[5, 2:] = False
        mumax = compute_mumax(d.markov_head)
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaises(ValueError):
                WhiteBoxGate.from_ckpt(fake_gate(t, in_dim=len(NEW_FEATS) + 3), 4, "cpu")
            for bias in (-50.0, 50.0, 0.0):       # never / always (where feasible) / mixed
                wbg = WhiteBoxGate.from_ckpt(fake_gate(t, bias), 4, "cpu")
                y = torch.randint(0, 32, (6, 4))
                w = tsg_walk(wbg, d.markov_head, mumax, base, anchor, valid, y)
                y = w["toks"].clone()             # accept along the walk, then break one row
                y[0, 1] = (y[0, 1] + 1) % 32
                w = tsg_walk(wbg, d.markov_head, mumax, base, anchor, valid, y)
                prev = torch.cat([anchor[:, None], w["toks"][:, :-1]], 1)
                p = tsg_parallel(wbg, d.markov_head, mumax, base, prev, valid, y=y)
                self.assertTrue(torch.equal(p["toks"][valid], w["toks"][valid]), bias)
                self.assertTrue(torch.equal(p["feas"], w["feas"]))
                self.assertTrue(torch.equal(p["alive"], w["alive"]))
                self.assertEqual(w["acc"], 1 + 4 * 4 + 2)
                self.assertEqual(w["valid"], 22)
                if bias < 0:
                    self.assertEqual(w["calls"], 0)
                    keep = valid & p["feas"]
                    self.assertTrue(torch.equal(w["toks"][keep], base.argmax(-1)[keep]))
                if bias > 0:
                    self.assertEqual(w["calls"], int((valid & w["feas"]).sum()))
                    with torch.no_grad():
                        full = (base + d.markov_head(prev)).argmax(-1)
                    self.assertTrue(torch.equal(w["toks"][valid], full[valid]))

    def test_gate_fix_weights_and_zero_weight_loss(self):
        d = random_head()
        torch.manual_seed(4)
        base = torch.randn(5, 4, 32) * 2
        prev = torch.randint(0, 32, (5, 4))
        y = torch.randint(0, 32, (5, 4))
        y[:, 0] = base[:, 0].argmax(-1)
        valid = torch.ones(5, 4, dtype=torch.bool)
        valid[4, 3] = False
        mumax = compute_mumax(d.markov_head)
        with tempfile.TemporaryDirectory() as t:
            wbg = WhiteBoxGate.from_ckpt(fake_gate(t), 4, "cpu")
        p = tsg_parallel(wbg, d.markov_head, mumax, base, prev, valid, y=y)
        soft = gate_fix_weights(wbg, d.markov_head, mumax, base, prev, y, valid, survival_mode="none")
        torch.testing.assert_close(soft, valid.float() * p["feas"].float() * torch.sigmoid(p["g_logit"]))
        hard = gate_fix_weights(wbg, d.markov_head, mumax, base, prev, y, valid, gate_mode="hard", survival_mode="none")
        self.assertTrue(torch.equal(hard, p["on"].float()))
        bbw = gate_fix_weights(wbg, d.markov_head, mumax, base, prev, y, valid, select="gate_bbwrong",
                               survival_mode="none")
        self.assertTrue((bbw[:, 0] == 0).all())  # backbone already right
        alive = gate_fix_weights(wbg, d.markov_head, mumax, base, prev, y, valid, keep=0.2)
        torch.testing.assert_close(alive, p["alive"].float() * valid.float() * (soft + 0.2 * (1 - soft)))
        shat = gate_fix_weights(wbg, d.markov_head, mumax, base, prev, y, valid, survival_mode="shat")
        torch.testing.assert_close(shat, soft * p["shat"])
        self.assertEqual(float(alive[4, 3]), 0.0)
        w = alive.clone()
        w[0] = 0.0
        logits, t_logits = torch.randn(5, 4, 32), torch.randn(5, 4, 32)
        l1 = block_loss(logits, t_logits, y, w, 4.0, 0.1, 0.9)[0]
        logits2 = logits.clone()
        logits2[0] += torch.randn(4, 32) * 10
        torch.testing.assert_close(l1, block_loss(logits2, t_logits, y, w, 4.0, 0.1, 0.9)[0])
        l0 = block_loss(logits, t_logits, y, w, 0.0, 0.1, 0.9)[0]   # gamma <= 0: no slot decay
        self.assertTrue(torch.isfinite(l0))
        lg_z = logits.detach().clone().requires_grad_(True)
        lz, cz, tz = block_loss(lg_z, t_logits, y, torch.zeros_like(w), 4.0, 0.1, 0.9)
        self.assertEqual(float(lz), 0.0)
        self.assertTrue(torch.isfinite(lz) and cz == 0.0 and tz == 0.0)
        lz.backward()
        self.assertTrue(torch.equal(lg_z.grad, torch.zeros_like(lg_z)))

    def test_fix_gate_step_and_w2_anchor_reg(self):
        d = random_head()
        ref = build(CFG).markov_head
        ref.load_state_dict(d.markov_head.state_dict())
        ref.requires_grad_(False)
        before = snapshot(d)
        params = set_trainable(d, "fix")
        opt = torch.optim.SGD(params, lr=0.1)
        aux, ids, mask, anchors, t_logits = batch()
        pos, y, valid = slots(ids, mask, anchors, 4)
        logits, base = block_logits(d, aux, ids, anchors, pos, "fix")[:2]
        prev = torch.cat([ids[anchors][:, None], y[:, :-1]], 1)
        with tempfile.TemporaryDirectory() as t:
            wbg = WhiteBoxGate.from_ckpt(fake_gate(t), 4, "cpu")
        w = gate_fix_weights(wbg, ref, compute_mumax(ref), base.detach(), prev, y, valid, keep=0.1)
        self.assertTrue((w <= valid.float()).all() and (w >= 0).all())
        loss = block_loss(logits, t_logits, y, w, 4.0, 0.1, 0.9)[0]
        reg = w2_anchor_loss(d.markov_head.markov_w2.weight, ref.markov_w2.weight)
        self.assertEqual(float(reg), 0.0)
        (loss + reg).backward()
        opt.step()
        after = snapshot(d)
        self.assertFalse(torch.equal(before["markov_head.markov_w2.weight"], after["markov_head.markov_w2.weight"]))
        for k in before:
            if not k.startswith("markov_head."):
                self.assertTrue(torch.equal(before[k], after[k]), k)
        w2 = d.markov_head.markov_w2.weight.detach().requires_grad_(True)
        r = w2_anchor_loss(w2, ref.markov_w2.weight)
        r.backward()
        torch.testing.assert_close(w2.grad, (w2.detach() - ref.markov_w2.weight) / w2.shape[1])
        self.assertTrue(torch.equal(ref.markov_w2.weight, before["markov_head.markov_w2.weight"]))


if __name__ == "__main__":
    unittest.main()
