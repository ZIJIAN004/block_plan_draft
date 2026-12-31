"""CPU tests of the verification-length heads, their calibration, the scheduler and the offline scripts.

    PYTHONPATH=. python -m unittest tests.test_conf_sched
"""

import contextlib
import io
import itertools
import json
import math
import tempfile
import unittest
from pathlib import Path

import torch

from bench.prune import chain
from scripts import eval_conf_sched, train_conf_heads
from scripts.collect_conf_data import collect_batch_record, collect_from_iter
from tests.test_twostage import CFG, random_head
from tsd import whitebox as wb
from tsd.conf_sched import (FEAT_MODES, MONOTONE_MODES, SPS_PRESETS, DSparkConfidenceHead, GlobalSurvivalHead,
                            PruneBlockMLPHead, PruneLinearHead, SPSProfile, compute_auroc, compute_ece,
                            compute_survival_metrics, dspark_conf_loss, export_dspark_with_confidence_head, fit_sts,
                            global_survival_loss, oracle_schedule_prefix_lengths, schedule_prefix_lengths,
                            truncate_draft_blocks)
from tsd.dspark import DSparkDraft

F = {name: i for i, name in enumerate(chain.PRUNE_FEATS)}


def world(seed, dtype=torch.float32, scale=0.4, rows=16, n=7, vocab=300, rank=16):
    g = torch.Generator().manual_seed(seed)
    w1, w2 = (torch.randn(vocab, rank, generator=g).mul(scale).to(dtype) for _ in range(2))
    base = (torch.randn(rows, n, vocab, generator=g) * 3).to(dtype)
    return chain.Head(w1, w2), base, torch.randint(vocab, (rows,), generator=g)


def blocks(m, n, seed=0, signal=1.5):
    """Synthetic blocks: a visible score per slot, acceptance drawn from it, a cut-off tail in every fourth block."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(m, n, generator=g)
    ok = torch.rand(m, n, generator=g) < torch.sigmoid(signal * x + 1)
    valid = torch.ones(m, n, dtype=torch.bool)
    valid[::4, n - 2:] = False
    return x, (ok & valid).long().cumprod(1).bool(), valid


def step_tokens(lengths, l_star, sps):
    """Tokens per ms of one step, spelled out."""
    return sum(1 + min(a, b) for a, b in zip(lengths, l_star)) * sps.sps(len(l_star) + sum(lengths))


class ConfSchedTest(unittest.TestCase):
    def assertSurvival(self, q):
        self.assertTrue(((q > 0) & (q < 1)).all())
        self.assertTrue((q[:, 1:] <= q[:, :-1]).all())

    # ------------------------------------------------------------------------------------ 1. features of the walk

    def test_prune_features_preserve_walk_and_match_whitebox(self):
        self.assertEqual(len(chain.PRUNE_FEATS), 20)
        kinds = set()
        for dtype, scale, ties, seed in itertools.product((torch.float32, torch.bfloat16), (0.0, 0.1, 0.4, 1.5),
                                                          (False, True), range(3)):
            head, base, prev = world(seed, dtype, scale)
            base = base.round() if ties else base
            toks, kind = chain.walk(head, base, prev)
            toks2, kind2, f = chain.walk_with_features(head, base, prev)
            self.assertTrue(torch.equal(toks, toks2) and torch.equal(kind, kind2))
            self.assertTrue(torch.equal(f, chain.features_from_walk(head, base, prev, toks, kind)))
            self.assertEqual((f.dtype, f.shape), (torch.float32, (16, 7, 20)))
            self.assertTrue(torch.isfinite(f).all())
            kinds |= set(kind.unique().tolist())
            # the winner against the backbone's first choice and against the rest of the top 8, from the full head
            p = torch.cat([prev[:, None], toks[:, :-1]], 1)
            full = (base + (head.w1[p].float() @ head.w2.float().T).to(dtype)).float()
            top = base.sort(dim=-1, descending=True, stable=True).indices[..., :8]
            self.assertTrue(torch.equal(f[..., F["flipped"]], (toks != top[..., 0]).float()))
            self.assertTrue(torch.equal(f[..., F["outside_top8"]], (~(top == toks[..., None]).any(-1)).float()))
            tol = 0.0 if scale == 0 else 1e-4 if dtype == torch.float32 else 0.3    # summation order; bfloat16 steps
            win = full.gather(-1, toks[..., None])[..., 0]
            torch.testing.assert_close(f[..., F["win_gain_bb1"]], win - full.gather(-1, top)[..., 0], atol=tol, rtol=0)
            self.assertTrue((f[..., F["win_gain_bb1"]][toks == top[..., 0]] == 0).all())
            self.assertTrue((f[..., F["win_margin_top8"]] >= 0).all())
            if dtype == torch.float32 and not ties:         # topk and a stable sort may order equal logits differently
                bs = wb.base_stats(base)
                f10, *_, phat, _ = wb.probe8(bs, p, head.w1, head.w2, head.w2_mean, head.mumax)
                ours = f[..., [F[k] for k in ("m12", "m15", "p1", "H16", "d1", "gap8", "gap8_pos", "slack8", "slack",
                                              "w1_norm", "shat")]]
                self.assertEqual(ours.shape[-1], len(wb.NEW_FEATS))
                torch.testing.assert_close(ours, torch.cat([f10, wb.survival(phat)[..., None]], -1), atol=1e-5, rtol=0)
                torch.testing.assert_close(f[..., F["phat"]], phat, atol=1e-5, rtol=0)
        self.assertEqual(kinds, {0, 2})

    def test_feature_values_of_hand_made_flips(self):
        # one-dimensional head: the bias of token v is w2[v] whatever came before
        for dtype in (torch.float32, torch.bfloat16):
            for bias, tok, want in (
                    ({}, 20, dict(is_certified=1, flipped=0, outside_top8=0, win_gain_bb1=0, win_margin_top8=1)),
                    ({5: 5.0}, 5, dict(is_certified=1, flipped=1, outside_top8=0, win_gain_bb1=4, win_margin_top8=4)),
                    ({30: 20.0}, 30, dict(is_certified=0, flipped=1, outside_top8=1, win_gain_bb1=10, win_margin_top8=10))):
                base = torch.full((1, 1, 32), -20.0, dtype=dtype)
                for rank, v in enumerate((20, 5, 21, 6, 22, 7, 23, 8)):     # the top 8: 10, 9, ..., 3
                    base[..., v] = 10 - rank
                base[..., 30] = 0                                           # the ninth
                w2 = torch.zeros(32, 1, dtype=dtype)
                for v, b in bias.items():
                    w2[v] = b
                toks, _, f = chain.walk_with_features(chain.Head(torch.ones(32, 1, dtype=dtype), w2), base,
                                                      torch.tensor([3]))
                self.assertEqual(toks.item(), tok)
                self.assertEqual({k: f[0, 0, F[k]].item() for k in want}, want)
                self.assertEqual([f[0, 0, F[k]].item() for k in ("m12", "m15", "m19")], [1, 4, 10])

    # ------------------------------------------------------------------------------------ 2. DSpark's head

    def test_part1_dspark_head_forward_train_and_export(self):
        n, hidden, r = 4, 16, 8
        x, z, valid = blocks(512, n)
        g = torch.Generator().manual_seed(1)
        h, w1 = torch.randn(512, n, hidden, generator=g), torch.randn(512, n, r, generator=g)
        h[..., 0] = x                                           # what decides acceptance is linearly readable
        toks = torch.zeros(512, n, dtype=torch.long)
        ok = torch.rand(512, n, generator=g) < torch.sigmoid(1.5 * x + 1)
        z = (ok & valid).long().cumprod(1).bool()
        data = dict(draft_toks=toks, target_y=(~ok).long(), valid=valid, z_surv=z,
                    tv_cstar_rollout=torch.sigmoid(1.5 * x + 1).half())
        idx = torch.arange(512)

        torch.manual_seed(0)
        head = DSparkConfidenceHead(hidden, r, n)
        head.set_temperatures(torch.tensor([0.5, 1.0, 2.0, 3.0]))
        q = head.prefix_survival(h, w1)
        self.assertEqual((q.shape, q.dtype), ((512, n), torch.float32))
        self.assertTrue(torch.equal(q, head.calibrated_conf(h, w1).cumprod(-1)))
        self.assertSurvival(q)
        torch.testing.assert_close(head.calibrated_conf(h, w1), torch.sigmoid(head.raw_logits(h, w1) / head.temperatures))
        for bad in (torch.ones(3), torch.tensor([1.0, 1.0, 0.0, 1.0]), torch.tensor([1.0, math.nan, 1.0, 1.0])):
            with self.assertRaises(ValueError):
                head.set_temperatures(bad)

        for mode in ("greedy_01", "tv_soft"):
            c, mask = train_conf_heads.dspark_targets(data, idx, mode, "auto", "rollout")
            if mode == "greedy_01":                             # slot 0, and those behind an accepted prefix
                self.assertTrue(torch.equal(c.bool(), ok))
                alive = torch.cat([torch.ones(512, 1, dtype=torch.bool), z[:, :-1]], 1)
                self.assertTrue(torch.equal(mask, valid & alive) and not torch.equal(mask, valid))
            else:
                self.assertTrue(torch.equal(mask, valid))
            torch.manual_seed(0)
            head = DSparkConfidenceHead(hidden, r, n, bias=True)
            opt = torch.optim.Adam(head.parameters(), lr=0.03)
            losses = []
            for _ in range(150):
                loss = dspark_conf_loss(head.raw_logits(h, w1), c, mask, float(n))
                opt.zero_grad()
                loss.backward()
                self.assertGreater(head.proj.weight.grad.abs().sum().item(), 0)
                opt.step()
                losses.append(loss.item())
            self.assertLess(losses[-1], 0.85 * losses[0], mode)
            # nothing outside the mask matters, not even NaN
            logits = head.raw_logits(h, w1).detach()
            loss = dspark_conf_loss(logits, c, mask, 4.0)
            broken = logits.masked_fill(~mask, math.nan).requires_grad_()
            again = dspark_conf_loss(broken, c.masked_fill(~mask, math.nan), mask, 4.0)
            self.assertEqual(again.item(), loss.item())
            again.backward()
            self.assertTrue((broken.grad[~mask] == 0).all() and torch.isfinite(broken.grad).all())
        # the weights: exp(-i / gamma), or none
        lg, c, m = torch.tensor([[0.3, -1.0]]), torch.tensor([[1.0, 0.25]]), torch.ones(1, 2)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(lg, c, reduction="none")[0]
        d = math.exp(-1 / 2.0)
        self.assertAlmostEqual(dspark_conf_loss(lg, c, m, 2.0).item(), ((bce[0] + d * bce[1]) / (1 + d)).item(), places=6)
        self.assertAlmostEqual(dspark_conf_loss(lg, c, m, 0.0).item(), bce.mean().item(), places=6)

        for bias, dtype in ((False, torch.float32), (True, torch.float32), (False, torch.bfloat16)):
            with tempfile.TemporaryDirectory() as t:
                draft = random_head()
                draft.save(f"{t}/draft", dtype=torch.float32)
                with self.assertRaises(ValueError):             # no head in there yet
                    DSparkConfidenceHead.from_dspark_safetensors(f"{t}/draft")
                head = DSparkConfidenceHead(CFG["hidden_size"], CFG["markov_rank"], CFG["block_size"], bias)
                head.set_temperatures(torch.tensor([0.5, 1.0, 2.0, 3.0]))
                export_dspark_with_confidence_head(f"{t}/draft", head, f"{t}/once", dtype)
                export_dspark_with_confidence_head(f"{t}/once", head, f"{t}/out", dtype)    # replaces a head, too
                back = DSparkConfidenceHead.from_dspark_safetensors(f"{t}/out")
                self.assertEqual(back.config, head.config)
                for k, v in head.state_dict().items():
                    want = v if k == "temperatures" else v.to(dtype).float()
                    self.assertTrue(torch.equal(back.state_dict()[k], want), k)
                self.assertTrue(json.loads(Path(f"{t}/out/config.json").read_text())["enable_confidence_head"])
                loaded = DSparkDraft.load(f"{t}/out", "cpu", torch.float32).state_dict()
                for k, v in draft.state_dict().items():
                    self.assertTrue(torch.equal(loaded[k], v.to(dtype).float()), k)
                with self.assertRaises(ValueError):
                    export_dspark_with_confidence_head(f"{t}/draft", DSparkConfidenceHead(15, 8, 4), f"{t}/x")

        ck = head.to_ckpt_dict(dict(epoch=3))
        self.assertEqual(ck["epoch"], 3)
        h16, w8 = torch.randn(5, 4, 16), torch.randn(5, 4, 8)
        self.assertTrue(torch.equal(DSparkConfidenceHead.from_ckpt_dict(ck).prefix_survival(h16, w8),
                                    head.prefix_survival(h16, w8)))
        with self.assertRaises(ValueError):
            GlobalSurvivalHead.from_ckpt_dict(ck)

    # ------------------------------------------------------------------------------------ 3. the global head

    def test_part2_global_head_monotonicity_noncausal_and_ablations(self):
        n, m = 5, 128
        x, z, valid = blocks(m, n)
        g = torch.Generator().manual_seed(1)
        full = dict(prune_feats=torch.randn(m, n, 20, generator=g), h=torch.randn(m, n, 24, generator=g),
                    w1_prev=torch.randn(m, n, 8, generator=g))
        for k in full:
            full[k][..., 0] = 2 * x
        needs = dict(prune_only={"prune_feats"}, prune_w1={"prune_feats", "w1_prev"}, prune_h={"prune_feats", "h"},
                     prune_h_w1=set(full), h_w1_only={"h", "w1_prev"})
        self.assertEqual(set(needs), set(FEAT_MODES))
        for feat, mono in itertools.product(FEAT_MODES, MONOTONE_MODES):
            with self.subTest(feat=feat, mono=mono):
                torch.manual_seed(0)
                head = GlobalSurvivalHead(n, feat, mono, hidden_size=24, markov_rank=8, d_model=32, d_h=16, d_w=8,
                                          ffn_dim=32).eval()
                x_in = {k: v if k in needs[feat] else None for k, v in full.items()}
                head.set_temperatures(torch.tensor([0.3, 1.0, 5.0, 0.7, 2.0]))
                for scale in (0.0, 1.0, 1e4, 1e15, -1e15):
                    self.assertSurvival(head.prefix_survival(**{k: None if v is None else v * scale
                                                                for k, v in x_in.items()}))
                # inputs it does not need are ignored, those it needs are asked for
                self.assertTrue(torch.equal(head.prefix_survival(**full), head.prefix_survival(**x_in)))
                for k in needs[feat]:
                    with self.assertRaises(ValueError):
                        head.prefix_survival(**{**full, k: None})
                # the first slot sees the last one
                bumped = {k: None if v is None else torch.cat([v[:, :-1], v[:, -1:] + torch.randn_like(v[:, -1:])], 1)
                          for k, v in x_in.items()}
                moved = (head.prefix_survival(**bumped)[:, 0] - head.prefix_survival(**x_in)[:, 0]).abs()
                self.assertGreater(moved.median().item(), 1e-5)

                head.set_temperatures(torch.ones(n))
                out = head.forward_step_logits(**x_in)
                self.assertEqual(out["pmf_logits"] is None, mono == "hazard")
                torch.testing.assert_close(out["survival"], out["log_survival"].exp())
                if mono == "pmf":                                       # T = 1 gives the tail sums of the distribution
                    self.assertEqual(out["pmf_logits"].shape, (m, n + 1))
                    pi = out["pmf_logits"].double().softmax(-1)
                    tail = torch.stack([pi[:, i + 1:].sum(1) for i in range(n)], 1).float()
                    torch.testing.assert_close(out["survival"], tail, atol=1e-6, rtol=1e-5)

                opt = torch.optim.Adam(head.parameters(), lr=3e-3)
                kw = dict(nll_weight=0.3 if mono == "pmf" else 0.0, utility_weight=0.3)
                head.train()
                losses = []
                for _ in range(60):
                    loss, metrics = global_survival_loss(head.forward_step_logits(**x_in), z, valid, **kw)
                    opt.zero_grad()
                    loss.backward()
                    self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters()))
                    opt.step()
                    losses.append(loss.item())
                self.assertTrue(all(math.isfinite(v) for v in losses))
                self.assertEqual(set(metrics), {"bce", "utility_regret", "loss"} | ({"nll"} if mono == "pmf" else set()))
                thirds = [sum(losses[i:i + 20]) for i in (0, 20, 40)]
                self.assertTrue(thirds[0] > thirds[1] > thirds[2], thirds)
                self.assertLess(sum(losses[-5:]), 0.85 * 5 * losses[0])

                head.eval()
                head.set_prune_norm(torch.arange(20.0), torch.cat([torch.zeros(1), torch.full((19,), 2.0)]))
                self.assertEqual(head.prune_sd[:2].tolist(), [1.0, 2.0])
                back = GlobalSurvivalHead.from_ckpt_dict(head.to_ckpt_dict())
                self.assertTrue(torch.equal(back.prefix_survival(**x_in), head.prefix_survival(**x_in)))

    def test_pmf_logits_far_apart_stay_finite(self):
        head = GlobalSurvivalHead(4, monotone_mode="pmf").eval()
        with torch.no_grad():
            for p in (head.out_proj, head.full_proj):
                p.weight.mul_(1e6)
        f = torch.randn(64, 4, 20, requires_grad=True)
        out = head.forward_step_logits(f)
        self.assertSurvival(out["survival"])
        z = torch.rand(64, 4).lt(0.5).long().cumprod(1).bool()
        loss, _ = global_survival_loss(out, z, torch.ones(64, 4, dtype=torch.bool), nll_weight=1.0, utility_weight=1.0)
        loss.backward()
        self.assertTrue(torch.isfinite(loss) and torch.isfinite(f.grad).all())

    def test_global_loss_values(self):
        """Against the definitions, with a complete, a rejected, a right-censored and an empty block."""
        psi = torch.tensor([[0.2, -0.5, 1.0, 0.3]] * 4).double()
        pi = psi.softmax(-1)
        q = torch.stack([pi[:, i + 1:].sum(1) for i in range(3)], 1)
        out = dict(log_survival=q.log(), pmf_logits=psi)
        valid = torch.tensor([[1, 1, 1], [1, 1, 1], [1, 1, 0], [0, 0, 0]]).bool()
        z = torch.tensor([[1, 1, 1], [1, 0, 0], [1, 1, 0], [0, 0, 0]]).bool()
        loss, got = global_survival_loss(out, z, valid, nll_weight=1.0, utility_weight=1.0, cost_grid=(0.4,), utility_temp=0.1)
        bce = torch.where(z, -q.log(), -(1 - q).log())[valid].mean()
        nll = -(pi[0, 3].log() + pi[1, 1].log() + pi[2, 2:].sum().log()) / 3
        gain = z.double() - 0.4
        regret = (gain.clamp_min(0) - torch.sigmoid((q - 0.4) / 0.1) * gain)[valid]
        self.assertTrue((regret >= 0).all())
        for name, want in (("bce", bce), ("nll", nll), ("utility_regret", regret.mean())):
            self.assertAlmostEqual(got[name], want.item(), places=6, msg=name)
        self.assertAlmostEqual(loss.item(), (bce + nll + regret.mean()).item(), places=6)
        w = torch.exp(-torch.arange(3) / 2.0) * valid
        self.assertAlmostEqual(global_survival_loss(out, z, valid, gamma=2.0)[1]["bce"],
                               ((torch.where(z, -q.log(), -(1 - q).log()) * w).sum() / w.sum()).item(), places=6)
        off = dict(log_survival=q.log().masked_fill(~valid, math.nan))
        self.assertAlmostEqual(global_survival_loss(off, z, valid)[0].item(), bce.item(), places=6)

    # ------------------------------------------------------------------------------------ 3b. the light heads

    def test_light_heads_sizes_survival_calibration_and_roundtrip(self):
        def params(head):
            return sum(p.numel() for p in head.parameters() if p.requires_grad)
        self.assertEqual(params(PruneLinearHead(7, 20)), 21)
        self.assertEqual(params(PruneLinearHead(7, 20, feat_slice=6)), 7)
        self.assertEqual(params(PruneBlockMLPHead(7, 20, 128, 2)), 35463)
        self.assertEqual(params(PruneBlockMLPHead(7, feat_slice=6)), (42 + 1) * 128 + 129 * 128 + 129 * 7)
        self.assertEqual(chain.PRUNE_FEATS[:6], ("m12", "m15", "m19", "p1", "p_top8", "H16"))   # what feat_slice 6 means

        n, m = 7, 256
        x, z, valid = blocks(m, n)
        feats = torch.randn(m, n, 20, generator=torch.Generator().manual_seed(1)) * 3 + 5
        feats[..., 0] = 2 * x + 5
        mu, sd = torch.linspace(-3, 5, 20), torch.cat([torch.full((19,), 3.0), torch.zeros(1)])
        temps = torch.tensor([0.3, 1.0, 5.0, 0.7, 2.0, 1.5, 0.9])
        for cls, kw in ((PruneLinearHead, {}), (PruneLinearHead, dict(feat_slice=6)), (PruneBlockMLPHead, {}),
                        (PruneBlockMLPHead, dict(hidden_dim=16, n_hidden=1, dropout=0.2, feat_slice=6))):
            with self.subTest(arch=cls.arch, **kw):
                torch.manual_seed(0)
                head = cls(n, **kw).eval()
                self.assertEqual((head.uses_h, head.uses_w1, head.uses_prune), (False, False, True))
                self.assertEqual({k: v.shape for k, v in head.named_buffers()},
                                 dict(prune_mu=(20,), prune_sd=(20,), temperatures=(n,)))
                before = head.forward_step_logits(feats)
                self.assertEqual(before["hazard_logits"].shape, (m, n))
                self.assertIsNone(before["pmf_logits"])

                # the head sees (x - mu) / sd, a constant feature being only centred
                head.set_prune_norm(mu, sd)
                self.assertEqual(head.prune_sd.tolist(), [3.0] * 19 + [1.0])
                out = head.forward_step_logits(feats)
                self.assertFalse(torch.allclose(out["hazard_logits"], before["hazard_logits"]))
                plain = cls(n, **kw).eval()
                plain.load_state_dict({**head.state_dict(), "prune_mu": torch.zeros(20), "prune_sd": torch.ones(20)})
                torch.testing.assert_close(plain.forward_step_logits((feats - mu) / head.prune_sd), out)

                # the temperatures divide the step logits, and only that
                head.set_temperatures(temps)
                hot = head.forward_step_logits(feats)
                self.assertTrue(torch.equal(hot["hazard_logits"], out["hazard_logits"]))
                torch.testing.assert_close(hot["survival"], torch.sigmoid(out["hazard_logits"] / temps).cumprod(-1))
                torch.testing.assert_close(hot["survival"], hot["log_survival"].exp())
                self.assertTrue(torch.equal(head.prefix_survival(feats), hot["survival"]))
                for bad in (torch.ones(n - 1), torch.zeros(n), torch.full((n,), math.nan)):
                    with self.assertRaises(ValueError):
                        head.set_temperatures(bad)
                for scale in (0.0, 1.0, 1e4, 1e15, -1e15):
                    self.assertSurvival(head.prefix_survival(feats * scale))
                    self.assertTrue((head.forward_step_logits(feats * scale)["log_survival"].diff(dim=-1) <= 0).all())

                with tempfile.TemporaryDirectory() as t:
                    torch.save(head.to_ckpt_dict(dict(epoch=3)), Path(t) / "h.pt")
                    ckpt = torch.load(Path(t) / "h.pt", weights_only=True)
                self.assertEqual((ckpt["arch"], ckpt["epoch"], ckpt["config"]), (cls.arch, 3, head.config))
                back = cls.from_ckpt_dict(ckpt)
                self.assertFalse(back.training)
                self.assertTrue(torch.equal(back.prefix_survival(feats), hot["survival"]))
                with self.assertRaises(ValueError):
                    GlobalSurvivalHead.from_ckpt_dict(ckpt)

                # it learns, and the STS temperatures lower its calibration error
                head.set_temperatures(torch.ones(n))
                head.train()
                opt = torch.optim.Adam(head.parameters(), lr=1e-2)
                losses = []
                for _ in range(100):
                    loss, _ = global_survival_loss(head.forward_step_logits(feats), z, valid, utility_weight=0.3)
                    opt.zero_grad()
                    loss.backward()
                    self.assertTrue(all(torch.isfinite(p.grad).all() for p in head.parameters()))
                    opt.step()
                    losses.append(loss.item())
                self.assertLess(losses[-1], 0.85 * losses[0])
                head.eval()
                with torch.no_grad():                               # overconfident: the last layer times 4
                    for p in list(head.parameters())[-2:]:
                        p.mul_(4)
                raw = compute_survival_metrics(head.prefix_survival(feats), z, valid)["macro"]["ece"]
                fitted, _ = fit_sts(head.forward_step_logits(feats)["hazard_logits"], z, valid)
                head.set_temperatures(fitted)
                self.assertLess(compute_survival_metrics(head.prefix_survival(feats), z, valid)["macro"]["ece"], raw)

    def test_light_heads_visibility_slice_and_bad_arguments(self):
        n = 7
        feats = torch.randn(64, n, 20, generator=torch.Generator().manual_seed(2))
        first, last, tail = feats.clone(), feats.clone(), feats.clone()
        first[:, 0] += 1
        last[:, -1] += 1
        tail[..., 6:] += 100
        for cls in (PruneLinearHead, PruneBlockMLPHead):
            torch.manual_seed(0)
            full, six = cls(n).eval(), cls(n, feat_slice=6).eval()

            def moved(head, x):
                return (head.forward_step_logits(x)["hazard_logits"] != head.forward_step_logits(feats)["hazard_logits"])
            for head in (full, six):
                if cls is PruneBlockMLPHead:                        # both ways across the whole block
                    self.assertTrue(moved(head, last)[:, 0].float().mean() > 0.9)
                    self.assertTrue(moved(head, first)[:, -1].float().mean() > 0.9)
                else:                                               # only the slot itself, by one rule for all slots
                    self.assertEqual(moved(head, last).any(0).tolist(), [False] * (n - 1) + [True])
                    self.assertTrue(torch.equal(head.prefix_survival(last)[:, 0], head.prefix_survival(feats)[:, 0]))
                    same = head.forward_step_logits(feats[:, :1].expand(-1, n, -1))["hazard_logits"]
                    self.assertTrue(torch.equal(same, same[:, :1].expand(-1, n)))
            self.assertFalse(moved(six, tail).any())
            self.assertTrue(moved(full, tail).any())
            for bad in (dict(feat_slice=0), dict(feat_slice=-1), dict(feat_slice=21), dict(prune_dim=0), dict(block_size=0)):
                with self.assertRaises(ValueError, msg=str(bad)):
                    cls(**{"block_size": n, **bad})
        for bad in (dict(n_hidden=0), dict(hidden_dim=0), dict(dropout=-0.1), dict(dropout=1.0)):
            with self.assertRaises(ValueError, msg=str(bad)):
                PruneBlockMLPHead(n, **bad)

    # ------------------------------------------------------------------------------------ 4. calibration, metrics

    def test_sts_calibration_reduces_ece_and_preserves_order(self):
        m, n = 20000, 5
        g = torch.Generator().manual_seed(0)
        true = 1.2 * torch.randn(m, n, generator=g) + 1.5
        valid = torch.ones(m, n, dtype=torch.bool)
        valid[::5, 3:] = False
        z = ((torch.rand(m, n, generator=g) < torch.sigmoid(true)) & valid).long().cumprod(1).bool()
        for factor in (2.5, 0.4):
            temps, diag = fit_sts(true * factor, z, valid)
            head = DSparkConfidenceHead(1, 0, n)
            with torch.no_grad():
                head.proj.weight.fill_(1.0)
            h, none = (true * factor)[..., None], torch.zeros(m, n, 0)
            raw = head.prefix_survival(h, none)
            head.set_temperatures(temps)
            q = head.prefix_survival(h, none)
            for i in range(n):
                on = valid[:, i]
                before, after = compute_ece(raw[on, i], z[on, i]), compute_ece(q[on, i], z[on, i])
                self.assertLess(after, before)
                self.assertAlmostEqual(before, diag["ece_raw"][i], places=5)
                self.assertAlmostEqual(after, diag["ece_calibrated"][i], places=3)      # float32 at the bin edges
                self.assertLess(after, 0.02)
                self.assertAlmostEqual(math.log(temps[i]), math.log(factor), delta=0.25)
            self.assertAlmostEqual(compute_auroc(raw[:, 0], z[:, 0]), compute_auroc(q[:, 0], z[:, 0]), places=6)
            self.assertSurvival(q)
        # no data, or nothing to gain: stay at 1
        temps, diag = fit_sts(true[:100], z[:100], torch.zeros(100, n, dtype=torch.bool))
        self.assertEqual((temps.tolist(), diag["n"]), ([1.0] * n, [0] * n))
        self.assertEqual(fit_sts(torch.zeros(100, 2), z[:100, :2], valid[:100, :2])[0].tolist(), [1.0, 1.0])

    def test_metrics_by_hand(self):
        p, y = torch.tensor([0.1, 0.12, 0.9, 1.0]), torch.tensor([0, 1, 1, 1])
        self.assertAlmostEqual(compute_ece(p, y, 10), (0.78 + 0.1 + 0.0) / 4, places=6)     # 1.0 joins the last bin
        s, t = torch.tensor([0.1, 0.4, 0.4, 0.8, 0.4]), torch.tensor([0, 0, 1, 1, 0])
        pairs = [(a > b) + 0.5 * (a == b) for a in s[t == 1].tolist() for b in s[t == 0].tolist()]
        self.assertAlmostEqual(compute_auroc(s, t), sum(pairs) / len(pairs), places=9)
        self.assertEqual(compute_auroc(s, torch.ones(5)), 0.5)

    # ------------------------------------------------------------------------------------ 5. scheduler

    def test_prefix_scheduler_algorithm1_counterexample_and_oracle_bound(self):
        # DSpark, appendix A: theta = 1.0, 0.9, 1.134
        sps = SPSProfile.from_table({1: 1.0, 2: 0.5, 3: 0.45})
        a = torch.tensor([[0.8, 0.72]])
        lengths, st = schedule_prefix_lengths(a, sps)
        self.assertEqual((lengths.tolist(), st["tokens_per_ms"]), ([0], 1.0))
        lengths, st = schedule_prefix_lengths(a, sps, early_stop=False)
        self.assertEqual(lengths.tolist(), [2])
        self.assertAlmostEqual(st["tokens_per_ms"], 1.134, places=6)
        for bad in ([[0.5, 0.6]], [[1.2, 0.6]], [[math.nan, 0.6]]):
            with self.assertRaises(ValueError):
                schedule_prefix_lengths(torch.tensor(bad), sps)

        # equal survivals: earlier slots first, and among those the first request
        a = torch.tensor([[0.9, 0.9, 0.9], [0.9, 0.9, 0.9]])
        for k, want in enumerate(([0, 0], [1, 0], [1, 1], [2, 1], [2, 2], [3, 2], [3, 3])):
            cliff = SPSProfile(lambda b, k=k: 1.0 if b <= 2 + k else 1e6)      # room for exactly k draft tokens
            for early in (True, False):
                self.assertEqual(schedule_prefix_lengths(a, cliff, early_stop=early)[0].tolist(), want)

        # against a direct transcription of Algorithm 1
        g = torch.Generator().manual_seed(0)
        for trial in range(60):
            r, n = 1 + trial % 6, 1 + trial % 5
            a = torch.rand(r, n, generator=g).mul(8).round().div(8).cumprod(1)         # many ties
            prof = SPS_PRESETS["jagged_tile16"] if trial % 2 else SPSProfile.roofline(4.0, 0.7, 3)
            got = schedule_prefix_lengths(a, prof)[0].tolist()
            ell, tau, k = [0] * r, float(r), 0
            top = tau * prof.sps(r)
            for neg, j, q in sorted((-a[q, j].item(), j, q) for q in range(r) for j in range(n)):
                tau, k = tau - neg, k + 1
                if tau * prof.sps(r + k) <= top:
                    break
                top, ell[q] = tau * prof.sps(r + k), j + 1
            self.assertEqual(got, ell)

        # the busier the engine gets per token, the less is verified
        a = torch.sigmoid(torch.randn(16, 7, generator=g) + 2).cumprod(1)
        for early in (True, False):
            mean = [schedule_prefix_lengths(a, p, early_stop=early)[0].float().mean().item()
                    for p in (SPSProfile.roofline(b_knee=10 ** 6), SPSProfile.roofline(b_knee=16),
                              SPSProfile.roofline(t_tok_ms=0.4, b_knee=16), SPSProfile.roofline(t_tok_ms=50.0, b_knee=16))]
            self.assertEqual((mean, mean[0], mean[-1]), (sorted(mean, reverse=True), 7.0, 0.0))
            self.assertGreater(mean[1], mean[2])

        # the oracle: equal to trying all (N+1)^R choices, and above every policy
        for trial in range(80):
            r, n = 1 + trial % 4, 1 + trial % 5
            falling = 1 + torch.rand(r * n + 1, generator=g).mul(3).round().div(3).cumsum(0)     # with plateaus
            free = 1 + torch.rand(r * n + 1, generator=g) * 3                                    # may speed up again
            curves = [SPS_PRESETS["jagged_tile16"], SPSProfile.roofline(2.0, 0.1, 2, 4, 1.5),
                      SPSProfile.from_table({r + k: v for k, v in enumerate(falling.tolist())}, "ms_per_step"),
                      SPSProfile.from_table({r + k: v for k, v in enumerate(free.tolist())}, "ms_per_step")]
            l_star = torch.randint(n + 1, (r,), generator=g)
            truth = l_star.tolist()
            q = torch.sigmoid(torch.randn(r, n, generator=g) + 1).cumprod(1)
            for c, prof in enumerate(curves):
                lengths, st = oracle_schedule_prefix_lengths(l_star, n, prof)
                brute = max(step_tokens(ls, truth, prof) for ls in itertools.product(range(n + 1), repeat=r))
                self.assertAlmostEqual(step_tokens(lengths.tolist(), truth, prof), brute, places=12)
                self.assertAlmostEqual(st["tokens_per_ms"], brute, places=12)
                if c < 3:
                    self.assertTrue((lengths <= l_star).all())
                self.assertTrue(((lengths >= 0) & (lengths <= n)).all())
                policies = [[k] * r for k in range(n + 1)]
                policies += [schedule_prefix_lengths(q, prof, early_stop=e)[0].tolist() for e in (True, False)]
                for ls in policies:
                    self.assertLessEqual(step_tokens(ls, truth, prof), st["tokens_per_ms"] + 1e-7)
        with self.assertRaises(ValueError):
            oracle_schedule_prefix_lengths(torch.tensor([3]), 2, curves[0])

    def test_speed_curves_and_truncation(self):
        p = SPSProfile.from_table({4: 100.0, 8: 50.0}, "steps_per_s")              # 10 and 20 ms
        self.assertEqual([round(p.step_ms(b), 9) for b in (1, 4, 6, 8, 12)], [10, 10, 15, 20, 30])
        self.assertEqual(SPSProfile.from_table({2: 0.25}).sps(9), 0.25)
        p = SPS_PRESETS["jagged_tile16"]
        self.assertEqual([round(p.step_ms(b), 9) for b in (1, 16, 17, 32, 33)], [8, 8, 9.02, 9.32, 10.34])
        for bad in ({}, {0: 1.0}, {1: 0.0}):
            with self.assertRaises(ValueError):
                SPSProfile.from_table(bad)
        with self.assertRaises(ValueError):
            p.sps(0)
        parts, padded = truncate_draft_blocks(torch.arange(6).view(2, 3), torch.tensor([0, 2]), pad_id=-7)
        self.assertEqual(([t.tolist() for t in parts], padded.tolist()), ([[], [3, 4]], [[-7] * 3, [3, 4, -7]]))

    # ------------------------------------------------------------------------------------ 6. collect, train, evaluate

    def test_collected_blocks_match_the_full_draft(self):
        for dtype in (torch.float32, torch.bfloat16):
            draft = random_head().to(dtype).requires_grad_(False)
            head = chain.Head(draft.markov_head.markov_w1.weight, draft.markov_head.markov_w2.weight)
            item = response(draft, 0)
            args = [item[k] for k in ("aux", "last", "ids", "mask", "anchors")]
            rec = collect_batch_record(draft, head, *args, tv_chunk=3)
            ids, anchors, n = item["ids"], item["anchors"], draft.block
            h = draft.hidden(item["aux"].to(dtype), ids, anchors)
            self.assertTrue(torch.equal(rec["h"], h.to(torch.bfloat16)))
            base = draft.lm_head(h)
            for b, p in enumerate(anchors.tolist()):                # slot by slot, with the full Markov head
                prev, alive, l_star = ids[p], True, 0
                for i in range(n):
                    logits = base[b, i] + draft.markov_head(prev)
                    self.assertEqual(rec["draft_toks"][b, i].item(), logits.argmax().item())
                    self.assertEqual(rec["prev_rollout"][b, i].item(), prev.item())
                    prev = logits.argmax()
                    inside = p + i < len(ids) and bool(item["mask"][p + i])
                    self.assertEqual(rec["valid"][b, i].item(), inside)
                    if inside:
                        t = draft.lm_head(item["last"][p + i].to(dtype)).float()
                        self.assertEqual(rec["target_y"][b, i].item(), t.argmax().item())
                        for name in ("rollout", "tf"):
                            d = base[b, i].float() + draft.markov_head(rec[f"prev_{name}"][b, i].long()).float()
                            want = 1 - 0.5 * (d.softmax(-1) - t.softmax(-1)).abs().sum()
                            self.assertAlmostEqual(rec[f"tv_cstar_{name}"][b, i].item(), want.item(), delta=1e-3)
                    alive = alive and inside and prev.item() == rec["target_y"][b, i].item()
                    l_star += alive
                    self.assertEqual(rec["z_surv"][b, i].item(), alive)
                self.assertEqual(rec["l_star"][b].item(), l_star)
            whole = collect_batch_record(draft, head, *args, save_hidden=False, tv_chunk=100)
            self.assertNotIn("h", whole)
            for k in whole:
                close = dict(atol=1e-3, rtol=0) if k.startswith("tv") else dict(atol=0, rtol=0)
                torch.testing.assert_close(whole[k], rec[k], **close)

    def test_split_keeps_responses_together(self):
        sample = torch.arange(20).repeat_interleave(7)
        select, calib = train_conf_heads.split_val(sample, 0.5, 1)
        self.assertEqual(sorted(select.tolist() + calib.tolist()), list(range(140)))
        self.assertFalse(set(sample[select].tolist()) & set(sample[calib].tolist()))
        self.assertEqual(len(calib), 70)
        self.assertTrue(torch.equal(calib, train_conf_heads.split_val(sample, 0.5, 1)[1]))
        self.assertEqual([len(x) for x in train_conf_heads.split_val(sample, 1.0, 1)], [140, 140])
        self.assertEqual([len(x) for x in train_conf_heads.split_val(torch.zeros(8), 0.25, 1)], [6, 2])

    def test_end_to_end_offline_pipeline_cpu(self):
        draft = random_head().requires_grad_(False)
        head = chain.Head(draft.markov_head.markov_w1.weight, draft.markov_head.markov_w2.weight)
        with tempfile.TemporaryDirectory() as t, contextlib.redirect_stdout(io.StringIO()):
            t = Path(t)
            total = {}
            for name, seeds in (("train", range(24)), ("val", range(100, 112)), ("test", range(200, 212))):
                meta = collect_from_iter((response(draft, s) for s in seeds), draft, head, t / name, shard_blocks=50)
                total[name] = meta["num_blocks"]
                sizes = [len(torch.load(t / name / s, weights_only=True)["sources"]) for s in meta["shards"]]
                self.assertEqual((sum(sizes), set(sizes[:-1]) <= {50}), (total[name], True))
            _, cache = train_conf_heads.load_cache(t / "train", True)
            once = [collect_batch_record(draft, head, *(r[k] for k in ("aux", "last", "ids", "mask", "anchors")))
                    for r in (response(draft, s) for s in range(24))]
            for k in once[0]:                                       # the shards lose and reorder nothing
                self.assertTrue(torch.equal(cache[k], torch.cat([o[k] for o in once])), k)
            self.assertLess((t / "train" / "shard_0000.pt").stat().st_size, 40_000)     # no hidden whole-batch storage
            with self.assertRaises(FileExistsError):
                collect_from_iter([], draft, head, t / "train")

            runs = dict(dspark_01=["--arch", "dspark"], dspark_tv=["--arch", "dspark", "--dspark-label-mode", "tv_soft"],
                        prune_only=["--arch", "global"],
                        all_pmf=["--arch", "global", "--feat-mode", "prune_h_w1", "--monotone-mode", "pmf",
                                 "--nll-weight", "0.2", "--utility-weight", "0.2"])
            common = ["--train-dir", t / "train", "--val-dir", t / "val", "--epochs", 4, "--batch-size", 64, "--lr", 3e-3,
                      "--device", "cpu"]

            def fit(name, out):
                return train_conf_heads.main([str(a) for a in common + runs[name] + ["--out", t / out]])
            heads = []
            for name in runs:
                res = fit(name, name)
                self.assertEqual(res, json.loads((t / name / "train_metrics.json").read_text()))
                self.assertLess(res["history"][-1]["train_loss"], res["history"][0]["train_loss"], name)
                self.assertEqual(res["blocks"]["val_select"] + res["blocks"]["val_calib"], total["val"])
                raw, cal = (torch.load(t / name / f"best_{k}.pt", weights_only=True) for k in ("raw", "calibrated"))
                self.assertEqual(raw["state"]["temperatures"].tolist(), [1.0] * 4)
                self.assertEqual(cal["state"]["temperatures"].tolist(), res["temperatures"])
                for k, v in raw["state"].items():
                    self.assertTrue(k == "temperatures" or torch.equal(v, cal["state"][k]))
                heads += ["--head", f"{name}={t / name / 'best_calibrated.pt'}", "--head",
                          f"{name}_raw={t / name / 'best_raw.pt'}"]
            again = fit("prune_only", "again")                      # same seed, same head
            self.assertEqual(again["history"], json.loads((t / "prune_only/train_metrics.json").read_text())["history"])
            with self.assertRaises(ValueError):
                train_conf_heads.main([str(a) for a in common + ["--arch", "global", "--nll-weight", "1", "--out", t / "x"]])

            (t / "sps.json").write_text(json.dumps({"measured": {"unit": "ms_per_step", "table": {"1": 5, "8": 5.5, "40": 9}}}))
            report = eval_conf_sched.main(["--eval-dir", str(t / "test"), *heads, "--concurrencies", "1,4,1000",
                                           "--sps-preset", "roofline_default,jagged_tile16", "--sps-json", str(t / "sps.json"),
                                           "--early-stop", "both", "--out-json", str(t / "r.json"), "--out-md", str(t / "r.md")])
            self.assertEqual(report, json.loads((t / "r.json").read_text()))        # written with allow_nan=False
            md = (t / "r.md").read_text(encoding="utf-8")

        def no_none(x):
            self.assertIsNotNone(x)
            for v in x.values() if isinstance(x, dict) else x if isinstance(x, list) else ():
                no_none(v)
        no_none(report)
        self.assertNotIn("nan", md)
        blocks_ = report["blocks"]
        self.assertEqual(blocks_["used"] + blocks_["dropped_incomplete"], total["test"])
        self.assertGreater(blocks_["dropped_incomplete"], 0)
        self.assertEqual(set(report["results"]), {"roofline_default", "jagged_tile16", "measured"})
        self.assertEqual(len(report["heads"]), 8)
        self.assertEqual({s["concurrency"] for s in report["skipped"]}, {1000})
        want = {"fixed_full", "oracle", *(f"fixed_{k}" for k in range(4)), *report["heads"],
                *(f"{h} (no early stop)" for h in report["heads"])}
        for by_r in report["results"].values():
            self.assertEqual(set(by_r), {"1", "4"})
            for by_bucket in by_r.values():
                self.assertEqual(set(by_bucket), {"ALL", "chat", "gsm8k"})
                for res in by_bucket.values():
                    rows = res["policies"]
                    self.assertEqual(set(rows), want)
                    for name, row in rows.items():
                        self.assertIn(name, md)
                        self.assertLessEqual(row["tokens_per_ms"], rows["oracle"]["tokens_per_ms"] + 1e-7)
                        self.assertAlmostEqual(row["tau"], 1 + row["accepted_draft"])
                        self.assertAlmostEqual(row["verified"], row["accepted_draft"] + row["wasted"])
                    self.assertEqual((rows["fixed_full"]["speedup"], rows["fixed_0"]["verified"]), (1.0, 0.0))
                    self.assertGreater(rows["fixed_full"]["accepted_draft"], 0)

    def test_light_heads_end_to_end_offline(self):
        draft = random_head().requires_grad_(False)
        head = chain.Head(draft.markov_head.markov_w1.weight, draft.markov_head.markov_w2.weight)
        with tempfile.TemporaryDirectory() as t, contextlib.redirect_stdout(io.StringIO()):
            t = Path(t)
            for name, seeds in (("train", range(24)), ("val", range(100, 112)), ("test", range(200, 212))):
                # no hidden states anywhere: these heads must not ask for them
                collect_from_iter((response(draft, s) for s in seeds), draft, head, t / name, shard_blocks=50,
                                  save_hidden=False)
            common = ["--train-dir", t / "train", "--val-dir", t / "val", "--epochs", 4, "--batch-size", 64, "--lr", 3e-3,
                      "--device", "cpu"]

            def fit(out, *args):
                return train_conf_heads.main([str(a) for a in [*common, *args, "--out", t / out]])
            runs = dict(mlp=["--arch", "block_mlp"], mlp6=["--arch", "block_mlp", "--feat-slice", 6],
                        small=["--arch", "block_mlp", "--mlp-hidden", 16, "--mlp-layers", 1, "--mlp-dropout", 0.1,
                               "--utility-weight", 0.2],
                        linear=["--arch", "prune_linear"])
            n = CFG["block_size"]
            sizes = dict(mlp=(20 * n + 1) * 128 + 129 * 128 + 129 * n, mlp6=(6 * n + 1) * 128 + 129 * 128 + 129 * n,
                         small=(20 * n + 1) * 16 + 17 * n, linear=21)
            _, data = train_conf_heads.load_cache(t / "train", False)
            seen = data["prune_feats"][data["valid"]].double()
            heads = {}
            for name, args in runs.items():
                res = fit(name, *args)
                self.assertEqual((res["params"], res["gamma"]), (sizes[name], 0.0))
                self.assertLess(res["history"][-1]["train_loss"], res["history"][0]["train_loss"], name)
                heads[name] = t / name / "best_calibrated.pt"
                ckpt = torch.load(heads[name], weights_only=True)
                self.assertEqual(ckpt["state"]["temperatures"].tolist(), res["temperatures"])
                torch.testing.assert_close(ckpt["state"]["prune_mu"], seen.mean(0).float())
            self.assertEqual(torch.load(heads["mlp6"], weights_only=True)["config"]["feat_slice"], 6)
            for bad in (["--arch", "dspark", "--feat-slice", 6], ["--arch", "global", "--feat-slice", 6],
                        ["--arch", "block_mlp", "--feat-slice", 21], ["--arch", "block_mlp", "--nll-weight", 0.1],
                        ["--arch", "prune_linear", "--nll-weight", 0.1, "--monotone-mode", "pmf"]):
                with self.assertRaisesRegex(ValueError, "feat.slice|nll-weight", msg=str(bad)):
                    fit("bad", *bad)

            profiles = {"roofline_default": SPS_PRESETS["roofline_default"]}
            report = eval_conf_sched.evaluate(t / "test", heads, [1, 4], profiles, device="cpu")
            self.assertEqual({k: h["arch"] for k, h in report["heads"].items()},
                             dict(mlp="block_mlp", mlp6="block_mlp", small="block_mlp", linear="prune_linear"))
            for by_bucket in report["results"]["roofline_default"].values():
                rows = by_bucket["ALL"]["policies"]
                self.assertLessEqual(set(heads), set(rows))
                for row in rows.values():
                    self.assertLessEqual(row["tokens_per_ms"], rows["oracle"]["tokens_per_ms"] + 1e-7)

            # another draft's width does not matter to them, another block size or feature count does
            meta = torch.load(t / "test" / "meta.pt", weights_only=True)
            torch.save({**meta, "hidden_size": 999, "markov_rank": 999}, t / "test" / "meta.pt")
            again = eval_conf_sched.evaluate(t / "test", heads, [1, 4], profiles, device="cpu")
            self.assertEqual(again["results"], report["results"])
            for cls in (PruneLinearHead, PruneBlockMLPHead):
                for shape in ((n + 1, 20), (n, 19)):
                    torch.save(cls(*shape).to_ckpt_dict(), t / "other.pt")
                    with self.assertRaisesRegex(ValueError, "another draft"):
                        eval_conf_sched.evaluate(t / "test", {"other": t / "other.pt"}, [1], profiles, device="cpu")
            torch.save(GlobalSurvivalHead(n, hidden_size=CFG["hidden_size"], markov_rank=CFG["markov_rank"]).to_ckpt_dict(),
                       t / "other.pt")
            with self.assertRaisesRegex(ValueError, "another draft"):       # as before for the global head
                eval_conf_sched.evaluate(t / "test", {"other": t / "other.pt"}, [1], profiles, device="cpu")

    def test_review_fixes_streaming_clamp_profiles_and_top16(self):
        # P1-1: explicit top16 matches default features_from_walk bit-for-bit
        draft = random_head()
        head = chain.Head(draft.markov_head.markov_w1.weight, draft.markov_head.markov_w2.weight)
        g = torch.Generator().manual_seed(7)
        base = torch.randn(4, CFG["block_size"], CFG["vocab_size"], generator=g)
        anchor = torch.randint(0, CFG["vocab_size"], (4,), generator=g)
        toks, kind, feats = chain.walk_with_features(head, base, anchor)
        self.assertTrue(torch.equal(feats, chain.features_from_walk(head, base, anchor, toks, kind)))

        # P1-2: overconfident false positive at eta=20 still receives finite non-zero negative gradient
        eta = torch.tensor([[20.0, 20.0]], requires_grad=True)
        log_q = torch.nn.functional.logsigmoid(eta).cumsum(-1)
        z = torch.tensor([[False, False]])
        valid = torch.tensor([[True, True]])
        loss, _ = global_survival_loss(dict(log_survival=log_q), z, valid)
        loss.backward()
        self.assertTrue(torch.isfinite(eta.grad).all())
        self.assertGreater(eta.grad[0, 0].item(), 0.1)

        # P2: single-curve JSON with "unit" + preset whitespace + tile_size validation
        from scripts.eval_conf_sched import load_profiles
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp) / "one.json"
            tpath.write_text(json.dumps({"unit": "ms_per_step", "table": {"1": 5.0, "8": 10.0}}))
            profs = load_profiles(" roofline_default , jagged_tile16 ", tpath)
            self.assertEqual(set(profs), {"roofline_default", "jagged_tile16", "one"})
            self.assertAlmostEqual(profs["one"].step_ms(8), 10.0)
        with self.assertRaises(ValueError):
            SPSProfile.roofline(tile_size=0)

        # P0-1 & P2: streaming shard training + streaming eval + argument fail-fast checks
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for split, seeds in (("train", range(6)), ("val", range(6, 10))):
                collect_from_iter((response(draft, s) for s in seeds), draft, head, tmp / split, shard_blocks=10)
            from scripts import train_conf_heads as tch
            with self.assertRaises(ValueError):
                tch.main(["--arch", "dspark", "--train-dir", str(tmp / "train"), "--val-dir", str(tmp / "val"),
                          "--out", str(tmp / "bad1"), "--utility-weight", "0.5", "--device", "cpu"])
            with self.assertRaises(ValueError):
                tch.main(["--arch", "dspark", "--train-dir", str(tmp / "train"), "--val-dir", str(tmp / "val"),
                          "--out", str(tmp / "bad2"), "--dspark-label-mode", "greedy_01", "--dspark-slot-mask", "valid",
                          "--dspark-prev", "tf", "--device", "cpu"])
            # Force streaming path (max-ram-gb = 1e-9) for both dspark and global(prune_h_w1)
            r_ds = tch.main(["--arch", "dspark", "--train-dir", str(tmp / "train"), "--val-dir", str(tmp / "val"),
                             "--out", str(tmp / "s_ds"), "--epochs", "2", "--batch-size", "8",
                             "--max-ram-gb", "1e-9", "--device", "cpu"])
            r_gl = tch.main(["--arch", "global", "--feat-mode", "prune_h_w1", "--train-dir", str(tmp / "train"),
                             "--val-dir", str(tmp / "val"), "--out", str(tmp / "s_gl"), "--epochs", "2",
                             "--batch-size", "8", "--max-ram-gb", "1e-9", "--device", "cpu"])
            self.assertEqual(len(r_ds["history"]), 2)
            self.assertEqual(len(r_gl["history"]), 2)
            # Streaming predict_survival_from_dir matches in-memory predict_survival bit-for-bit on permuted idx
            val_meta, val_data = tch.load_cache(tmp / "val", True)
            ckpt = torch.load(tmp / "s_gl" / "best_calibrated.pt", map_location="cpu", weights_only=True)
            model = tch.HEADS[ckpt["arch"]].from_ckpt_dict(ckpt, "cpu")
            perm = torch.randperm(val_meta["num_blocks"], generator=torch.Generator().manual_seed(3))[:25]
            q_mem = tch.predict_survival(model, val_meta, val_data, perm, "cpu")
            q_str = tch.predict_survival_from_dir(model, val_meta, tmp / "val", perm, "cpu")
            self.assertTrue(torch.allclose(q_mem, q_str, atol=0.0, rtol=0.0))
            # Streaming evaluate matches in-memory evaluate
            from scripts.eval_conf_sched import evaluate as eval_fn
            heads = {"ds": tmp / "s_ds" / "best_calibrated.pt", "gl": tmp / "s_gl" / "best_calibrated.pt"}
            profs = {"roofline_default": SPS_PRESETS["roofline_default"]}
            rep_mem = eval_fn(tmp / "val", heads, [1, 4], profs, device="cpu", max_ram_gb=100.0)
            rep_str = eval_fn(tmp / "val", heads, [1, 4], profs, device="cpu", max_ram_gb=1e-9)
            self.assertEqual(rep_mem["results"], rep_str["results"])
            self.assertIn("speedup_pooled", rep_str["results"]["roofline_default"]["4"]["ALL"]["policies"]["gl"])


def response(draft, seed):
    """A made-up response whose target agrees with the draft at most slots, so that blocks survive for a while."""
    g = torch.Generator().manual_seed(seed)
    t = 40
    ids = torch.randint(0, CFG["vocab_size"], (t,), generator=g)
    mask = torch.zeros(t, dtype=torch.bool)
    mask[3:t - 1] = True
    anchors = torch.arange(3, t - 1, 3)
    dtype = draft.lm_head.weight.dtype
    aux = torch.randn(t, len(CFG["target_layer_ids"]) * CFG["hidden_size"], generator=g)
    # the target's logits at p+i are those that make the drafted token win, unless a coin says otherwise
    base = draft.lm_head(draft.hidden(aux.to(dtype), ids, anchors)).float()
    toks, _ = draft.chain(base, ids[anchors])
    last = torch.randn(t, CFG["hidden_size"], generator=g)
    w = draft.lm_head.weight.float()
    for b, p in enumerate(anchors.tolist()):
        for i in range(3):                                          # blocks overlap by one slot
            if p + i < t and torch.rand(1, generator=g) < 0.85:
                last[p + i] = 4 * w[toks[b, i]] / w[toks[b, i]].norm()
    return dict(aux=aux, last=last, ids=ids, mask=mask, anchors=anchors, source="gsm8k" if seed % 2 else "chat")


if __name__ == "__main__":
    unittest.main()
