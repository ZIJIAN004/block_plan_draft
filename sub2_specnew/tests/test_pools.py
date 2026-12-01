"""Unit tests for the pool and fitting helpers (torch on CPU; no model, no data).

    python -m unittest discover -s tests
"""

import json
import tempfile
import unittest
from pathlib import Path

import torch

from spn.data import group_of, load_calib, load_eval
from spn.linear import Ridge, spherical_kmeans
from spn.pools import (Tally, context_mask, coverage, first_occurrence, interleave, merge_sources,
                       ortho_residual, topk_ids)


def ranked(rows):
    ids = torch.tensor(rows)
    return ids, torch.ones_like(ids, dtype=torch.bool)


class MergeTest(unittest.TestCase):
    def test_first_occurrence(self):
        got = first_occurrence(torch.tensor([[3, 1, 3, 2, 1]]))
        self.assertEqual(got.tolist(), [[True, True, False, True, False]])

    def test_quota_excludes_known_token_and_duplicates(self):
        a = ranked([[5, 1, 2, 3]])
        b = ranked([[1, 6, 7, 8]])
        pool = merge_sources([(*a, 2), (*b, 2)], k=4, exclude=torch.tensor([5]), vocab_size=10)
        # a gives 1, 2 (5 excluded); b skips 1 and gives 6, 7
        self.assertEqual(pool[0].nonzero().flatten().tolist(), [1, 2, 6, 7])

    def test_fill_when_a_source_runs_short(self):
        ids, valid = torch.tensor([[1, 2, 0, 0]]), torch.tensor([[True, True, False, False]])
        b = ranked([[4, 5, 6, 7]])
        pool = merge_sources([(ids, valid, 3), (*b, 1)], k=4, exclude=torch.tensor([9]), vocab_size=10)
        self.assertEqual(pool[0].nonzero().flatten().tolist(), [1, 2, 4, 5])

    def test_rows_are_independent(self):
        a = ranked([[1, 2, 3], [3, 2, 1]])
        pool = merge_sources([(*a, 2)], k=2, exclude=torch.tensor([2, 0]), vocab_size=5)
        self.assertEqual(pool.long().tolist(), [[0, 1, 0, 1, 0], [0, 0, 1, 1, 0]])

    def test_topk_with_mask_marks_invalid(self):
        scores = torch.tensor([[0.1, 0.9, 0.5, 0.3]])
        ids, valid = topk_ids(scores, 3, torch.tensor([True, False, True, False]))
        self.assertEqual(ids[0, :2].tolist(), [2, 0])
        self.assertEqual(valid.tolist(), [[True, True, False]])

    def test_interleave(self):
        ids, valid = interleave(ranked([[1, 2]]), ranked([[3, 4]]))
        self.assertEqual(ids.tolist(), [[1, 3, 2, 4]])
        self.assertTrue(valid.all())


class CoverageTest(unittest.TestCase):
    def test_chain_breaks_at_first_miss(self):
        pool = torch.zeros(2, 10, dtype=torch.bool)
        pool[0, [1, 2, 4]] = True
        pool[1, [2, 3, 4]] = True
        hit, chain = coverage(pool, torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4]]))
        self.assertEqual(hit.long().tolist(), [[1, 1, 0, 1], [0, 1, 1, 1]])
        self.assertEqual(chain.long().tolist(), [[1, 1, 0, 0], [0, 0, 0, 0]])

    def test_tally_summary(self):
        t = Tally(steps=2)
        t.add(("arena_en", "final"), torch.tensor([[1, 1], [1, 0]]).bool(), torch.tensor([[1, 1], [1, 0]]).bool())
        t.add(("mgsm_en", "final"), torch.tensor([[0, 1]]).bool(), torch.tensor([[0, 0]]).bool())
        s = t.summary(group_of)
        self.assertEqual(s["all"]["final"]["n"], 3)
        self.assertAlmostEqual(s["arena"]["final"]["tau"], 1 + 1.0 + 0.5)
        self.assertAlmostEqual(s["all"]["final"]["recall"][1], 2 / 3)
        self.assertAlmostEqual(s["mgsm_en"]["final"]["tau"], 1.0)

    def test_context_mask_grows_with_position(self):
        m = context_mask(torch.tensor([0, 1]), torch.tensor([3, 1, 4]), n_pos=3, vocab_size=6)
        self.assertEqual(m.long().tolist(), [[1, 1, 0, 1, 0, 0], [1, 1, 0, 1, 0, 0], [1, 1, 0, 1, 1, 0]])


class OrthoTest(unittest.TestCase):
    def test_residual_is_orthogonal_to_selected_directions(self):
        g = torch.Generator().manual_seed(0)
        q = torch.randn(4, 16, generator=g)
        basis = torch.randn(4, 3, 16, generator=g)
        mask = torch.tensor([[True, True, False]] * 4)
        r = ortho_residual(q, basis, mask)
        self.assertLess((r[:, None] * basis[:, :2]).sum(-1).abs().max().item(), 1e-4)
        # the unselected direction is not removed
        self.assertGreater((r * basis[:, 2]).sum(-1).abs().max().item(), 1e-3)

    def test_parallel_directions_are_skipped(self):
        q = torch.tensor([[1.0, 2.0, 0.0]])
        basis = torch.tensor([[[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]])
        r = ortho_residual(q, basis, torch.tensor([[True, True]]))
        self.assertTrue(torch.allclose(r, torch.tensor([[0.0, 2.0, 0.0]]), atol=1e-6))


class FitTest(unittest.TestCase):
    def test_ridge_recovers_linear_map(self):
        g = torch.Generator().manual_seed(0)
        w, b = torch.randn(6, 3, generator=g), torch.randn(3, generator=g)
        ridge = Ridge(6, 3, "cpu")
        for _ in range(4):
            x = torch.randn(100, 6, generator=g)
            ridge.add(x, x @ w + b)
        ridge.solve(1e-8)
        x = torch.randn(5, 6, generator=g)
        self.assertTrue(torch.allclose(ridge.predict(x), x @ w + b, atol=1e-3))
        self.assertEqual(ridge.n, 400)

    def test_kmeans_separates_clear_clusters(self):
        g = torch.Generator().manual_seed(0)
        centers = torch.eye(4) * 10
        x = torch.cat([c + 0.1 * torch.randn(20, 4, generator=g) for c in centers])
        assign, cent = spherical_kmeans(x, 4, iters=10, seed=1, chunk=7)
        groups = [set(assign[i * 20:(i + 1) * 20].tolist()) for i in range(4)]
        self.assertTrue(all(len(s) == 1 for s in groups))
        self.assertEqual(len(set.union(*groups)), 4)
        self.assertTrue(torch.allclose(cent.norm(dim=1), torch.ones(4), atol=1e-5))


class DataTest(unittest.TestCase):
    def test_load_eval_and_calib(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "eval").mkdir()
            for name in ("arena_en", "mgsm_zh", "wmt_en-zh"):
                rows = [{"id": f"{name}:{i}", "lang": "en", "messages": [{"role": "user", "content": "x"}]}
                        for i in range(5)]
                (root / "eval" / f"{name}.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
            val = [{"id": f"v{i}", "lang": lang, "messages": []} for lang in ("zh", "en") for i in range(3)]
            (root / "val.jsonl").write_text("\n".join(json.dumps(r) for r in val))

            got = load_eval(root, ["arena", "wmt"], 2)
            self.assertEqual([r["set"] for r in got], ["arena_en"] * 2 + ["wmt_en-zh"] * 2)
            self.assertEqual(len(load_eval(root, None, 5)), 15)
            calib = load_calib(root, "val", 3)
            self.assertEqual([r["lang"] for r in calib], ["en", "zh", "en"])
        self.assertEqual([group_of(s) for s in ("arena_en", "mgsm_zh", "wmt_en-zh")], ["arena", "mgsm", "wmt"])


if __name__ == "__main__":
    unittest.main()
