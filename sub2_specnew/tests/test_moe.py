"""Unit tests for spn.moe_stats (torch on CPU).

    python -m unittest tests.test_moe
"""

import unittest

import torch

from spn.moe_stats import (frequency_recall, lookahead_hits, random_union, to_onehot, uniform_union, window_mean,
                           window_union)


class MoEStatsTest(unittest.TestCase):
    def setUp(self):
        # 1 layer, 4 positions, top-2 of 6 experts
        self.ids = torch.tensor([[[0, 1], [1, 2], [0, 1], [4, 5]]])
        self.oh = to_onehot(self.ids, 6)

    def test_window_union(self):
        self.assertEqual(window_union(self.oh, 1).tolist(), [[2, 2, 2, 2]])
        self.assertEqual(window_union(self.oh, 2).tolist(), [[3, 3, 4]])
        self.assertEqual(window_union(self.oh, 4).tolist(), [[5]])

    def test_random_union_full_set(self):
        g = torch.Generator().manual_seed(0)
        self.assertEqual(random_union(self.oh, 4, 3, g).tolist(), [[5, 5, 5]])

    def test_uniform_union(self):
        self.assertAlmostEqual(uniform_union(64, 8, 1), 8.0)
        self.assertAlmostEqual(uniform_union(64, 8, 2), 64 * (1 - (56 / 64) ** 2))

    def test_window_mean(self):
        self.assertEqual(window_mean(torch.tensor([1.0, 3.0, 5.0]), 2).tolist(), [2.0, 4.0])

    def test_lookahead(self):
        logits = torch.zeros(1, 4, 6)
        logits[0, 0, [1, 2]] = 1.0          # position 0 predicts {1, 2}; position 1 uses {1, 2}
        logits[0, 1, [3, 4]] = 1.0          # position 1 predicts {3, 4}; position 2 uses {0, 1}
        logits[0, 2, [4, 5]] = 1.0          # position 2 predicts {4, 5}; position 3 uses {4, 5}
        h, n = lookahead_hits(logits, self.oh, 2, 1)
        self.assertEqual((h, n), (4, 6))
        self.assertEqual(lookahead_hits(logits, self.oh, 2, 9), (0, 0))

    def test_frequency_recall(self):
        counts = torch.tensor([[5.0, 3.0, 2.0, 0.0]])
        self.assertAlmostEqual(frequency_recall(counts, 1), 0.5)
        self.assertAlmostEqual(frequency_recall(counts, 2), 0.8)


if __name__ == "__main__":
    unittest.main()
