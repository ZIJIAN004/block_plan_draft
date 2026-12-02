import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from bpd.probe.collect import accepted, rank_of, slot_stats
from bpd.probe.dspark import DSparkDraft

CFG = dict(block_size=4, mask_token_id=7, target_layer_ids=[1, 2], hidden_size=16, vocab_size=32,
           intermediate_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
           head_dim=4, rms_norm_eps=1e-6, rope_parameters={"rope_theta": 10000.0}, markov_rank=8)


def tiny():
    torch.manual_seed(0)
    m = DSparkDraft(CFG).eval()
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.5)
    return m


class ProbeTest(unittest.TestCase):
    def test_blocks_are_independent(self):
        m = tiny()
        aux, ids = torch.randn(20, 32), torch.randint(0, 32, (20,))
        anchors = torch.tensor([5, 9, 14])
        together = m.base_logits(aux, ids, anchors)
        for k, a in enumerate(anchors):
            alone = m.base_logits(aux, ids, a[None])
            torch.testing.assert_close(together[k], alone[0], atol=1e-4, rtol=1e-4)

    def test_context_stops_before_anchor(self):
        m = tiny()
        aux, ids = torch.randn(20, 32), torch.randint(0, 32, (20,))
        a = torch.tensor([9])
        before = m.base_logits(aux, ids, a)
        aux2 = aux.clone()
        aux2[9:] += 5.0                      # features at and after the anchor must not matter
        torch.testing.assert_close(before, m.base_logits(aux2, ids, a))

    def test_gates(self):
        m = tiny()
        base, prev = torch.randn(3, 4, 32), torch.randint(0, 32, (3,))
        full, _ = m.chain(base, prev)
        torch.testing.assert_close(full, m.chain(base, prev, gate=torch.ones(3, 4, dtype=torch.bool))[0])
        torch.testing.assert_close(base.argmax(-1), m.chain(base, prev, gate=torch.zeros(3, 4, dtype=torch.bool))[0])

    def test_stats(self):
        lg = torch.tensor([[0.0, 3.0, 1.0, 2.0]])
        self.assertEqual(rank_of(lg, torch.tensor([1])).item(), 0)
        self.assertEqual(rank_of(lg, torch.tensor([0])).item(), 3)
        self.assertEqual(accepted(torch.tensor([[1, 2, 3, 4]]), torch.tensor([[1, 2, 0, 4]])).item(), 2)
        st = slot_stats(lg, lg.flip(-1), torch.tensor([3]))
        self.assertEqual(st["b_top"].item(), 1)
        self.assertEqual(st["f_top"].item(), 2)
        self.assertEqual(st["b_rank_f"].item(), 2)

    def test_report_runs(self):
        rng = np.random.default_rng(0)
        b, n, v = 50, 4, 32
        y = rng.integers(0, v, (b, n))
        cols = dict(y=y, b_top=np.where(rng.random((b, n)) < .7, y, 0), f_top=np.where(rng.random((b, n)) < .8, y, 1),
                    rec=rng.integers(0, 2, b), pos=rng.integers(0, 99, b),
                    acc=rng.integers(0, n + 1, (b, 3)), n_gated=rng.integers(0, n + 1, (b, 3)))
        for k in ("b_p1", "b_p2", "f_p1", "f_p2", "b_ent", "b_p_f", "f_p_b"):
            cols[k] = rng.random((b, n)).astype(np.float16)
        for k in ("b_rank_y", "f_rank_y", "b_rank_f"):
            cols[k] = rng.integers(0, 300, (b, n))
        with tempfile.TemporaryDirectory() as t:
            run = Path(t) / "r.npz"
            np.savez(run, **cols)
            run.with_suffix(".json").write_text(json.dumps(dict(block=n, gates=[0, .5, 2], dropped_inconsistent=0, records=[
                dict(lang="en", task="chat"), dict(lang="zh", task="math")])))
            out = subprocess.run([sys.executable, "-m", "bpd.probe.report", str(run)], capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn("## 4.", out.stdout)


if __name__ == "__main__":
    unittest.main()
