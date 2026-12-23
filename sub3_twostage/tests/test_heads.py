"""CPU tests of the sequential heads (no model weights needed).

    PYTHONPATH=. python -m unittest tests.test_heads
"""

import unittest

import torch

from tsd.heads import HEADS, SeqHead

B, N, H, V, R = 5, 4, 16, 32, 8


def make(kind):
    torch.manual_seed(0)
    head = SeqHead(V, H, R, kind)
    torch.nn.init.normal_(head.markov.markov_w2.weight, std=1.0)
    torch.nn.init.normal_(head.markov.markov_w1.weight, std=1.0)
    return head, torch.randn(B, N, V), torch.randn(B, N, H), torch.randint(0, V, (B, N))


class HeadsTest(unittest.TestCase):
    def test_starts_as_noop_and_learns(self):
        for kind in HEADS:
            head = SeqHead(V, H, R, kind)
            _, _, h, prev = make(kind)
            out = head(prev, h)
            self.assertEqual(out.shape, (B, N, V))
            self.assertEqual(out.abs().max().item(), 0.0)
            opt = torch.optim.SGD(head.parameters(), lr=0.5)
            for _ in range(2):                  # W2 moves first, then everything behind it
                opt.zero_grad()
                torch.nn.functional.cross_entropy(head(prev, h).reshape(-1, V), prev.roll(1, 1).reshape(-1)).backward()
                opt.step()
            for name, p in head.named_parameters():
                self.assertGreater(p.grad.abs().sum().item(), 0.0, f"{kind} {name}")

    def test_chain_matches_teacher_forcing_on_its_own_tokens(self):
        for kind in HEADS:
            head, base, h, prev = make(kind)
            toks = head.chain(base, prev[:, 0], h)
            fed = torch.cat([prev[:, :1], toks[:, :-1]], 1)
            self.assertTrue(torch.equal((base + head(fed, h)).argmax(-1), toks), kind)

    def test_what_each_head_sees(self):
        """Change the token fed at slot 0 / the hidden state of slot 2 and see which slots move."""
        moved_tok = {"vanilla": [1, 0, 0, 0], "ctx": [1, 0, 0, 0], "rnn": [1, 1, 1, 1]}
        moved_h = {"vanilla": [0, 0, 0, 0], "ctx": [0, 0, 1, 0], "rnn": [0, 0, 1, 1]}
        for kind in HEADS:
            head, _, h, prev = make(kind)
            out = head(prev, h)
            p2, h2 = prev.clone(), h.clone()
            p2[:, 0] = (p2[:, 0] + 1) % V
            h2[:, 2] = -h2[:, 2]
            for other, want in ((head(p2, h), moved_tok[kind]), (head(prev, h2), moved_h[kind])):
                got = [int((other[:, i] - out[:, i]).abs().max().item() > 1e-6) for i in range(N)]
                self.assertEqual(got, want, kind)


if __name__ == "__main__":
    unittest.main()
