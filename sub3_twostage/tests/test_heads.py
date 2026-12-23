"""CPU tests of the sequential heads (no model weights needed).

    PYTHONPATH=. python -m unittest tests.test_heads
"""

import unittest

import torch

from tsd.heads import HEADS, SeqHead, unit_rms

B, N, H, V, R = 5, 4, 16, 32, 8


def make(kind, trained=True):
    """A head with random W1 and W2; ``trained``: the added branch has left its zero start."""
    torch.manual_seed(0)
    head = SeqHead(V, H, R, kind)
    torch.nn.init.normal_(head.markov.markov_w2.weight, std=1.0)
    torch.nn.init.normal_(head.markov.markov_w1.weight, std=1.0)
    if trained and kind != "vanilla":
        torch.nn.init.normal_(head.up.weight, std=1.0)
    return head, torch.randn(B, N, V), torch.randn(B, N, H), torch.randint(0, V, (B, N))


class HeadsTest(unittest.TestCase):
    def test_starts_as_the_markov_head_and_learns(self):
        for kind in HEADS:
            head, base, h, prev = make(kind, trained=False)
            self.assertTrue(torch.equal(head(prev, h), head.markov(prev)), kind)
            opt = torch.optim.SGD(head.parameters(), lr=0.5)
            for _ in range(2):                  # U moves first, then everything behind it
                opt.zero_grad()
                torch.nn.functional.cross_entropy(head(prev, h).reshape(-1, V), prev.roll(1, 1).reshape(-1)).backward()
                opt.step()
            for name, p in head.named_parameters():
                self.assertGreater(p.grad.abs().sum().item(), 0.0, f"{kind} {name}")

    def test_inputs_are_balanced_at_the_start(self):
        """Real widths, W1 as small as at its own initialisation: token and hidden state weigh the same."""
        torch.manual_seed(0)
        prev, h = torch.randint(0, 500, (400,)), torch.randn(400, 2560) * 7
        for kind in ("ctx", "rnn"):
            head = SeqHead(500, 2560, 64, kind)
            torch.nn.init.normal_(head.markov.markov_w1.weight, std=0.02)
            head.set_token_scale(prev)
            e, w = head.markov.markov_w1(prev) * head.token_scale, head.mix.weight
            token, hidden = (e @ w[:, :64].T).std().item(), (unit_rms(h) @ w[:, 64:64 + 2560].T).std().item()
            self.assertAlmostEqual(token / hidden, 1.0, delta=0.15, msg=kind)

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
