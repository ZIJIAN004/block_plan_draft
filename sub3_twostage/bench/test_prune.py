"""CPU tests: python -m pytest bench/test_prune.py -q (the last ones need vLLM 0.34 installed)."""
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from bench.prune import chain  # noqa: E402

N, V, R = 7, 300, 16


def world(seed, dtype=torch.bfloat16, scale=1.0, gate=None, rows=6):
    g = torch.Generator().manual_seed(seed)
    w1, w2 = (torch.randn(n, R, generator=g).mul(scale).to(dtype) for n in (V, V))
    d2t = torch.randperm(V, generator=g)  # not the identity: a mix-up of draft and target ids must show
    head = chain.Head(w1, w2, lambda prev: (w1[prev].float() @ w2.float().T).to(dtype), lambda t: d2t[t], gate=gate)
    base = (torch.randn(rows, N, V, generator=g) * 3).to(dtype)
    return head, base, torch.randint(V, (rows,), generator=g)


def draft(head, base, prev0):
    d = chain.Draft.buffers(len(base), N, V, base.dtype, "cpu")
    chain.first_pass(head, d, base, prev0)
    guesses = d.toks.clone()
    return d, guesses, chain.repair(head, d)


def full_walk(head, base, prev0):
    prev, out = prev0, []
    for k in range(N):
        t = (base[:, k] + head.bias(prev)).argmax(-1)
        out.append(t)
        prev = head.to_target(t)
    return torch.stack(out, 1)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("scale", [0.0, 0.1, 0.4, 1.5])
def test_bound_equals_full_head(dtype, scale):
    rates = []
    for seed in range(8):
        head, base, prev0 = world(seed, dtype, scale)
        d, guesses, (rows, _, _) = draft(head, base, prev0)
        assert torch.equal(d.toks, full_walk(head, base, prev0))
        c = dict(zip(chain.COUNTERS, chain.count(head, d, guesses, audit=True).tolist()))
        assert c["certified"] + c["open"] == c["slots"] == 6 * N and c["closed"] == 0
        assert c["audit_certified_wrong"] == 0 and rows >= c["open"]
        rates.append(c["certified"] / c["slots"])
    rate = sum(rates) / len(rates)
    assert {0.0: rate == 1, 0.1: rate > .9, 0.4: .1 < rate < .9, 1.5: rate < .1}[scale], rate  # both paths are exercised


def test_ties_take_the_lowest_id():
    head, base, prev0 = world(0, scale=0.1)
    base = base.round()  # many equal logits
    assert torch.equal(draft(head, base, prev0)[0].toks, full_walk(head, base, prev0))


def test_winner_need_not_be_the_backbone_top1():
    head, base, prev0 = world(1, torch.float32, 0.0, rows=1)
    head.w2.zero_()
    head.w2[7, 0], head.w1[:, 0] = 2.0, 1.0
    head.__post_init__()
    base.fill_(0.0)
    base[..., 3], base[..., 7] = 10.0, 9.0
    d, _, (rows, _, _) = draft(head, base, prev0)
    assert (d.toks == 7).all() and d.certified.all() and rows == 0


class FakeGate:
    """Opens by a feature that depends on the previous token and on the survival estimate."""

    def opens(self, f, k):
        return f[:, 4] + f[:, 10] + 0.1 * k > 0.8


@pytest.mark.parametrize("scale", [0.1, 0.4, 1.0])
def test_gate_equals_slot_by_slot_walk(scale):
    for seed in range(8):
        head, base, prev0 = world(seed, scale=scale, gate=FakeGate())
        d, _, _ = draft(head, base, prev0)
        ref = chain.Draft.buffers(len(base), N, V, base.dtype, "cpu")
        chain.first_pass(head, ref, base, prev0)  # fills the statistics; the walk below overwrites the decisions
        for k in range(N):
            prev = prev0 if k == 0 else head.to_target(ref.toks[:, k - 1])
            tok, cert, closed, opens, surv = chain._slot(head, ref, k, prev)
            full = (base[:, k] + head.bias(prev)).argmax(-1)
            ref.toks[:, k] = torch.where(opens, full, tok)
            ref.surv[:, k + 1] = surv
            assert torch.equal(torch.where(closed, base[:, k].argmax(-1), ref.toks[:, k]), ref.toks[:, k])
            assert torch.equal(opens, d.open[:, k]) and torch.equal(closed, d.closed[:, k])
        assert torch.equal(d.toks, ref.toks)


def test_gate_matches_micro_gate():
    net = torch.nn.Sequential(torch.nn.LayerNorm(11 + N), torch.nn.Linear(11 + N, 32), torch.nn.SiLU(),
                              torch.nn.Linear(32, 1))
    ckpt = {"state": {f"net.{k}": v for k, v in net.state_dict().items()}, "mu": torch.randn(11), "sd": torch.rand(11)}
    f = torch.randn(9, 11)
    x = torch.cat([(f - ckpt["mu"]) / ckpt["sd"].clamp_min(1e-6), torch.eye(N)[4].expand(9, N)], -1)
    assert torch.equal(chain.Gate(ckpt, N, "cpu").opens(f, 4), net(x).squeeze(-1) > 0)
    with pytest.raises(ValueError):
        chain.Gate(ckpt, 15, "cpu")


def test_gate_path_equals_whitebox_walk():
    """Same decisions as the offline tsg_walk the gates were judged with, wherever the wider certificate changes nothing."""
    from tsd import whitebox as wb
    torch.manual_seed(0)
    gate, mu, sd = wb.MicroGate(11 + N), torch.zeros(11), torch.ones(11)
    head, base, prev0 = world(3, torch.float32, 0.3, rows=64)
    head.to_target = lambda t: t
    head.gate = chain.Gate({"state": gate.state_dict(), "mu": mu, "sd": sd}, N, "cpu")
    d, _, _ = draft(head, base, prev0)
    mh = SimpleNamespace(markov_w1=SimpleNamespace(weight=head.w1), markov_w2=SimpleNamespace(weight=head.w2))
    call = type("H", (), {"__call__": lambda self, t: head.w1[t] @ head.w2.T, **vars(mh)})()
    ref = wb.tsg_walk(wb.WhiteBoxGate(gate, mu, sd, N, "cpu"), call, wb.compute_mumax(call), base, prev0,
                      torch.ones(64, N, dtype=torch.bool), torch.zeros(64, N, dtype=torch.long))
    assert (~ref["feas"] <= d.certified).all()  # whitebox's certificate is a subset
    same = ((~ref["feas"] == d.certified).long().cumprod(1)).bool()
    assert same.sum() > 100 and torch.equal(ref["toks"][same], d.toks[same])


def speculator(mode, seed, monkeypatch, tmp_path):
    """vLLM's own DSparkSpeculator methods on a CPU stand-in for the engine; the parent propose runs the draft step."""
    sp = pytest.importorskip("vllm.v1.worker.gpu.spec_decode.dspark.speculator")
    from bench.prune import hook
    head, base, prev0 = world(seed, scale=0.3)
    base[:, :, :20] += 6
    monkeypatch.setenv("MARKOV_GATE_STATS", str(tmp_path / "s.jsonl"))
    monkeypatch.setenv("MARKOV_GATE_AUDIT", "1")

    class Parent:
        _markov_step, _sample_logits, _sample_markov_chain = (
            getattr(sp.DSparkSpeculator, n) for n in ("_markov_step", "_sample_logits", "_sample_markov_chain"))
        _maybe_predict_acceptance = lambda self, *a: None  # noqa: E731

        def load_model(self, target):
            pass

        def _sample_sequential(self, num_reqs, hidden):
            sp.DSparkSpeculator._sample_sequential(self, num_reqs, hidden)

        def propose(self, input_batch, num_speculative_tokens=None, dummy_run=False):
            self._sample_sequential(input_batch.num_reqs, self.hidden)
            return self.draft_tokens[:input_batch.num_reqs]

    model = SimpleNamespace(
        model=SimpleNamespace(markov_head=SimpleNamespace(markov_w1=SimpleNamespace(weight=head.w1),
                                                          markov_w2=SimpleNamespace(weight=head.w2))),
        config=SimpleNamespace(draft_vocab_size=V), logits_processor=SimpleNamespace(scale=1.0),
        map_draft_to_target=head.to_target, markov_embed=lambda t: head.w1[t],
        markov_bias=lambda u: (u.float() @ head.w2.float().T).to(u.dtype),
        compute_draft_logits=lambda h: base.flatten(0, 1)[h[:, 0]])
    s = Parent()
    s.__dict__.update(
        model=model, draft_logits=None, enable_adaptive_verification=False, _draft_topk=None, use_confidence_head=False,
        _sharded_sequential_comm=None, _fuse_markov_bias=False, num_speculative_steps=N, max_num_reqs=6, device="cpu",
        _step_cols=torch.arange(N), hidden=torch.arange(6 * N).unsqueeze(-1), sample_indices=torch.arange(6 * N),
        sample_idx_mapping=torch.zeros(6 * N, dtype=torch.long), sample_pos=torch.zeros(6 * N, dtype=torch.long),
        input_buffers=SimpleNamespace(input_ids=prev0), _anchor_idx=torch.arange(6),
        draft_tokens=torch.zeros(6, N, dtype=torch.long))
    if mode:
        hook.patch(Parent, mode)
    s.load_model(None)
    return s, head, base


@pytest.mark.parametrize("num_reqs", [1, 4, 6])
def test_hook_equals_stock_vllm(num_reqs, monkeypatch, tmp_path):
    batch = SimpleNamespace(num_reqs=num_reqs)
    for seed in range(4):
        stock = speculator(None, seed, monkeypatch, tmp_path)[0].propose(batch).clone()
        assert torch.equal(speculator("bound", seed, monkeypatch, tmp_path)[0].propose(batch), stock)
    line = json.loads((tmp_path / "s.jsonl").read_text().splitlines()[-1])
    assert line["slots"] == num_reqs * N and line["audit_certified_wrong"] == 0


def test_hook_off_is_the_backbone(monkeypatch, tmp_path):
    s, head, base = speculator("off", 0, monkeypatch, tmp_path)
    assert torch.equal(s.propose(SimpleNamespace(num_reqs=6)), head.to_target(base.argmax(-1)))


def test_hook_refuses_sampled_drafts(monkeypatch, tmp_path):
    from bench.prune import hook
    s = speculator(None, 0, monkeypatch, tmp_path)[0]
    hook.patch(type(s), "bound")
    s.draft_logits = object()
    with pytest.raises(RuntimeError, match="not greedy"):
        s.load_model(None)


@pytest.mark.parametrize("env, code, text", [
    ({"MARKOV_GATE_MODE": "bound"}, 0, "patched=True"), ({}, 0, "patched=False"),
    ({"MARKOV_GATE_MODE": "gate"}, 3, "needs MARKOV_GATE_CKPT"), ({"MARKOV_GATE_MODE": "x"}, 3, "unknown")])
def test_bootstrap_patches_the_real_module_or_stops(env, code, text):
    pytest.importorskip("vllm")
    repo = Path(__file__).resolve().parents[1]
    program = ("from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator as D;"
               "print('patched=%s' % ('bench.prune' in D._sample_sequential.__module__))")
    r = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, timeout=300, env={
        **{k: v for k, v in os.environ.items() if not k.startswith("MARKOV_GATE")}, **env,
        "PYTHONPATH": f"{repo}/bench/prune/bootstrap:{repo}"})
    assert r.returncode == code and text in r.stdout + r.stderr, r.stderr[-2000:]
