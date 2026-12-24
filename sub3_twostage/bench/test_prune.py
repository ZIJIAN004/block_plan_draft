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


def world(seed, dtype=torch.bfloat16, scale=1.0, rows=6, vocab=V, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    w1, w2 = (torch.randn(vocab, R, generator=g).mul(scale).to(device, dtype) for _ in range(2))
    base = (torch.randn(rows, N, vocab, generator=g) * 3).to(device, dtype)
    return chain.Head(w1, w2), base, torch.randint(vocab, (rows,), generator=g).to(device)


def full_walk(head, base, prev):
    out = []
    for k in range(N):
        prev = (base[:, k] + head.bias(prev)).argmax(-1)
        out.append(prev)
    return torch.stack(out, 1)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("scale", [0.0, 0.1, 0.7, 1.5])
def test_prune_equals_full_head(dtype, scale):
    rates = []
    for seed in range(8):
        head, base, prev = world(seed, dtype, scale)
        toks, kind = chain.walk(head, base, prev)
        full = full_walk(head, base, prev)
        assert torch.equal(toks, full) and (kind != 1).all()
        # a certified slot's token is in the backbone's top 8
        inside = (base.topk(8, -1).indices == full.unsqueeze(-1)).any(-1)
        assert inside[kind == 0].all()
        rates.append((kind == 0).float().mean().item())
    rate = sum(rates) / len(rates)
    assert {0.0: rate == 1, 0.1: rate > .9, 0.7: .1 < rate < .9, 1.5: rate < .1}[scale], rate  # both paths are exercised


def test_ties_take_the_lowest_id():
    head, base, prev = world(0, scale=0.1)
    base = base.round()  # many equal logits
    assert torch.equal(chain.walk(head, base, prev)[0], full_walk(head, base, prev))


def test_winner_need_not_be_the_backbone_top1():
    head, base, prev = world(1, torch.float32, 0.0, rows=1)
    head.w2[7, 0], head.w1[:, 0] = 2.0, 1.0
    head.__post_init__()
    base.fill_(0.0)
    base[..., 3], base[..., 7] = 10.0, 9.0
    toks, kind = chain.walk(head, base, prev)
    assert (toks == 7).all() and (kind == 0).all()


def random_gate(threshold=0.0, device="cpu"):
    net = torch.nn.Sequential(torch.nn.LayerNorm(11 + N), torch.nn.Linear(11 + N, 32), torch.nn.SiLU(),
                              torch.nn.Linear(32, 1))
    return chain.Gate({"state": {f"net.{k}": v for k, v in net.state_dict().items()}, "mu": torch.randn(11),
                       "sd": torch.rand(11) + .5}, N, device, threshold)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("rows", [1, 3, 8, 17, 64])
def test_kernels_equal_the_reference(rows):
    from bench.prune import kernels
    seen = set()
    for seed in range(6):
        torch.manual_seed(seed)
        head, base, prev = world(seed, scale=.3 + .1 * (seed % 3), rows=rows, vocab=4096 * 3 + 128 * 5, device="cuda")
        base += 0 if seed % 2 else (base.round() - base)  # ties
        for head.gate in (None, random_gate(device="cuda")):
            toks, kind = (torch.zeros(rows, N, dtype=torch.int64, device="cuda") for _ in range(2))
            work = torch.zeros(2, dtype=torch.int64, device="cuda")
            kernels.walk(head, kernels.Tables(head), base, prev, toks, kind, work)
            ref = chain.walk(head, base, prev)
            assert torch.equal(toks, ref[0]) and torch.equal(kind, ref[1])
            opened = (kind == 2).sum().item()
            assert work[0] >= opened and (work[1] > 0) == (opened > 0) and work[1] <= N
            seen |= {(head.gate is not None, k) for k in kind.unique().tolist()}
    assert seen >= {(False, 0), (False, 2), (True, 0), (True, 1), (True, 2)}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_kernels_ignore_leftovers_of_the_last_batch(monkeypatch):
    """torch.empty hands out used memory: no token, id or score found there may count as a result."""
    from bench.prune import kernels
    empty = torch.empty

    def used(*shape, **kw):
        x = empty(*shape, **kw)
        return x.random_(0, 64) if kw.get("dtype") in (torch.int64, torch.int32) else x.fill_(1e6)
    for seed in range(8):
        torch.manual_seed(seed)
        head, base, prev = world(seed, scale=.4, rows=16, vocab=4096, device="cuda")
        prev %= 64
        base[..., :64] += 6  # previous tokens among the leftover ids
        tables, ref = kernels.Tables(head), chain.walk(head, base, prev)
        toks, kind = (torch.zeros(16, N, dtype=torch.int64, device="cuda") for _ in range(2))
        with monkeypatch.context() as m:
            m.setattr(torch, "empty", used)
            kernels.walk(head, tables, base, prev, toks, kind, torch.zeros(2, dtype=torch.int64, device="cuda"))
        assert torch.equal(toks, ref[0]) and torch.equal(kind, ref[1]) and (kind == 2).any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("top", [-3.0, 0.0, 5.0])
def test_kernels_break_ties_like_argmax(top):
    """More equal maxima than the top 8 holds, inside blocks and across them; all logits negative; +0.0 next to -0.0."""
    from bench.prune import kernels
    for seed in range(6):
        head, base, prev = world(seed, scale=0.0 if seed % 2 else .02, rows=16, vocab=4096 * 2 + 128, device="cuda")
        base = -base.abs().round() - 6
        for size in (3, 40, 2000):  # equal ids: a few, across blocks, most of the vocabulary
            at = torch.randint(base.shape[-1], (16, N, size), device="cuda")
            base.scatter_(-1, at, top)
            base.scatter_(-1, at[..., ::3], -top if top == 0 else top)
            assert (base < 0).all() if top < 0 else True
            if top == 0 and size > 3:  # both zeros among the maxima of every row
                sign = torch.signbit(base)
                assert ((base == 0) & sign).any(-1).all() and ((base == 0) & ~sign).any(-1).all()
            z, ids, _, _ = kernels.top_logits(base.flatten(0, 1), 16, False)
            ref = base.flatten(0, 1).sort(dim=-1, descending=True, stable=True)
            assert torch.equal(z, ref.values[:, :16]) and torch.equal(ids, ref.indices[:, :16])
            toks, kind = (torch.zeros(16, N, dtype=torch.int64, device="cuda") for _ in range(2))
            kernels.walk(head, kernels.Tables(head), base, prev, toks, kind, torch.zeros(2, dtype=torch.int64, device="cuda"))
            assert torch.equal(toks, full_walk(head, base, prev)) and (size < 9 or (kind == 2).any())


@pytest.mark.parametrize("scale", [0.0, .1, 1.5])
def test_no_score_exceeds_the_bound_its_block_is_skipped_by(scale):
    pytest.importorskip("vllm.triton_utils")
    from bench.prune import kernels
    for seed in range(4):
        head, base, _ = world(seed, scale=scale, rows=20, vocab=4096)
        prev = torch.randint(4096, (20, N))
        actual = (base + head.bias(prev)).float().unflatten(-1, (-1, kernels.BLOCK)).amax(-1)
        most = base.unflatten(-1, (-1, kernels.BLOCK)).amax(-1)
        bound = kernels.Tables(head).bound[prev].repeat_interleave(kernels.GROUP // kernels.BLOCK, -1)
        assert (actual <= (most + bound).float()).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_kernels_skip_the_blocks_that_cannot_win_and_no_others():
    from bench.prune import kernels
    vocab, dtype = 8192, torch.bfloat16
    w1, w2 = (torch.zeros(vocab, R, device="cuda", dtype=dtype) for _ in range(2))
    base = torch.full((3, N, vocab), -50.0, device="cuda", dtype=dtype)
    w1[:, 0] = 1
    base[..., 5000:5008], base[..., 5008] = 10, 9  # the top 8 and the ninth
    w2[7000, 0] = 5             # the largest bias, on a hopeless id: 9 + 5 > 10 opens every slot
    base[..., 100], w2[100, 0] = 7, 3   # 10 as well, outside the top 8 and with a lower id: its block just reaches the best
    base[..., 2050], w2[2050, 0] = 4, 1  # 5: its block cannot win
    prev = torch.zeros(3, dtype=torch.int64, device="cuda")

    def run(head, tables):
        toks, kind = (torch.zeros(3, N, dtype=torch.int64, device="cuda") for _ in range(2))
        kernels.walk(head, tables, base, prev, toks, kind, torch.zeros(2, dtype=torch.int64, device="cuda"))
        assert (kind == 2).all()
        return toks
    head = chain.Head(w1, w2)
    tables = kernels.Tables(head)
    assert (run(head, tables) == 100).all() and (full_walk(head, base, prev) == 100).all()
    w2[2050, 0] = 100  # behind the bounds' back: whoever reads this block now picks 2050
    assert (run(head, tables) == 100).all()
    tables.bound[:, 2050 // kernels.GROUP] = 100
    assert (run(head, tables) == 2050).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("switch", ["allow_tf32", "medium"])
def test_bounds_do_not_depend_on_tf32(switch):
    from bench.prune import kernels
    head, _, _ = world(0, vocab=4096, device="cuda")
    bound = kernels.Tables(head).bound
    x = torch.randn(512, 512, device="cuda")  # unlike bfloat16 weights, these lose bits in TF32
    exact = x @ x
    old = torch.get_float32_matmul_precision()
    try:
        if switch == "medium":
            torch.set_float32_matmul_precision("medium")
        else:
            torch.backends.cuda.matmul.allow_tf32 = True
        assert not torch.equal(x @ x, exact)  # the switch is on
        assert torch.equal(chain.compute_mumax(head.w1, head.w2), head.mumax)
        assert torch.equal(kernels.Tables(head).bound, bound)
        assert torch.backends.cuda.matmul.allow_tf32  # and is left as it was
    finally:
        torch.set_float32_matmul_precision(old)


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
    head, base, prev = world(3, torch.float32, 0.3, rows=64)
    head.gate = chain.Gate({"state": gate.state_dict(), "mu": mu, "sd": sd}, N, "cpu")
    toks, kind = chain.walk(head, base, prev)
    mh = SimpleNamespace(markov_w1=SimpleNamespace(weight=head.w1), markov_w2=SimpleNamespace(weight=head.w2))
    call = type("H", (), {"__call__": lambda self, t: head.w1[t] @ head.w2.T, **vars(mh)})()
    ref = wb.tsg_walk(wb.WhiteBoxGate(gate, mu, sd, N, "cpu"), call, wb.compute_mumax(call), base, prev,
                      torch.ones(64, N, dtype=torch.bool), torch.zeros(64, N, dtype=torch.long))
    same = ((~ref["feas"] == (kind == 0)).long().cumprod(1)).bool()
    assert (kind == 0)[:, 0][~ref["feas"][:, 0]].all()  # whitebox's certificate is a subset
    assert same.sum() > 100 and torch.equal(ref["toks"][same], toks[same])


def speculator(mode, seed, monkeypatch, tmp_path):
    """vLLM's own DSparkSpeculator methods on a CPU stand-in for the engine; the parent propose runs the draft step."""
    sp = pytest.importorskip("vllm.v1.worker.gpu.spec_decode.dspark.speculator")
    from bench.prune import hook, kernels

    def walk(head, tables, base, prev, toks, kind, work):  # the kernels need a GPU
        for target, value in zip((toks, kind), chain.walk(head, base, prev)):
            target.copy_(value)
    monkeypatch.setattr(kernels, "walk", walk)
    head, base, prev0 = world(seed, scale=0.3)
    base[:, :, :20] += 6
    monkeypatch.setenv("MARKOV_GATE_STATS", str(tmp_path / "s.jsonl"))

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
        draft_id_to_target_id=None, map_draft_to_target=lambda t: t, markov_embed=lambda t: head.w1[t],
        markov_bias=lambda u: torch.nn.functional.linear(u, head.w2),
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
    return s


@pytest.mark.parametrize("num_reqs", [1, 4, 6])
def test_hook_equals_stock_vllm(num_reqs, monkeypatch, tmp_path):
    batch = SimpleNamespace(num_reqs=num_reqs)
    for seed in range(4):
        stock = speculator(None, seed, monkeypatch, tmp_path).propose(batch).clone()
        assert torch.equal(speculator("prune", seed, monkeypatch, tmp_path).propose(batch), stock)
    line = json.loads((tmp_path / "s.jsonl").read_text().splitlines()[-1])
    assert line["certified"] + line["open"] == num_reqs * N and line["closed"] == 0


def test_hook_refuses_sampled_drafts(monkeypatch, tmp_path):
    from bench.prune import hook
    s = speculator(None, 0, monkeypatch, tmp_path)
    hook.patch(type(s), "prune")
    s.draft_logits = object()
    with pytest.raises(RuntimeError, match="not greedy"):
        s.load_model(None)


@pytest.mark.parametrize("env, code, text", [
    ({"MARKOV_GATE_MODE": "prune"}, 0, "patched=True"), ({}, 0, "patched=False"),
    ({"MARKOV_GATE_MODE": "prune_gate"}, 3, "needs MARKOV_GATE_CKPT"), ({"MARKOV_GATE_MODE": "x"}, 3, "unknown")])
def test_bootstrap_patches_the_real_module_or_stops(env, code, text):
    pytest.importorskip("vllm")
    repo = Path(__file__).resolve().parents[1]
    program = ("from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator as D;"
               "print('patched=%s' % ('bench.prune' in D._sample_sequential.__module__))")
    r = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, timeout=300, env={
        **{k: v for k, v in os.environ.items() if not k.startswith("MARKOV_GATE")}, **env,
        "PYTHONPATH": f"{repo}/bench/prune/bootstrap:{repo}"})
    assert r.returncode == code and text in r.stdout + r.stderr, r.stderr[-2000:]
