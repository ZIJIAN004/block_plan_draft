"""Run DSpark drafts in vLLM 0.34 with the pruned Markov head. Installed by bootstrap/sitecustomize.py.

MARKOV_GATE_MODE   prune       the lossless top-8 certificate, full head on the other slots
                   prune_gate  prune + MicroGate; needs MARKOV_GATE_CKPT, a gate trained for this very draft
MARKOV_GATE_STATS  JSON-lines file: a header naming the active mode, then cumulative counters at most every 0.5 s
MARKOV_GATE_AUDIT  1: also run the full head on every slot and count disagreements. Quality runs only: it costs time.
Without MARKOV_GATE_MODE nothing is patched and vLLM runs its own loop.
"""
from __future__ import annotations

import importlib.abc
import importlib.metadata
import importlib.util
import json
import os
import sys
import time

TARGET = "vllm.v1.worker.gpu.spec_decode.dspark.speculator"
VLLM_VERSION = "0.34.0"
FLUSH_S = 0.5
_TAG = "[markov_gate]"


class _Finder(importlib.abc.MetaPathFinder):
    """Patches TARGET right after its own loader has executed it."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname != TARGET:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(fullname)
        run = spec.loader.exec_module

        def exec_module(module):
            run(module)
            patch(module.DSparkSpeculator, os.environ["MARKOV_GATE_MODE"])
        spec.loader.exec_module = exec_module
        return spec


def install():
    """This never falls back to stock vLLM: a benchmark arm must not silently be another arm."""
    mode = os.environ.get("MARKOV_GATE_MODE")
    if not mode:
        return
    if mode not in ("prune", "prune_gate"):
        raise RuntimeError(f"{_TAG} unknown MARKOV_GATE_MODE {mode!r}")
    if mode == "prune_gate" and not os.path.isfile(os.environ.get("MARKOV_GATE_CKPT", "")):
        raise RuntimeError(f"{_TAG} prune_gate needs MARKOV_GATE_CKPT")
    version = importlib.metadata.version("vllm")
    if version != VLLM_VERSION:
        raise RuntimeError(f"{_TAG} written for vLLM {VLLM_VERSION}, found {version}")
    if TARGET in sys.modules:
        raise RuntimeError(f"{_TAG} installed after {TARGET} was imported")
    sys.meta_path.insert(0, _Finder())


class Counters:
    def __init__(self, path):
        self.path, self.total, self.host, self.flushed = path, None, dict.fromkeys(
            ("proposals", "drafts", "full_rows", "repair_rounds", "syncs", "repair_s", "stats_s"), 0), 0.0

    def add(self, device_counts, started, **host):
        """started: when the bookkeeping of this proposal began. Its cost is on the pruned arms only, so it is reported."""
        from .chain import COUNTERS
        self.total = device_counts if self.total is None else self.total + device_counts
        for name, value in host.items():
            self.host[name] += value
        now = time.perf_counter()  # CLOCK_MONOTONIC: the same clock in the benchmark process
        if self.path and now - self.flushed >= FLUSH_S:
            self.flushed = now
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"t": now, **self.host, **dict(zip(COUNTERS, self.total.tolist()))}) + "\n")
        self.host["stats_s"] += time.perf_counter() - started


def patch(cls, mode):
    import torch

    from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax

    from . import chain
    stock_load, stock_propose = cls.load_model, cls.propose
    audit = os.environ.get("MARKOV_GATE_AUDIT") == "1"
    gate_file = os.environ["MARKOV_GATE_CKPT"] if mode == "prune_gate" else None

    def load_model(self, target_model):
        stock_load(self, target_model)
        model = self.model
        blockers = {"draft_sample_method is not greedy": self.draft_logits is not None,
                    "adaptive verification": self.enable_adaptive_verification,
                    "dspark_draft_topk": self._draft_topk is not None,
                    "recurrent Markov head": getattr(model, "has_recurrent_markov_head", False),
                    "output logit transform": hasattr(model, "apply_output_logit_transform"),
                    "tensor parallel drafting": self._sharded_sequential_comm is not None,
                    "logit_scale": model.logits_processor.scale != 1.0}
        if any(blockers.values()):
            raise RuntimeError(f"{_TAG} unsupported: {[k for k, v in blockers.items() if v]}")
        w1, w2 = model.model.markov_head.markov_w1.weight.data, model.model.markov_head.markov_w2.weight.data
        vocab = model.config.draft_vocab_size
        self._mg_head = chain.Head(w1, w2[:vocab], lambda prev: model.markov_bias(model.markov_embed(prev)),
                                   model.map_draft_to_target, argmax=greedy_argmax)
        if gate_file:
            ckpt = torch.load(gate_file, map_location="cpu", weights_only=True)
            self._mg_head.gate = chain.Gate(ckpt, self.num_speculative_steps, self.device,
                                            float(os.environ.get("MARKOV_GATE_THRESHOLD", "0")))
        self._mg_draft = chain.Draft.buffers(self.max_num_reqs, self.num_speculative_steps, vocab, w2.dtype,
                                             self.device)
        self._mg_counters = Counters(os.environ.get("MARKOV_GATE_STATS"))
        if path := os.environ.get("MARKOV_GATE_STATS"):  # run.py refuses to measure without this line
            with open(path, "w", encoding="utf-8") as f:
                f.write(json.dumps({"active": mode, "audit": audit, "gate": gate_file}) + "\n")
        print(f"{_TAG} active mode={mode} audit={int(audit)} pid={os.getpid()}", file=sys.stderr, flush=True)

    def sample_sequential(self, num_reqs, head_hidden):
        """Inside the draft's CUDA graph."""
        n = self.num_speculative_steps
        hidden = head_hidden[self.sample_indices[:num_reqs * n]]
        base = self.model.compute_draft_logits(hidden).view(num_reqs, n, -1)
        if base.dtype != self._mg_draft.base.dtype:  # a silent cast would change the argmax
            raise RuntimeError(f"{_TAG} logits are {base.dtype}, the Markov head is {self._mg_draft.base.dtype}")
        chain.first_pass(self._mg_head, self._mg_draft.rows(slice(0, num_reqs)), base,
                         self.input_buffers.input_ids[self._anchor_idx[:num_reqs]])

    @torch.inference_mode()
    def propose(self, input_batch, *args, **kwargs):
        out = stock_propose(self, input_batch, *args, **kwargs)
        if kwargs.get("dummy_run") or kwargs.get("num_speculative_tokens") == 0:
            return out
        num_reqs = len(out)
        draft = self._mg_draft.rows(slice(0, num_reqs))
        guesses = draft.toks.clone()
        rows, rounds, syncs, seconds = chain.repair(self._mg_head, draft)
        self.draft_tokens[:num_reqs] = self._mg_head.to_target(draft.toks)
        started = time.perf_counter()
        self._mg_counters.add(chain.count(self._mg_head, draft, guesses, audit), started, proposals=1, drafts=num_reqs,
                              full_rows=rows, repair_rounds=rounds, syncs=syncs, repair_s=seconds)
        return out

    cls.load_model, cls._sample_sequential, cls.propose = load_model, sample_sequential, propose
