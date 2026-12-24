"""Run DSpark drafts in vLLM 0.34 with the pruned Markov head. Installed by bootstrap/sitecustomize.py.

MARKOV_GATE_MODE   off    backbone only, no Markov head (ablation: what the head costs and what it earns)
                   bound  the lossless top-8 certificate, full head on the other slots
                   gate   bound + MicroGate; needs MARKOV_GATE_CKPT, a gate trained for this very draft
MARKOV_GATE_STATS  JSON-lines file: a header naming the active mode, then cumulative counters at most every 0.2 s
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
FLUSH_S = 0.2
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
    if mode not in ("off", "bound", "gate"):
        raise RuntimeError(f"{_TAG} unknown MARKOV_GATE_MODE {mode!r}")
    if mode == "gate" and not os.path.isfile(os.environ.get("MARKOV_GATE_CKPT", "")):
        raise RuntimeError(f"{_TAG} gate mode needs MARKOV_GATE_CKPT")
    version = importlib.metadata.version("vllm")
    if version != VLLM_VERSION:
        raise RuntimeError(f"{_TAG} written for vLLM {VLLM_VERSION}, found {version}")
    if TARGET in sys.modules:
        raise RuntimeError(f"{_TAG} installed after {TARGET} was imported")
    sys.meta_path.insert(0, _Finder())


class Counters:
    def __init__(self, path):
        self.path, self.total, self.host, self.flushed = path, None, dict.fromkeys(
            ("drafts", "full_rows", "repair_rounds", "syncs"), 0), 0.0

    def add(self, device_counts, **host):
        from .chain import COUNTERS
        self.total = device_counts if self.total is None else self.total + device_counts
        for name, value in host.items():
            self.host[name] += value
        now = time.perf_counter()  # CLOCK_MONOTONIC: the same clock in the benchmark process
        if self.path and now - self.flushed >= FLUSH_S:
            self.flushed = now
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"t": now, **self.host, **dict(zip(COUNTERS, self.total.tolist()))}) + "\n")


def patch(cls, mode):
    import torch

    from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax

    from . import chain
    stock_load, stock_propose = cls.load_model, cls.propose
    audit = os.environ.get("MARKOV_GATE_AUDIT") == "1"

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
        if mode != "off":
            w1, w2 = model.model.markov_head.markov_w1.weight.data, model.model.markov_head.markov_w2.weight.data
            vocab = model.config.draft_vocab_size
            self._mg_head = chain.Head(w1, w2[:vocab], lambda prev: model.markov_bias(model.markov_embed(prev)),
                                       model.map_draft_to_target, argmax=greedy_argmax)
            if mode == "gate":
                ckpt = torch.load(os.environ["MARKOV_GATE_CKPT"], map_location="cpu", weights_only=True)
                self._mg_head.gate = chain.Gate(ckpt, self.num_speculative_steps, self.device,
                                                float(os.environ.get("MARKOV_GATE_THRESHOLD", "0")))
            self._mg_draft = chain.Draft.buffers(self.max_num_reqs, self.num_speculative_steps, vocab, w2.dtype,
                                                 self.device)
            self._mg_counters = Counters(os.environ.get("MARKOV_GATE_STATS"))
        if path := os.environ.get("MARKOV_GATE_STATS"):  # run.py refuses to measure without this line
            with open(path, "w", encoding="utf-8") as f:
                f.write(json.dumps({"active": mode, "audit": audit, "gate": os.environ.get("MARKOV_GATE_CKPT")}) + "\n")
        print(f"{_TAG} active mode={mode} audit={int(audit)} pid={os.getpid()}", file=sys.stderr, flush=True)

    def sample_sequential(self, num_reqs, head_hidden):
        """Inside the draft's CUDA graph."""
        n = self.num_speculative_steps
        hidden = head_hidden[self.sample_indices[:num_reqs * n]]
        base = self.model.compute_draft_logits(hidden).view(num_reqs, n, -1)
        if mode == "off":
            self.draft_tokens[:num_reqs] = self.model.map_draft_to_target(
                greedy_argmax(base.flatten(0, 1)).view(num_reqs, n))
            return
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
        rows, rounds, syncs = chain.repair(self._mg_head, draft)
        self.draft_tokens[:num_reqs] = self._mg_head.to_target(draft.toks)
        self._mg_counters.add(chain.count(self._mg_head, draft, guesses, audit), drafts=num_reqs, full_rows=rows,
                              repair_rounds=rounds, syncs=syncs)
        return out

    cls.load_model, cls._sample_sequential = load_model, sample_sequential
    if mode != "off":
        cls.propose = propose
