"""Run DSpark drafts in vLLM 0.34 with the pruned Markov head. Installed by bootstrap/sitecustomize.py.

MARKOV_GATE_MODE   prune       the lossless top-8 certificate, full head on the other slots
                   prune_gate  prune + MicroGate; needs MARKOV_GATE_CKPT, a gate trained for this very draft
MARKOV_GATE_STATS  JSON-lines file: a header naming the active mode, then cumulative counters at most every 0.5 s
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
KINDS = ("certified", "closed", "open")  # chain.KINDS; torch must not be imported at interpreter start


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
    def __init__(self, path, device):
        import torch
        self.path, self.flushed, self.proposals = path, 0.0, 0
        self.one_hot = torch.eye(len(KINDS), dtype=torch.int64, device=device)
        self.total = torch.zeros(len(KINDS) + 2, dtype=torch.int64, device=device)

    def add(self, kind, work):
        self.total[:-2] += self.one_hot[kind.flatten()].sum(0)
        self.total[-2:] += work
        self.proposals += 1
        now = time.perf_counter()  # CLOCK_MONOTONIC: the same clock in the benchmark process
        if self.path and now - self.flushed >= FLUSH_S:
            self.flushed = now
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"t": now, "proposals": self.proposals, **dict(zip((*KINDS, "full_rows", "rounds"), self.total.tolist()))}) + "\n")


def patch(cls, mode):
    import torch

    from . import chain, kernels
    stock_load, stock_propose = cls.load_model, cls.propose
    gate_file = os.environ["MARKOV_GATE_CKPT"] if mode == "prune_gate" else None

    def load_model(self, target_model):
        stock_load(self, target_model)
        model = self.model
        w1, w2 = model.model.markov_head.markov_w1.weight.data, model.model.markov_head.markov_w2.weight.data
        blockers = {"draft_sample_method is not greedy": self.draft_logits is not None,
                    "adaptive verification": self.enable_adaptive_verification,
                    "dspark_draft_topk": self._draft_topk is not None,
                    "confidence head": self.use_confidence_head,
                    "recurrent Markov head": getattr(model, "has_recurrent_markov_head", False),
                    "output logit transform": hasattr(model, "apply_output_logit_transform"),
                    "tensor parallel drafting": self._sharded_sequential_comm is not None,
                    "logit_scale": model.logits_processor.scale != 1.0,
                    "reduced draft vocabulary": model.draft_id_to_target_id is not None,
                    "quantized Markov head": w2.dtype != w1.dtype or not w2.is_floating_point()}
        if any(blockers.values()):
            raise RuntimeError(f"{_TAG} unsupported: {[k for k, v in blockers.items() if v]}")
        gate = None
        if gate_file:
            ckpt = torch.load(gate_file, map_location="cpu", weights_only=True)
            gate = chain.Gate(ckpt, self.num_speculative_steps, self.device,
                              float(os.environ.get("MARKOV_GATE_THRESHOLD", "0")))
        self._mg_head = chain.Head(w1, w2[:model.config.draft_vocab_size], gate)
        self._mg_tables = kernels.Tables(self._mg_head)
        self._mg_kind = torch.zeros(self.max_num_reqs, self.num_speculative_steps, dtype=torch.int64, device=self.device)
        self._mg_work = torch.zeros(2, dtype=torch.int64, device=self.device)
        self._mg_counters = Counters(os.environ.get("MARKOV_GATE_STATS"), self.device)
        if path := os.environ.get("MARKOV_GATE_STATS"):  # run.py refuses to measure without this line
            with open(path, "w", encoding="utf-8") as f:
                f.write(json.dumps({"active": mode, "gate": gate_file}) + "\n")
        print(f"{_TAG} active mode={mode} pid={os.getpid()}", file=sys.stderr, flush=True)

    def sample_sequential(self, num_reqs, head_hidden):
        """Inside the draft's CUDA graph."""
        n = self.num_speculative_steps
        base = self.model.compute_draft_logits(head_hidden[self.sample_indices[:num_reqs * n]]).view(num_reqs, n, -1)
        if base.dtype != self._mg_head.w2.dtype:  # a silent cast would change the argmax
            raise RuntimeError(f"{_TAG} logits are {base.dtype}, the Markov head is {self._mg_head.w2.dtype}")
        kernels.walk(self._mg_head, self._mg_tables, base, self.input_buffers.input_ids[self._anchor_idx[:num_reqs]],
                     self.draft_tokens[:num_reqs], self._mg_kind[:num_reqs], self._mg_work)

    @torch.inference_mode()
    def propose(self, input_batch, *args, **kwargs):
        out = stock_propose(self, input_batch, *args, **kwargs)
        if not kwargs.get("dummy_run") and kwargs.get("num_speculative_tokens") != 0:
            self._mg_counters.add(self._mg_kind[:len(out)], self._mg_work)  # kinds without the graph's padding rows
        return out

    cls.load_model, cls._sample_sequential, cls.propose = load_model, sample_sequential, propose
