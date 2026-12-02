"""Latency of one target forward over N new tokens on a cached prefix (vLLM), i.e. the cost of
verifying N draft tokens, for an MoE and a dense target.

    python -m spn.moe_latency --model /path/OLMoE-1B-7B-0125-Instruct --out runs/moe/latency_olmoe.json

For each sample text (English sub1 val responses, tokenized without a chat template) the first
``--prefix`` tokens are put in the prefix cache, then one request of prefix + N tokens with
``max_tokens=1`` is timed end to end (wall clock around ``LLM.generate``; the cache is reset before
every sample, so exactly N tokens are computed; ``num_cached_tokens`` is recorded to check this).
Suffixes:
  text    the next N tokens of the same text (realistic routing)
  random  N uniformly random ids (routing as spread as it gets)
Reported per N: median and mean milliseconds, and the ratio to N=1.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

from .data import DEFAULT_PROMPTS


def sample_texts(responses: Path, n: int) -> list[str]:
    out = []
    for line in responses.read_text("utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("lang") == "en":
            out.append(r["messages"][0]["content"] + "\n\n" + r["response"])
    return out[:n * 4]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--responses", type=Path, default=DEFAULT_PROMPTS.parent / "responses" / "val.jsonl")
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--prefix", type=int, default=512, help="multiple of the KV block size (16)")
    ap.add_argument("--ns", default="1,2,4,8,16,32,64,128")
    ap.add_argument("--repeats", type=int, default=2, help="timed requests per sample and N")
    ap.add_argument("--gpu-util", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    ns = [int(x) for x in args.ns.split(",")]

    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model)
    need = args.prefix + max(ns)
    seqs = [ids for ids in (tok(t, add_special_tokens=False)["input_ids"] for t in sample_texts(args.responses,
                                                                                              args.samples))
            if len(ids) >= need][:args.samples]
    if len(seqs) < args.samples:
        print(f"only {len(seqs)} texts have >= {need} tokens", flush=True)
    llm = LLM(model=args.model, enable_prefix_caching=True, gpu_memory_utilization=args.gpu_util,
              max_model_len=need + 32, max_num_batched_tokens=max(2048, need + 32), seed=args.seed)
    sp = SamplingParams(max_tokens=1, temperature=0.0)
    vocab = len(tok)
    rng = random.Random(args.seed)

    def run(ids: list[int]):
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = llm.generate([{"prompt_token_ids": ids}], sp, use_tqdm=False)[0]
        torch.cuda.synchronize()
        return (time.perf_counter() - t) * 1000, getattr(out, "num_cached_tokens", None)

    for s in seqs[:2]:                                              # warm-up (compile, graphs, allocator)
        for n in ns:
            llm.reset_prefix_cache()
            run(s[:args.prefix])
            run(s[:args.prefix + n])

    res = {"model": args.model, "prefix": args.prefix, "samples": len(seqs), "repeats": args.repeats, "results": {}}
    for kind in ("text", "random"):
        for n in ns:
            ms, cached = [], []
            for s in seqs:
                for _ in range(args.repeats):
                    suffix = s[args.prefix:args.prefix + n] if kind == "text" else \
                        [rng.randrange(1000, vocab - 1000) for _ in range(n)]
                    llm.reset_prefix_cache()
                    run(s[:args.prefix])
                    dt, c = run(s[:args.prefix] + suffix)
                    ms.append(dt)
                    cached.append(c)
            res["results"][f"{kind}_{n}"] = {"median_ms": statistics.median(ms), "mean_ms": statistics.fmean(ms),
                                             "cached_tokens": sorted(set(c for c in cached if c is not None))}
            print(f"{kind:6s} N={n:4d}  median {statistics.median(ms):7.2f} ms  cached {res['results'][f'{kind}_{n}']['cached_tokens']}",
                  flush=True)
    for kind in ("text", "random"):
        base = res["results"][f"{kind}_{ns[0]}"]["median_ms"]
        for n in ns:
            res["results"][f"{kind}_{n}"]["ratio_to_first"] = res["results"][f"{kind}_{n}"]["median_ms"] / base
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1), "utf-8")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
