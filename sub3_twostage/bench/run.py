"""One arm, one engine load, several load levels. vLLM runs in this process (AsyncLLM): no server, no port.

Usage (compare.sh calls it): python -m bench.run --arm gate --draft <dir> --out <dir> --levels 1 2 4 [--rates f0.5=3.1] [--quality]
Writes <out>/c<level>.json, <out>/f<fraction>.json or <out>/quality.json, each with a .requests.jsonl next to it.
"""
from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import os
import random
import time
from pathlib import Path

from bench.measure import GpuSampler, Sampler, load, poisson_arrivals, snapshot, summarize

ROOT = Path(__file__).resolve().parents[2]
QUALITY_CONCURRENCY = 16
OPEN_REQUESTS, OPEN_RAMP = 300, 60


def closed_requests(c, available):
    return min(available, max(64, 8 * c))


def pick_prompts(prompts, n):
    """n evenly spaced prompts (the file is grouped by source), shuffled once so the mix is even over time."""
    chosen = [prompts[i * len(prompts) // n] for i in range(n)]
    random.Random(0).shuffle(chosen)
    return chosen


def engine_args(args):
    out = {"model": args.target, "dtype": "bfloat16", "seed": 0, "max_model_len": 4096, "max_num_seqs": args.max_num_seqs,
           "max_num_batched_tokens": 16384, "gpu_memory_utilization": args.gpu_memory_utilization,
           "enable_prefix_caching": False, "generation_config": "vllm", "disable_log_stats": False}
    if args.arm != "ar":
        out["speculative_config"] = {"method": "dspark", "model": args.draft, "num_speculative_tokens": args.block}
    return out


async def main(args):
    from prometheus_client import REGISTRY, generate_latest
    from transformers import AutoTokenizer

    import vllm
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM

    tokenizer = AutoTokenizer.from_pretrained(args.target)
    prompts = []
    for line in Path(args.data).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        prompts.append({"id": r["id"], "source": r["source"],
                        "ids": tokenizer(r["prompt_text"], add_special_tokens=False).input_ids})
    kwargs = engine_args(args)
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**kwargs))
    counter = iter(range(10 ** 9))

    async def generate(prompt, max_tokens=args.max_tokens):
        params = SamplingParams(temperature=0, max_tokens=max_tokens, output_kind=RequestOutputKind.DELTA)
        async for out in engine.generate({"prompt_token_ids": prompt["ids"]}, params, f"r{next(counter)}"):
            yield list(out.outputs[0].token_ids), out.outputs[0].text, out.outputs[0].finish_reason

    stats, mode = os.environ.get("MARKOV_GATE_STATS"), os.environ.get("MARKOV_GATE_MODE")
    header = {}
    if mode:
        header = json.loads(Path(stats).read_text(encoding="utf-8").splitlines()[0])
        if header["active"] != mode:
            raise RuntimeError(f"wanted {mode}, the engine runs {header}")
    head_stats = stats if mode in ("bound", "gate") else None
    meta = {"arm": args.arm, "draft": args.draft if args.arm != "ar" else None, "vllm": vllm.__version__,
            "engine_args": kwargs, "max_tokens": args.max_tokens, "data": args.data, "prune": header, "seed": args.seed}

    await load(lambda p: generate(p, 128), pick_prompts(prompts, 64), 32)  # kernels compiled, clocks up

    async def level(name, chosen, ramp, concurrency=None, rate=None):
        arrivals = poisson_arrivals(len(chosen), rate, args.seed) if rate else None
        with GpuSampler(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]) as gpu, \
                Sampler(lambda: snapshot(generate_latest(REGISTRY).decode())) as metrics:
            t0 = time.perf_counter()
            rows = await load(generate, chosen, concurrency, arrivals)
            seconds = time.perf_counter() - t0
        out = {**meta, "level": name, "concurrency": concurrency, "seconds": seconds,
               **summarize(rows, metrics.rows, gpu.rows, ramp, head_stats, rate)}
        with gzip.open(Path(args.out) / f"{name}.requests.jsonl.gz", "wt", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        (Path(args.out) / f"{name}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        w = out["window"] or {}
        print(f"== {args.arm} {name}: {w.get('tokens_per_s') or 0:.0f} tok/s, accept {w.get('accept_len')}, "
              f"{out['failed']} failed, {seconds:.0f} s", flush=True)

    try:
        for c in args.levels:
            await level(f"c{c}", pick_prompts(prompts, closed_requests(c, len(prompts))), c, concurrency=c)
        for item in args.rates:
            name, rate = item.split("=")
            await level(name, pick_prompts(prompts, OPEN_REQUESTS), OPEN_RAMP, rate=float(rate))
        if args.quality:
            await level("quality", pick_prompts(prompts, len(prompts)), QUALITY_CONCURRENCY, QUALITY_CONCURRENCY)
    finally:
        engine.shutdown()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--levels", type=int, nargs="*", default=[])
    ap.add_argument("--rates", nargs="*", default=[], help="open loop: name=requests per second")
    ap.add_argument("--quality", action="store_true")
    ap.add_argument("--seed", type=int, default=0, help="of the open-loop arrivals")
    ap.add_argument("--block", type=int, default=7)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--max-num-seqs", type=int, default=64)
    ap.add_argument("--gpu-memory-utilization", type=float, default=.85)
    ap.add_argument("--target", default="/home/mr_jiang/models/Qwen3-4B")
    ap.add_argument("--data", default=str(ROOT / "data/mathcode/responses/val.jsonl"))
    arguments = ap.parse_args()
    Path(arguments.out).mkdir(parents=True, exist_ok=True)
    asyncio.run(main(arguments))
