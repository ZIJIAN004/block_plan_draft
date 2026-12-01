"""Generate target-model responses for a prompt file with vLLM (greedy).

    python -m bpd.gen.generate --model /path/Qwen3-4B \
        --prompts data/prompts/train.jsonl --out data/responses/train.jsonl

Settings follow the data README: greedy (temperature 0), ``enable_thinking=False``
in the Qwen3 chat template, at most ``--max-new-tokens`` (1024) new tokens.

Output: one JSON line per prompt with the input record plus
  ``prompt_text``        the chat-templated prompt actually fed to the model
  ``response``           generated text
  ``prompt_tokens``, ``response_tokens``, ``finish_reason`` ("stop" or "length")
Prompts longer than ``--max-model-len - --max-new-tokens`` tokens are skipped and
listed in ``<out>.skipped.jsonl``.

Resumable: ids already in ``--out`` are skipped, and results are appended in
chunks of ``--chunk`` prompts, so an interrupted run loses at most one chunk.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def salvage_ids(path: Path) -> set[str]:
    """Return ids already recorded in ``path``, dropping a truncated trailing line if crashed mid-write."""
    if not path.exists():
        return set()
    raw = path.read_text(encoding="utf-8")
    lines = [ln for ln in raw.splitlines() if ln.strip()]
    valid: list[str] = []
    ids: set[str] = set()
    dropped = False
    for i, ln in enumerate(lines):
        try:
            obj = json.loads(ln)
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                dropped = True
                break
            raise
        ids.add(obj["id"])
        valid.append(ln)
    if dropped or (raw and not raw.endswith("\n")):
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text("".join(ln + "\n" for ln in valid), encoding="utf-8")
        tmp.replace(path)
        if dropped:
            print(f"dropped 1 truncated trailing line from {path} ({len(valid)} intact)", flush=True)
    return ids


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--max-model-len", type=int, default=6144)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.5,
                    help="share of the card vLLM may take (0.5 of a 24 GB 4090 = 12 GB)")
    ap.add_argument("--max-num-batched-tokens", type=int, default=2048,
                    help="prefill chunk size; vLLM's 8192 default OOMs a capped 4090 after KV allocation")
    ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=0, help="only the first N prompts (smoke test)")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    records = read_jsonl(args.prompts)
    if args.limit:
        records = records[:args.limit]
    skipped_path = args.out.with_suffix(".skipped.jsonl")
    finished = salvage_ids(args.out) | salvage_ids(skipped_path)
    todo = [r for r in records if r["id"] not in finished]
    print(f"{len(records)} prompts, {len(finished)} already done, {len(todo)} to generate", flush=True)
    if not todo:
        return

    tok = AutoTokenizer.from_pretrained(args.model)
    budget = args.max_model_len - args.max_new_tokens
    skipped, ready = [], []
    for r in todo:
        text = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
        n = len(tok(text, add_special_tokens=False).input_ids)
        if n > budget:
            skipped.append({"id": r["id"], "prompt_tokens": n})
        else:
            ready.append((r, text, n))
    if skipped:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with skipped_path.open("a", encoding="utf-8") as f:
            for s in skipped:
                f.write(json.dumps(s) + "\n")
        print(f"skipped {len(skipped)} prompts longer than {budget} tokens", flush=True)

    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_memory_utilization,
              max_num_batched_tokens=args.max_num_batched_tokens, seed=0)
    params = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    t0, n_done, n_tok = time.time(), 0, 0
    for start in range(0, len(ready), args.chunk):
        batch = ready[start:start + args.chunk]
        outs = llm.generate([text for _, text, _ in batch], params, use_tqdm=False)
        with args.out.open("a", encoding="utf-8") as f:
            for (r, text, n), o in zip(batch, outs, strict=True):
                c = o.outputs[0]
                rec = dict(r, prompt_text=text, response=c.text, prompt_tokens=n,
                           response_tokens=len(c.token_ids), finish_reason=c.finish_reason)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_tok += len(c.token_ids)
            f.flush()
        n_done += len(batch)
        dt = time.time() - t0
        print(f"{n_done}/{len(ready)} done, {n_tok / dt:.0f} new tok/s, "
              f"eta {dt / n_done * (len(ready) - n_done) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
