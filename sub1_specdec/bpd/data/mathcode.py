"""Download the math / code sources and build English train / val / eval prompt sets.

    python -m bpd.data.mathcode download --raw data/mathcode/raw
    python -m bpd.data.mathcode build    --raw data/mathcode/raw --out data/mathcode/prompts

Behind a blocked Hugging Face set ``HF_ENDPOINT=https://hf-mirror.com`` (downloads go
through curl, see ``download.py``); resolved commits are kept in ``<raw>/manifest.json``.

Eval (prompts only, every one kept; training candidates are checked against all of them):
  gsm8k      openai/gsm8k main test (1319)
  math500    HuggingFaceH4/MATH-500
  humaneval  openai/openai_humaneval
  mbpp       google-research-datasets/mbpp full test (500)

Train / val (defaults: 10000 train + 500 val, half math, half code):
  gsm8k      GSM8K main train                         2500 + 125
  math       EleutherAI/hendrycks_math train (7 subjects) 2500 + 125
  mbpp       MBPP full train + validation + prompt    all of it, 25 of them in val
  magicoder  Magicoder-OSS-Instruct-75K (Python only by default) fills code to 5000 + 250

Filters on every training candidate: exact duplicate (normalized) dropped; no shared
``--shingle``-character gram (whitespace removed) with any eval problem. Counts dropped
per source are in stats.json. Selection is a hash order of (seed, id), so the same raw
files and seed give the same sets.

Prompt formats: math adds the usual "reason step by step ... \\boxed{}" line; MBPP uses
the standard "expert Python programmer ... should pass these tests" prompt with its test
asserts; HumanEval asks to complete the function stub; Magicoder problems are used as is.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from .build_prompts import length_stats, rank_int, record, write_jsonl
from .download import fetch, repo_revision, with_retries
from .text_utils import leaks, normalize, shingles

MATH_SUBJECTS = ("algebra", "counting_and_probability", "geometry", "intermediate_algebra",
                 "number_theory", "prealgebra", "precalculus")
REPOS = {
    "gsm8k": ("openai/gsm8k", ["main/train-00000-of-00001.parquet", "main/test-00000-of-00001.parquet"]),
    "math": ("EleutherAI/hendrycks_math", [f"{s}/train-00000-of-00001.parquet" for s in MATH_SUBJECTS]),
    "math500": ("HuggingFaceH4/MATH-500", ["test.jsonl"]),
    "mbpp": ("google-research-datasets/mbpp", [f"full/{s}-00000-of-00001.parquet"
                                               for s in ("train", "validation", "prompt", "test")]),
    "humaneval": ("openai/openai_humaneval", ["openai_humaneval/test-00000-of-00001.parquet"]),
    "magicoder": ("ise-uiuc/Magicoder-OSS-Instruct-75K", ["data-oss_instruct-decontaminated.jsonl"]),
}
MATH_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."


def download(raw: Path) -> None:
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    manifest_path = raw / "manifest.json"
    manifest = json.loads(manifest_path.read_text("utf-8")) if manifest_path.exists() else {"repos": {}}
    manifest["hf_endpoint"] = endpoint
    for key, (repo, files) in REPOS.items():
        sha = manifest["repos"].get(key, {}).get("sha") or with_retries(repo_revision, endpoint, repo, "main")["sha"]
        for f in files:
            print(f"[{key}] {repo}@{sha[:8]} {f}", flush=True)
            with_retries(fetch, endpoint, repo, sha, f, raw / key / f)
        manifest["repos"][key] = {"repo": repo, "sha": sha, "files": files}
        raw.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2), "utf-8")
    print(f"manifest: {manifest_path}")


# --------------------------------------------------------------------------------------
# readers: each returns (id, payload, prompt, meta) with payload the problem text alone
# --------------------------------------------------------------------------------------
def parquet(path: Path) -> list[dict]:
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


def jsonl(path: Path) -> list[dict]:
    return [json.loads(s) for s in path.read_text("utf-8").splitlines() if s.strip()]


def mbpp_prompt(r: dict) -> str:
    return (f"You are an expert Python programmer, and here is your task: {r['text']} "
            f"Your code should pass these tests:\n\n" + "\n".join(r["test_list"]))


def read_gsm8k(raw: Path, split: str):
    return [(f"gsm8k-{split}-{i}", r["question"], r["question"] + MATH_SUFFIX, {})
            for i, r in enumerate(parquet(raw / "gsm8k" / f"main/{split}-00000-of-00001.parquet"))]


def read_math(raw: Path):
    out = []
    for s in MATH_SUBJECTS:
        for i, r in enumerate(parquet(raw / "math" / f"{s}/train-00000-of-00001.parquet")):
            out.append((f"math-{s}-{i}", r["problem"], r["problem"] + MATH_SUFFIX,
                        {"subject": s, "level": r.get("level")}))
    return out


def read_math500(raw: Path):
    return [(f"math500-{r['unique_id']}", r["problem"], r["problem"] + MATH_SUFFIX,
             {"subject": r.get("subject"), "level": r.get("level")}) for r in jsonl(raw / "math500" / "test.jsonl")]


def read_mbpp(raw: Path, splits):
    return [(f"mbpp-{r['task_id']}", r["text"], mbpp_prompt(r), {"split": s})
            for s in splits for r in parquet(raw / "mbpp" / f"full/{s}-00000-of-00001.parquet")]


def read_humaneval(raw: Path):
    return [(r["task_id"].replace("/", "-"), r["prompt"],
             f"Complete the following Python function.\n\n```python\n{r['prompt']}```", {})
            for r in parquet(raw / "humaneval" / "openai_humaneval/test-00000-of-00001.parquet")]


def read_magicoder(raw: Path, langs: set[str] | None):
    rows = jsonl(raw / "magicoder" / "data-oss_instruct-decontaminated.jsonl")
    return [(f"magicoder-{i}", r["problem"], r["problem"], {"code_lang": r.get("lang")})
            for i, r in enumerate(rows) if langs is None or r.get("lang") in langs]


# --------------------------------------------------------------------------------------
# build
# --------------------------------------------------------------------------------------
def to_records(items, source: str, task: str) -> list[dict]:
    return [record(rid, source, "en", task, prompt, **meta) for rid, _, prompt, meta in items]


def build(args) -> None:
    raw = args.raw
    eval_items = {"gsm8k": (read_gsm8k(raw, "test"), "math"), "math500": (read_math500(raw), "math"),
                  "humaneval": (read_humaneval(raw), "code"), "mbpp": (read_mbpp(raw, ["test"]), "code")}
    eval_grams: set[str] = set()
    eval_norm: set[str] = set()
    for items, _ in eval_items.values():
        for _, payload, _, _ in items:
            eval_grams |= shingles(payload, args.shingle)
            eval_norm.add(normalize(payload))

    langs = None if args.magicoder_langs == "all" else set(args.magicoder_langs.split(","))
    pools = {"gsm8k": ("math", read_gsm8k(raw, "train")), "math": ("math", read_math(raw)),
             "mbpp": ("code", read_mbpp(raw, ["train", "validation", "prompt"])),
             "magicoder": ("code", read_magicoder(raw, langs))}
    seen: set[str] = set()
    dropped: dict[str, Counter] = {}
    clean: dict[str, list] = {}
    for src, (_, items) in pools.items():
        c = Counter(candidates=len(items))
        keep = []
        for it in sorted(items, key=lambda x: rank_int(args.seed, x[0])):
            n = normalize(it[1])
            if n in seen:
                c["duplicate"] += 1
            elif n in eval_norm or leaks(it[1], eval_grams, args.shingle):
                c["eval_overlap"] += 1
            else:
                seen.add(n)
                keep.append(it)
        c["kept"] = len(keep)
        dropped[src], clean[src] = c, keep

    half_t, half_v = args.train // 2, args.val // 2
    quota = {"gsm8k": (half_t // 2, half_v // 2), "math": (half_t - half_t // 2, half_v - half_v // 2)}
    n_mbpp = len(clean["mbpp"])
    mbpp_val = min(args.mbpp_val, n_mbpp)
    quota["mbpp"] = (min(n_mbpp - mbpp_val, half_t), mbpp_val)
    quota["magicoder"] = (args.train - half_t - quota["mbpp"][0], args.val - half_v - mbpp_val)
    train, val, shortfall = [], [], {}
    for src, (n_t, n_v) in quota.items():
        task, items = pools[src][0], clean[src]
        val += to_records(items[:n_v], src, task)
        train += to_records(items[n_v:n_v + n_t], src, task)
        short = n_t + n_v - min(len(items), n_t + n_v)
        if short:
            shortfall[src] = short

    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "train.jsonl", train)
    write_jsonl(args.out / "val.jsonl", val)
    for name, (items, task) in eval_items.items():
        write_jsonl(args.out / "eval" / f"{name}.jsonl", to_records(items, name, task))

    def by_source(recs):
        return {s: {"n": sum(r["source"] == s for r in recs), **length_stats([r for r in recs if r["source"] == s])}
                for s in quota}
    manifest = raw / "manifest.json"
    stats = {"args": {k: str(v) for k, v in vars(args).items()},
             "raw_manifest": json.loads(manifest.read_text("utf-8")) if manifest.exists() else None,
             "train": by_source(train), "val": by_source(val),
             "eval": {k: len(v[0]) for k, v in eval_items.items()},
             "filter": {k: dict(v) for k, v in dropped.items()}, "shortfall": shortfall}
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2), "utf-8")
    print(f"train {len(train)}  val {len(val)} -> {args.out}")
    print(json.dumps({"train": stats["train"], "val": stats["val"], "filter": stats["filter"]}, indent=1))
    if shortfall:
        print(f"SHORTFALL: {shortfall}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("download", "build"))
    ap.add_argument("--raw", type=Path, default=Path("data/mathcode/raw"))
    ap.add_argument("--out", type=Path, default=Path("data/mathcode/prompts"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train", type=int, default=10000, help="train prompts, half math and half code")
    ap.add_argument("--val", type=int, default=500)
    ap.add_argument("--mbpp-val", type=int, default=25)
    ap.add_argument("--magicoder-langs", default="python", help="comma list of Magicoder 'lang' values, or 'all'")
    ap.add_argument("--shingle", type=int, default=50,
                    help="gram length for the eval-overlap check (50: shorter grams hit shared boilerplate "
                         "such as 'Write a python function to ...' or 'Express your answer as a common fraction')")
    args = ap.parse_args()
    download(args.raw) if args.step == "download" else build(args)


if __name__ == "__main__":
    main()
