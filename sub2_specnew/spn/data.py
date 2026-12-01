"""Prompt sets of sub1_specdec (``../sub1_specdec/data/prompts``), read as-is."""

from __future__ import annotations

import json
from pathlib import Path

DEFAULT_PROMPTS = Path(__file__).resolve().parents[2] / "sub1_specdec" / "data" / "prompts"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(s) for s in path.read_text("utf-8").splitlines() if s.strip()]


def group_of(set_name: str) -> str:
    """arena_en -> arena, mgsm_zh -> mgsm, wmt_en-zh -> wmt."""
    return set_name.split("_", 1)[0]


def load_eval(prompt_dir: Path, sets: list[str] | None, per_set: int) -> list[dict]:
    """First ``per_set`` records of every eval file whose name starts with one of ``sets``.

    The eval files are already in a seeded hash order, so the first records are a
    deterministic sample. Each record gets ``set`` = file stem.
    """
    files = sorted((prompt_dir / "eval").glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"no eval sets under {prompt_dir / 'eval'}; run sub1_specdec/scripts/prepare_data.sh")
    out = []
    for f in files:
        if sets and not any(f.stem.startswith(s) for s in sets):
            continue
        for r in read_jsonl(f)[:per_set]:
            out.append({**r, "set": f.stem})
    return out


def load_calib(prompt_dir: Path, split: str, n: int) -> list[dict]:
    """First ``n`` records of ``<split>.jsonl``, spread over languages by taking them round-robin."""
    recs = read_jsonl(prompt_dir / f"{split}.jsonl")
    by_lang: dict[str, list[dict]] = {}
    for r in recs:
        by_lang.setdefault(r["lang"], []).append(r)
    out, i = [], 0
    while len(out) < n and any(i < len(v) for v in by_lang.values()):
        for lang in sorted(by_lang):
            if i < len(by_lang[lang]) and len(out) < n:
                out.append({**by_lang[lang][i], "set": f"calib_{lang}"})
        i += 1
    return out
