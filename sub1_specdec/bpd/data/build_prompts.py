"""Build the train / val / eval prompt sets from the files of ``bpd.data.download``.

    python -m bpd.data.build_prompts --raw data/raw --out data/prompts

Only prompts are produced. Responses are generated later by the target model
(Qwen3-4B), because the drafter must imitate the target's own outputs.

Eval (built first; every training prompt is checked against it):
  arena_<lang>   m-ArenaHard, open-ended hard prompts, all ten languages
  mgsm_<lang>    MGSM math word problems (en zh es fr de ru ja)
  wmt_<src>-<tgt> wmt24pp translation, directions in ``langs.WMT_EVAL_DIRECTIONS``
  ``--eval-per-set`` items each (default 80).

Train / val, per language (default 2000 train + 50 val):
  mt        ``--mt-per-lang`` translation prompts from wmt24pp documents that are not
            in the eval split (en -> lang; for English: lang -> en)
  aya       up to ``--aya-per-lang`` human-written Aya prompts
  wildchat  the rest from first user turns of WildChat-1M; if WildChat runs out,
            more Aya; any remaining gap is reported in stats.json, never padded

Filters, in order, on every training candidate:
  source label in our ten languages; WildChat toxic/redacted rows dropped;
  ``--min-chars`` <= length <= ``--max-chars``; script matches the label
  (``text_utils.script_matches``); exact duplicate (normalized) anywhere dropped;
  at most ``--prefix-cap`` prompts per identical 64-character opening (WildChat
  has large families of templated prompts); no shared 30-character gram with any
  eval payload.

Selection is a deterministic hash order of (seed, id), so the same raw files and
seed give the same sets on any machine.
"""

from __future__ import annotations

import argparse
import heapq
import json
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .langs import AYA_TO_CODE, LANGS, WILDCHAT_TO_CODE, WMT_EVAL_DIRECTIONS
from .text_utils import leaks, normalize, script_matches, sha1, shingles, stable_rank

PREFIX_CHARS = 64
WILDCHAT_POOL_CAP = 40000  # ranked WildChat candidates kept per language before the lazy filters


def rank_int(seed: int, key: str) -> int:
    return int(stable_rank(seed, key)[:15], 16)


def translation_prompt(src: str, tgt: str, text: str) -> str:
    return (f"Translate the following {LANGS[src].name} text into {LANGS[tgt].name}. "
            f"Output only the translation.\n\n{text}")


def record(rid: str, source: str, lang: str, task: str, prompt: str, **meta) -> dict:
    return {"id": rid, "source": source, "lang": lang, "task": task,
            "messages": [{"role": "user", "content": prompt}], "meta": meta}


# --------------------------------------------------------------------------------------
# readers
# --------------------------------------------------------------------------------------
def read_parquet(path: Path, columns: list[str]) -> list[dict]:
    import pyarrow.parquet as pq
    return pq.read_table(path, columns=columns).to_pylist()


def read_wmt(raw: Path) -> dict[str, list[dict]]:
    """pair -> usable rows (canary and rows flagged is_bad_source removed)."""
    out = {}
    for l in LANGS.values():
        if not l.wmt:
            continue
        rows = [json.loads(s) for s in (raw / "wmt" / f"{l.wmt}.jsonl").read_text("utf-8").splitlines() if s.strip()]
        out[l.code] = [r for r in rows if not r["is_bad_source"] and r["domain"] != "canary"]
    return out


def is_eval_doc(seed: int, document_id: str, eval_share: float) -> bool:
    """Documents, not segments, are split, and the split is shared by every language pair:
    wmt24pp has the same English source segments in every pair file."""
    return rank_int(seed, f"wmtdoc:{document_id}") / 16 ** 15 < eval_share


def wildchat_pools(raw: Path, seed: int, min_chars: int, max_chars: int) -> dict[str, list[tuple[int, str, str]]]:
    """lang -> up to WILDCHAT_POOL_CAP (rank, id, first user turn), lowest rank first."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    pools: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
    shards = sorted((raw / "wildchat" / "data").glob("train-*.parquet"))
    if not shards:
        raise FileNotFoundError(f"no WildChat shards under {raw / 'wildchat' / 'data'}")
    wanted = pa.array(list(WILDCHAT_TO_CODE))
    for shard in shards:
        t = pq.read_table(shard, columns=["conversation_hash", "conversation", "language", "toxic", "redacted"])
        mask = pc.and_(pc.is_in(t["language"], value_set=wanted),
                       pc.and_(pc.invert(t["toxic"]), pc.invert(t["redacted"])))
        t = t.filter(mask)
        hashes, langs = t["conversation_hash"].to_pylist(), t["language"].to_pylist()
        for h, lang_name, conv in zip(hashes, langs, t["conversation"].to_pylist()):
            if not conv or conv[0].get("role") != "user":
                continue
            text = conv[0].get("content") or ""
            if not (min_chars <= len(text.strip()) <= max_chars):
                continue
            code = WILDCHAT_TO_CODE[lang_name]
            pools[code].append((rank_int(seed, f"wildchat:{h}"), f"wildchat:{h}", text))
        for code in pools:
            if len(pools[code]) > WILDCHAT_POOL_CAP:
                pools[code] = heapq.nsmallest(WILDCHAT_POOL_CAP, pools[code])
        print(f"  {shard.name}: pool sizes {dict(sorted((k, len(v)) for k, v in pools.items()))}", flush=True)
    return {k: sorted(v) for k, v in pools.items()}


def aya_pools(raw: Path, seed: int, min_chars: int, max_chars: int) -> dict[str, list[tuple[int, str, str]]]:
    pools: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
    for r in read_parquet(raw / "aya" / "data" / "train-00000-of-00001.parquet", ["inputs", "language"]):
        code = AYA_TO_CODE.get(r["language"])
        text = r["inputs"] or ""
        if code and min_chars <= len(text.strip()) <= max_chars:
            rid = f"aya:{sha1(text)}"
            pools[code].append((rank_int(seed, rid), rid, text))
    return {k: sorted(v) for k, v in pools.items()}


# --------------------------------------------------------------------------------------
# eval
# --------------------------------------------------------------------------------------
def build_eval(raw: Path, seed: int, n: int, wmt: dict[str, list[dict]], eval_share: float) -> dict[str, list[dict]]:
    sets: dict[str, list[dict]] = {}

    def take(items: list[tuple[int, dict]]) -> list[dict]:
        return [r for _, r in sorted(items, key=lambda x: x[0])[:n]]

    for l in LANGS.values():
        rows = read_parquet(raw / "arena" / l.arena / "test-00000-of-00001.parquet", ["question_id", "prompt"])
        sets[f"arena_{l.code}"] = take([
            (rank_int(seed, f"arena:{l.code}:{r['question_id']}"),
             record(f"arena:{l.code}:{r['question_id']}", "m-arenahard", l.code, "arena", r["prompt"],
                    payload=r["prompt"])) for r in rows])
        if l.mgsm:
            rows = read_parquet(raw / "mgsm" / l.mgsm / "test-00000-of-00001.parquet", ["question", "answer_number"])
            sets[f"mgsm_{l.code}"] = take([
                (rank_int(seed, f"mgsm:{l.code}:{i}"),
                 record(f"mgsm:{l.code}:{i}", "mgsm", l.code, "math", r["question"],
                        payload=r["question"], answer_number=r["answer_number"])) for i, r in enumerate(rows)])

    for src, tgt in WMT_EVAL_DIRECTIONS:
        other = tgt if src == "en" else src
        items = []
        for r in wmt[other]:
            if not is_eval_doc(seed, r["document_id"], eval_share):
                continue
            text, ref = (r["source"], r["target"]) if src == "en" else (r["target"], r["source"])
            rid = f"wmt:{src}-{tgt}:{r['segment_id']}"
            # ``lang`` is the response language, as for the training translation prompts
            items.append((rank_int(seed, rid), record(rid, "wmt24pp", tgt, "translation",
                                                       translation_prompt(src, tgt, text),
                                                       payload=text, reference=ref, source_lang=src,
                                                       target_lang=tgt)))
        sets[f"wmt_{src}-{tgt}"] = take(items)
    return sets


# --------------------------------------------------------------------------------------
# train / val
# --------------------------------------------------------------------------------------
@dataclass
class Filter:
    eval_grams: set[str]
    prefix_cap: int
    seen: set[str] = field(default_factory=set)
    prefixes: Counter = field(default_factory=Counter)
    rejected: Counter = field(default_factory=Counter)

    def accept(self, lang: str, source: str, text: str, payload: str | None = None) -> bool:
        """Lazy filters, cheapest first. ``payload`` is the part checked for script and
        leakage when the prompt wraps it in an instruction (translation)."""
        body = text if payload is None else payload
        if not script_matches(lang, body):
            self.rejected[(lang, source, "script")] += 1
            return False
        key = normalize(text)
        if key in self.seen:
            self.rejected[(lang, source, "duplicate")] += 1
            return False
        prefix = key[:PREFIX_CHARS]
        if payload is None and self.prefixes[prefix] >= self.prefix_cap:
            self.rejected[(lang, source, "prefix_cap")] += 1
            return False
        if leaks(body, self.eval_grams):
            self.rejected[(lang, source, "eval_leak")] += 1
            return False
        self.seen.add(key)
        self.prefixes[prefix] += 1
        return True


def fill(pool: list[tuple[int, str, str]], quota: int, lang: str, source: str, filt: Filter,
         used: set[str]) -> list[dict]:
    out = []
    for _, rid, text in pool:
        if len(out) >= quota:
            break
        if rid in used:
            continue
        if filt.accept(lang, source, text):
            used.add(rid)
            out.append(record(rid, source, lang, "chat", text))
    return out


def mt_candidates(seed: int, lang: str, wmt: dict[str, list[dict]], eval_share: float,
                  min_chars: int) -> list[tuple[int, str, str, str, str]]:
    """(rank, id, src, tgt, payload) for translation prompts outside the eval documents."""
    out = []
    pairs = [lang] if lang != "en" else [c for c in wmt]
    for other in pairs:
        for r in wmt[other]:
            if is_eval_doc(seed, r["document_id"], eval_share):
                continue
            if lang == "en":   # other -> en, the other language's text is the source
                src, tgt, text = other, "en", r["target"]
            else:              # en -> lang
                src, tgt, text = "en", lang, r["source"]
            if len(text.strip()) < min_chars:
                continue
            rid = f"wmt:{src}-{tgt}:{r['segment_id']}"
            out.append((rank_int(seed, rid), rid, src, tgt, text))
    return sorted(out)


def build_train(args, wmt, eval_sets) -> tuple[list[dict], list[dict], dict]:
    eval_grams: set[str] = set()
    for recs in eval_sets.values():
        for r in recs:
            eval_grams |= shingles(r["meta"]["payload"])
    filt = Filter(eval_grams, args.prefix_cap)

    print("reading Aya ...", flush=True)
    aya = aya_pools(args.raw, args.seed, args.min_chars, args.max_chars)
    print("reading WildChat ...", flush=True)
    wild = wildchat_pools(args.raw, args.seed, args.min_chars, args.max_chars)

    need = args.per_lang + args.val_per_lang
    train, val, shortfall, pool_sizes = [], [], {}, {}
    for code in LANGS:
        used: set[str] = set()
        chosen: list[dict] = []
        # 1. translation
        for _, rid, src, tgt, text in mt_candidates(args.seed, code, wmt, args.eval_share, args.min_chars):
            if len(chosen) >= min(args.mt_per_lang, need):
                break
            prompt = translation_prompt(src, tgt, text)
            if filt.accept(src, "wmt24pp", prompt, payload=text):
                chosen.append(record(rid, "wmt24pp", code, "translation", prompt, source_lang=src, target_lang=tgt))
        # 2. Aya, 3. WildChat, 4. more Aya if WildChat ran out
        chosen += fill(aya.get(code, []), min(args.aya_per_lang, need - len(chosen)), code, "aya", filt, used)
        chosen += fill(wild.get(code, []), need - len(chosen), code, "wildchat", filt, used)
        chosen += fill(aya.get(code, []), need - len(chosen), code, "aya", filt, used)
        pool_sizes[code] = {"aya": len(aya.get(code, [])), "wildchat_ranked": len(wild.get(code, []))}
        if len(chosen) < need:
            shortfall[code] = need - len(chosen)
        # stratified val: the first val_per_lang in a second hash order
        chosen.sort(key=lambda r: stable_rank(args.seed, "split:" + r["id"]))
        val += chosen[:args.val_per_lang]
        train += chosen[args.val_per_lang:]
        print(f"  {code}: {len(chosen)}/{need} chosen", flush=True)

    rejected = defaultdict(dict)
    for (lang, source, why), n in sorted(filt.rejected.items()):
        rejected[f"{lang}/{source}"][why] = n
    return train, val, {"shortfall": shortfall, "pools": pool_sizes, "rejected": dict(rejected)}


# --------------------------------------------------------------------------------------
# stats and output
# --------------------------------------------------------------------------------------
def length_stats(recs: list[dict]) -> dict:
    n = sorted(len(r["messages"][0]["content"]) for r in recs)
    if not n:
        return {}
    return {"n": len(n), "chars_p50": int(statistics.median(n)), "chars_p90": n[int(0.9 * (len(n) - 1))],
            "chars_max": n[-1]}


def summarize(split: list[dict]) -> dict:
    by = defaultdict(Counter)
    for r in split:
        by[r["lang"]][r["source"]] += 1
    return {lang: {"total": sum(c.values()), **dict(c), **{"len": length_stats([r for r in split if r["lang"] == lang])}}
            for lang, c in sorted(by.items())}


def write_jsonl(path: Path, recs: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("data/prompts"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--per-lang", type=int, default=2000, help="train prompts per language")
    ap.add_argument("--val-per-lang", type=int, default=50)
    ap.add_argument("--mt-per-lang", type=int, default=200)
    ap.add_argument("--aya-per-lang", type=int, default=600)
    ap.add_argument("--eval-per-set", type=int, default=80)
    ap.add_argument("--eval-share", type=float, default=0.3, help="share of wmt24pp documents held out for eval")
    ap.add_argument("--min-chars", type=int, default=10)
    ap.add_argument("--max-chars", type=int, default=4000)
    ap.add_argument("--prefix-cap", type=int, default=2)
    args = ap.parse_args()

    wmt = read_wmt(args.raw)
    print("building eval ...", flush=True)
    eval_sets = build_eval(args.raw, args.seed, args.eval_per_set, wmt, args.eval_share)
    train, val, info = build_train(args, wmt, eval_sets)

    write_jsonl(args.out / "train.jsonl", train)
    write_jsonl(args.out / "val.jsonl", val)
    for name, recs in eval_sets.items():
        write_jsonl(args.out / "eval" / f"{name}.jsonl", recs)

    manifest = args.raw / "manifest.json"
    stats = {
        "args": {k: str(v) for k, v in vars(args).items()},
        "raw_manifest": json.loads(manifest.read_text("utf-8")) if manifest.exists() else None,
        "train": summarize(train), "val": summarize(val),
        "eval": {k: len(v) for k, v in eval_sets.items()},
        **info,
    }
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), "utf-8")

    print(f"\ntrain {len(train)}  val {len(val)}  eval sets {len(eval_sets)} -> {args.out}")
    print(f"{'lang':<5}{'total':>7}{'wildchat':>10}{'aya':>6}{'wmt':>6}{'p50':>6}{'p90':>7}")
    for lang, s in stats["train"].items():
        print(f"{lang:<5}{s['total']:>7}{s.get('wildchat', 0):>10}{s.get('aya', 0):>6}{s.get('wmt24pp', 0):>6}"
              f"{s['len'].get('chars_p50', 0):>6}{s['len'].get('chars_p90', 0):>7}")
    if info["shortfall"]:
        print(f"SHORTFALL (prompts missing per language): {info['shortfall']}")


if __name__ == "__main__":
    main()
