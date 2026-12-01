"""Quantitative check of a generated response file.

    python -m bpd.gen.check_responses data/responses/train.jsonl

Per language: count, response-token p50/p90, share truncated at the token limit,
share of empty responses, share still containing a "<think>" block, and share
whose response passes the script check for the expected language (translation
prompts expect the target language).
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict

from ..data.text_utils import script_matches


def main() -> None:
    rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
    by = defaultdict(list)
    for r in rows:
        by[r["lang"]].append(r)
    print(f"{len(rows)} responses")
    print(f"{'lang':<5}{'n':>6}{'tok_p50':>9}{'tok_p90':>9}{'trunc%':>8}{'empty%':>8}{'think%':>8}{'script_ok%':>11}")
    for lang, rs in sorted(by.items()):
        toks = sorted(r["response_tokens"] for r in rs)
        n = len(rs)
        trunc = sum(r["finish_reason"] == "length" for r in rs)
        empty = sum(not r["response"].strip() for r in rs)
        think = sum("<think>" in r["response"] for r in rs)
        ok = sum(script_matches(r["meta"].get("target_lang", lang), r["response"]) for r in rs if r["response"].strip())
        print(f"{lang:<5}{n:>6}{int(statistics.median(toks)):>9}{toks[int(0.9 * (n - 1))]:>9}"
              f"{100 * trunc / n:>8.1f}{100 * empty / n:>8.1f}{100 * think / n:>8.1f}{100 * ok / n:>11.1f}")


if __name__ == "__main__":
    main()
