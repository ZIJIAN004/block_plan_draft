"""Unit tests for the prompt builder (standard library only; no downloads, no pyarrow).

    python -m unittest discover -s tests
"""

import unittest

from bpd.data import build_prompts as bp
from bpd.data.langs import LANGS, WMT_EVAL_DIRECTIONS
from bpd.data.text_utils import leaks, normalize, script_matches, shingles


class ScriptTest(unittest.TestCase):
    def test_each_language_accepts_its_own_text(self):
        samples = {
            "en": "Please explain how a transformer language model works.",
            "zh": "请解释一下变压器语言模型是如何工作的。",
            "es": "Explícame cómo funciona un modelo de lenguaje.",
            "fr": "Explique-moi comment fonctionne un modèle de langue.",
            "de": "Erkläre mir, wie ein Sprachmodell funktioniert.",
            "ru": "Объясни, как работает языковая модель.",
            "ja": "言語モデルがどのように動作するか説明してください。",
            "ko": "언어 모델이 어떻게 작동하는지 설명해 주세요.",
            "ar": "اشرح لي كيف يعمل نموذج اللغة.",
            "vi": "Hãy giải thích mô hình ngôn ngữ hoạt động như thế nào.",
        }
        for lang, text in samples.items():
            self.assertTrue(script_matches(lang, text), lang)

    def test_mislabelled_text_is_rejected(self):
        self.assertFalse(script_matches("zh", "Please explain this in English only."))
        self.assertFalse(script_matches("zh", "言語モデルがどのように動作するか説明してください。"))  # kana -> ja
        self.assertFalse(script_matches("ja", "请解释一下语言模型。"))                              # no kana
        self.assertFalse(script_matches("en", "Объясни, как работает языковая модель."))
        self.assertFalse(script_matches("en", "Hãy giải thích mô hình ngôn ngữ hoạt động như thế nào."))
        self.assertFalse(script_matches("vi", "Please explain how this works in detail."))
        self.assertFalse(script_matches("ko", "123 456 !!!"))

    def test_code_heavy_chinese_prompt_passes(self):
        text = "帮我看看这段代码为什么报错：def f(x): return x + 1，调用时提示类型错误怎么办"
        self.assertTrue(script_matches("zh", text))


class LeakTest(unittest.TestCase):
    def test_shared_long_gram_leaks(self):
        q = "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning."
        grams = shingles(q)
        self.assertTrue(leaks("Hi! " + q + " Please answer.", grams))
        self.assertTrue(leaks(q.upper().replace(" ", "  "), grams))  # case and spacing do not hide it
        self.assertFalse(leaks("Tell me about ducks and eggs in general.", grams))

    def test_short_eval_prompt_matches_only_itself(self):
        grams = shingles("Write a haiku.")
        self.assertTrue(leaks("write a  HAIKU.", grams))
        self.assertFalse(leaks("Write a haiku about the sea, please, in five lines.", grams))

    def test_normalize(self):
        self.assertEqual(normalize("  Ｈｅｌｌｏ\n\tWorld "), "hello world")


def wmt_rows(n_docs=40, segs=3):
    rows, sid = [], 0
    for d in range(n_docs):
        for _ in range(segs):
            sid += 1
            rows.append({"document_id": f"doc{d}", "segment_id": sid, "is_bad_source": False,
                         "domain": "news", "source": f"English source sentence number {sid} here.",
                         "target": f"目标句子编号{sid}在这里，这是一个比较长的中文句子。"})
    return rows


class WmtSplitTest(unittest.TestCase):
    def test_document_split_is_disjoint_and_shared_by_pairs(self):
        wmt = {"zh": wmt_rows()}
        train = bp.mt_candidates(42, "zh", wmt, 0.3, 10)
        train_ids = {c[1].split(":")[-1] for c in train}
        eval_ids = {str(r["segment_id"]) for r in wmt["zh"] if bp.is_eval_doc(42, r["document_id"], 0.3)}
        self.assertTrue(train_ids)
        self.assertTrue(eval_ids)
        self.assertFalse(train_ids & eval_ids)
        self.assertEqual(len(train_ids) + len(eval_ids), len(wmt["zh"]))

    def test_english_bucket_translates_into_english(self):
        wmt = {"zh": wmt_rows(5)}
        for _, rid, src, tgt, text in bp.mt_candidates(42, "en", wmt, 0.0, 10):
            self.assertEqual((src, tgt), ("zh", "en"))
            self.assertTrue(rid.startswith("wmt:zh-en:"))
            self.assertTrue(script_matches("zh", text))

    def test_eval_directions_exist(self):
        for src, tgt in WMT_EVAL_DIRECTIONS:
            other = tgt if src == "en" else src
            self.assertIsNotNone(LANGS[other].wmt)


class FilterTest(unittest.TestCase):
    def test_duplicate_prefix_cap_and_leak(self):
        filt = bp.Filter(eval_grams=shingles("the secret eval question that must never appear in training"),
                         prefix_cap=2)
        base = "As a prompt generator for a generative AI called Midjourney, you will create image prompts "
        self.assertTrue(filt.accept("en", "wildchat", base + "about cats."))
        self.assertFalse(filt.accept("en", "wildchat", base + "about cats."))         # exact duplicate
        self.assertTrue(filt.accept("en", "wildchat", base + "about dogs."))
        self.assertFalse(filt.accept("en", "wildchat", base + "about birds."))        # third of one template
        self.assertFalse(filt.accept("en", "wildchat",
                                     "Answer: the secret eval question that must never appear in training"))
        self.assertFalse(filt.accept("zh", "wildchat", "This is English, not Chinese at all."))
        self.assertEqual(filt.rejected[("en", "wildchat", "duplicate")], 1)
        self.assertEqual(filt.rejected[("en", "wildchat", "prefix_cap")], 1)
        self.assertEqual(filt.rejected[("en", "wildchat", "eval_leak")], 1)
        self.assertEqual(filt.rejected[("zh", "wildchat", "script")], 1)

    def test_fill_respects_quota_and_order(self):
        filt = bp.Filter(eval_grams=set(), prefix_cap=5)
        pool = sorted((bp.rank_int(42, f"id{i}"), f"id{i}", f"Distinct English prompt number {i} for testing.")
                      for i in range(20))
        used = set()
        got = bp.fill(pool, 5, "en", "wildchat", filt, used)
        self.assertEqual([r["id"] for r in got], [p[1] for p in pool[:5]])
        self.assertEqual(bp.fill(pool, 0, "en", "wildchat", filt, used), [])
        more = bp.fill(pool, 3, "en", "wildchat", filt, used)
        self.assertEqual([r["id"] for r in more], [p[1] for p in pool[5:8]])

    def test_selection_is_deterministic(self):
        self.assertEqual(bp.rank_int(42, "x"), bp.rank_int(42, "x"))
        self.assertNotEqual(bp.rank_int(42, "x"), bp.rank_int(43, "x"))


class ResumeSalvageTest(unittest.TestCase):
    def test_salvage_drops_truncated_tail_only(self):
        import json, tempfile
        from pathlib import Path
        from bpd.gen.generate import salvage_ids

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "out.jsonl"
            p.write_text('{"id": "a"}\n{"id": "b"}\n{"id": "trunc', encoding="utf-8")
            self.assertEqual(salvage_ids(p), {"a", "b"})
            self.assertEqual([json.loads(s)["id"] for s in p.read_text("utf-8").splitlines()], ["a", "b"])
            self.assertTrue(p.read_text("utf-8").endswith("\n"))


if __name__ == "__main__":
    unittest.main()
