"""Pure text helpers (standard library only, unit-tested without data)."""

from __future__ import annotations

import hashlib
import re
import unicodedata

_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    """NFKC, lower case, whitespace collapsed. The key for exact deduplication."""
    return _WS.sub(" ", unicodedata.normalize("NFKC", text)).strip().lower()


def stable_rank(seed: int, key: str) -> str:
    """Deterministic sort key: the same seed and id give the same order on every machine."""
    return hashlib.sha1(f"{seed}:{key}".encode("utf-8")).hexdigest()


def sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------------------
# script profile
# --------------------------------------------------------------------------------------
def _block(ch: str) -> str:
    o = ord(ch)
    if 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF or 0xF900 <= o <= 0xFAFF:
        return "han"
    if 0x3040 <= o <= 0x30FF or 0x31F0 <= o <= 0x31FF:
        return "kana"
    if 0xAC00 <= o <= 0xD7AF or 0x1100 <= o <= 0x11FF or 0x3130 <= o <= 0x318F:
        return "hangul"
    if 0x0600 <= o <= 0x06FF or 0x0750 <= o <= 0x077F or 0x08A0 <= o <= 0x08FF:
        return "arabic"
    if 0x0400 <= o <= 0x04FF:
        return "cyrillic"
    if ch.isascii() or 0x00C0 <= o <= 0x024F or 0x1E00 <= o <= 0x1EFF:
        return "latin"
    return "other"


_VI_LETTERS = set("ăâđêôơưĂÂĐÊÔƠƯ")
_VI_MARKS = {"̉", "̣"}  # hook above, dot below: Vietnamese tone marks


def script_profile(text: str) -> dict[str, float]:
    """Share of each script among the letters of ``text``, plus a Vietnamese-mark share."""
    counts: dict[str, int] = {}
    letters = 0
    for ch in text:
        if unicodedata.category(ch).startswith("L"):
            letters += 1
            b = _block(ch)
            counts[b] = counts.get(b, 0) + 1
    vi = sum(1 for ch in text if ch in _VI_LETTERS)
    vi += sum(1 for ch in unicodedata.normalize("NFD", text) if ch in _VI_MARKS)
    prof = {k: v / letters for k, v in counts.items()} if letters else {}
    prof["vi_marks"] = vi / letters if letters else 0.0
    prof["letters"] = float(letters)
    return prof


def script_matches(lang: str, text: str) -> bool:
    """Cheap check that a prompt labelled ``lang`` is written in that language's script.

    Thresholds are loose on purpose: prompts often embed code or English terms.
    Latin-script languages (en/es/fr/de) cannot be told apart by script, so for them
    this only rejects text written mostly in another script; the source label decides.
    """
    p = script_profile(text)
    if p["letters"] < 5:
        return False
    g = p.get
    foreign_cjk = g("han", 0) + g("kana", 0) + g("hangul", 0)
    if lang == "zh":
        return g("han", 0) >= 0.3 and g("kana", 0) < 0.02 and g("hangul", 0) < 0.02
    if lang == "ja":
        return g("kana", 0) >= 0.05 and g("kana", 0) + g("han", 0) >= 0.3
    if lang == "ko":
        return g("hangul", 0) >= 0.3
    if lang == "ar":
        return g("arabic", 0) >= 0.3
    if lang == "ru":
        return g("cyrillic", 0) >= 0.3
    if lang == "vi":
        return g("latin", 0) >= 0.5 and p["vi_marks"] >= 0.03
    if lang in ("en", "es", "fr", "de"):
        return (g("latin", 0) >= 0.7 and foreign_cjk < 0.05 and g("cyrillic", 0) < 0.05
                and g("arabic", 0) < 0.05 and p["vi_marks"] < 0.01)
    raise ValueError(f"unknown language {lang!r}")


# --------------------------------------------------------------------------------------
# eval leakage
# --------------------------------------------------------------------------------------
SHINGLE = 30


def shingles(text: str, k: int = SHINGLE) -> set[str]:
    """Character k-grams of the normalized text with all whitespace removed.

    Character grams work the same for spaced and unspaced scripts. A text shorter
    than k contributes itself as one gram.
    """
    t = _WS.sub("", normalize(text))
    if len(t) <= k:
        return {t} if t else set()
    return {t[i:i + k] for i in range(len(t) - k + 1)}


def leaks(text: str, eval_grams: set[str], k: int = SHINGLE) -> bool:
    """True if ``text`` shares any k-gram with the eval prompts (or contains a short eval prompt)."""
    t = _WS.sub("", normalize(text))
    if not t:
        return False
    if len(t) <= k:
        return t in eval_grams
    return any(t[i:i + k] in eval_grams for i in range(len(t) - k + 1))
