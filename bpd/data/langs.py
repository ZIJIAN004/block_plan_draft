"""The ten languages of the study and where each one lives in every source.

Labels were checked against the Hugging Face dataset viewer on 2026-12-01:
WildChat-1M ``language`` names, Aya ``language`` names, m-ArenaHard and MGSM
config folders, and the google/wmt24pp file names. ``None`` means the source
has no data for that language.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Lang:
    code: str             # our code, used in every output file
    name: str             # English name, used in translation instructions
    wildchat: str         # WildChat-1M ``language`` value
    aya: tuple[str, ...]  # Aya ``language`` values
    mgsm: str | None      # juletxara/mgsm config folder
    arena: str            # CohereLabs/m-ArenaHard config folder
    wmt: str | None       # google/wmt24pp pair (en -> this language)


LANGS: dict[str, Lang] = {l.code: l for l in [
    Lang("en", "English", "English", ("English",), "en", "en", None),
    Lang("zh", "Chinese", "Chinese", ("Simplified Chinese",), "zh", "zh", "en-zh_CN"),
    Lang("es", "Spanish", "Spanish", ("Spanish",), "es", "es", "en-es_MX"),
    Lang("fr", "French", "French", ("French",), "fr", "fr", "en-fr_FR"),
    Lang("de", "German", "German", ("German",), "de", "de", "en-de_DE"),
    Lang("ru", "Russian", "Russian", ("Russian",), "ru", "ru", "en-ru_RU"),
    Lang("ja", "Japanese", "Japanese", ("Japanese",), "ja", "ja", "en-ja_JP"),
    Lang("ko", "Korean", "Korean", ("Korean",), None, "ko", "en-ko_KR"),
    Lang("ar", "Arabic", "Arabic", ("Standard Arabic",), None, "ar", "en-ar_SA"),
    Lang("vi", "Vietnamese", "Vietnamese", ("Vietnamese",), None, "vi", "en-vi_VN"),
]}

WILDCHAT_TO_CODE = {l.wildchat: l.code for l in LANGS.values()}
AYA_TO_CODE = {name: l.code for l in LANGS.values() for name in l.aya}

# Translation directions in the eval set: (source code, target code).
WMT_EVAL_DIRECTIONS = (("en", "zh"), ("zh", "en"), ("en", "ja"), ("en", "ar"))
