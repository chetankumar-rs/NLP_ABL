from __future__ import annotations

from functools import lru_cache
import unicodedata

_SCRIPT_RANGES = {
    "devanagari": (0x0900, 0x097F),
    "kannada": (0x0C80, 0x0CFF),
    "tamil": (0x0B80, 0x0BFF),
    "malayalam": (0x0D00, 0x0D7F),
}


def detect_script(text: str) -> str:
    counts = {
        name: sum(start <= ord(char) <= end for char in text)
        for name, (start, end) in _SCRIPT_RANGES.items()
    }
    active = [name for name, count in counts.items() if count]
    latin_count = sum(
        unicodedata.name(char, "").startswith("LATIN") for char in text if char.isalpha()
    )
    alpha_count = sum(char.isalpha() for char in text)
    other_count = alpha_count - latin_count - sum(counts.values())
    has_latin = latin_count > 0
    has_other = other_count > 0
    if (
        len(active) > 1
        or (active and has_latin)
        or (has_latin and has_other)
        or (active and has_other)
    ):
        return "mixed"
    if active:
        return active[0]
    if has_latin:
        return "latin"
    if has_other:
        return "other"
    return "unknown"


def _dominant_indic_script(text: str) -> str | None:
    counts = {
        name: sum(start <= ord(char) <= end for char in text)
        for name, (start, end) in _SCRIPT_RANGES.items()
    }
    return max(counts, key=counts.get) if max(counts.values(), default=0) else None


@lru_cache(maxsize=1)
def _language_detector():
    from langid.langid import LanguageIdentifier, model

    return LanguageIdentifier.from_modelstring(model, norm_probs=True)


def detect_language(text: str) -> str | None:
    if not text.strip():
        return None
    script = _dominant_indic_script(text) or detect_script(text)
    script_map = {
        "devanagari": "hi",
        "kannada": "kn",
        "tamil": "ta",
        "malayalam": "ml",
    }
    if script in script_map:
        return script_map[script]
    if sum(char.isalpha() for char in text) < 15:
        return None
    language, confidence = _language_detector().classify(text)
    return language if confidence >= 0.6 else None
