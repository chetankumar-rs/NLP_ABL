from __future__ import annotations

import re
import unicodedata

import emoji
import regex

_SKIN_TONES = regex.compile(r"[\U0001F3FB-\U0001F3FF]")
_VARIATION_SELECTORS = regex.compile(r"[\uFE0E\uFE0F]")

def as_list(value: object) -> list:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return list(value)
    if hasattr(value, "tolist"):
        converted = value.tolist()
        return converted if isinstance(converted, list) else [converted]
    return []


def extract_emojis(text: str) -> list[dict[str, object]]:
    """Return original emoji graphemes and normalized offsets in input order."""
    if not text:
        return []
    length = max(len(text), 1)
    return [
        {
            "emoji": item["emoji"],
            "start": item["match_start"],
            "end": item["match_end"],
            "position": item["match_start"] / length,
        }
        for item in emoji.emoji_list(text)
    ]


def base_emoji(value: str) -> str:
    """Collapse presentation and skin-tone variants without breaking ZWJ sequences."""
    return _VARIATION_SELECTORS.sub("", _SKIN_TONES.sub("", value))


def remove_emojis(text: str) -> str:
    return emoji.replace_emoji(text, replace="")


def normalise_text(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text))
    text = regex.sub(
        r"[\p{Cc}\p{Cf}]",
        lambda match: match.group() if match.group() in "\n\t\u200d\ufe0f" else " ",
        text,
    )
    text = re.sub(r"(?i)\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b", " <email> ", text)
    text = re.sub(r"(?i)\b(?:https?://|www\.)\S+", " http ", text)
    text = re.sub(r"(?<!\w)@[\w_]{1,30}", " @user ", text)
    text = re.sub(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)", " <phone> ", text)
    return re.sub(r"\s+", " ", text).strip()
