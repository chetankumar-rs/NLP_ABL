from __future__ import annotations

import pandas as pd

from emolingua.data.emoji_utils import as_list


def context_summary(records: pd.DataFrame, *, emoji: str, lang: str | None = None) -> dict:
    frame = records.loc[
        records["emoji_base"].map(lambda values: emoji in as_list(values))
    ]
    if lang:
        frame = frame.loc[frame["lang"].eq(lang)]
    counts = {
        "congruent": 0,
        "incongruent": 0,
        "text_neutral": 0,
        "emoji_only": 0,
        "unavailable": 0,
    }
    for _, row in frame.iterrows():
        text_only = row.get("sent_pred_noemoji")
        with_emoji = row.get("sent_pred")
        if row.get("emoji_only", False):
            category = "emoji_only"
        elif (
            text_only is None
            or with_emoji is None
            or pd.isna(text_only)
            or pd.isna(with_emoji)
        ):
            category = "unavailable"
        elif text_only in (None, "neutral") or pd.isna(text_only):
            category = "text_neutral"
        elif with_emoji == text_only:
            category = "congruent"
        else:
            category = "incongruent"
        counts[category] += 1
    return {"emoji": emoji, "lang": lang, "n": len(frame), **counts}
