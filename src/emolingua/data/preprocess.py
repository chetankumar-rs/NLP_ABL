from __future__ import annotations

import hashlib
import logging
import re
from collections import defaultdict
from typing import Any

import pandas as pd
from rapidfuzz.fuzz import ratio

from emolingua.data.emoji_utils import (
    base_emoji,
    extract_emojis,
    normalise_text,
    remove_emojis,
)
from emolingua.data.lid import detect_language, detect_script

logger = logging.getLogger(__name__)
_SENTIMENT_MAP = {
    "negative": "negative",
    "neg": "negative",
    "neutral": "neutral",
    "neu": "neutral",
    "positive": "positive",
    "pos": "positive",
    "unknown state": "neutral",
}


def map_sentiment_label(value: Any) -> str | None:
    if value is None or isinstance(value, (list, tuple, dict)):
        return None
    if pd.isna(value):
        return None
    return _SENTIMENT_MAP.get(str(value).strip().lower())


def _uid(source: str, language: str, text: str) -> str:
    digest = hashlib.sha256(f"{language}\0{text}".encode("utf-8")).hexdigest()[:20]
    return f"{source}_{digest}"


def _remove_near_duplicates(frame: pd.DataFrame, threshold: int = 95) -> pd.Series:
    """Compare only same-language, similar-length, same-prefix candidate rows."""
    keep = pd.Series(True, index=frame.index)
    buckets: dict[tuple[str, int, str], list[str]] = defaultdict(list)
    for index, row in frame.iterrows():
        text = row["text_clean"].casefold()
        if not text:
            keep.loc[index] = False
            continue
        key = (str(row["lang"]), len(text) // 20, text[:8])
        candidates = buckets[key]
        if any(ratio(text, candidate) >= threshold for candidate in candidates):
            keep.loc[index] = False
        else:
            candidates.append(text)
    return keep


def preprocess_records(
    records: pd.DataFrame,
    *,
    source: str = "upload",
    default_language: str | None = None,
    near_deduplicate: bool = True,
    filter_records: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Normalize records while retaining gold labels separately from predictions."""
    if "text" not in records.columns and "text_raw" not in records.columns:
        raise ValueError("Input data must include a 'text' or 'text_raw' column.")
    before = len(records)
    frame = records.copy()
    raw_column = "text_raw" if "text_raw" in frame else "text"
    frame["text_raw"] = frame[raw_column].fillna("").astype(str)
    frame["text_clean"] = frame["text_raw"].map(normalise_text)
    frame["source"] = frame.get("source", pd.Series(source, index=frame.index)).fillna(source)
    frame["lang"] = frame.get(
        "lang",
        frame.get("language", pd.Series(default_language, index=frame.index)),
    )
    frame["lang"] = frame["lang"].replace(r"^\s*$", pd.NA, regex=True)
    if default_language is not None:
        frame["lang"] = frame["lang"].fillna(default_language)
    frame["lang"] = frame.apply(
        lambda row: str(row["lang"]).lower()
        if pd.notna(row["lang"])
        else detect_language(remove_emojis(row["text_clean"])) or "und",
        axis=1,
    )
    frame["lang_pred"] = frame["text_clean"].map(
        lambda value: detect_language(remove_emojis(value))
    )
    frame["lang_mismatch"] = frame.apply(
        lambda row: bool(row["lang_pred"] and row["lang_pred"] != row["lang"]), axis=1
    )
    frame["script"] = frame["text_clean"].map(detect_script)
    frame["emoji_details"] = frame["text_clean"].map(extract_emojis)
    frame["emojis"] = frame["emoji_details"].map(
        lambda values: [str(item["emoji"]) for item in values]
    )
    frame["emoji_base"] = frame["emojis"].map(
        lambda values: [base_emoji(value) for value in values]
    )
    frame["emoji_set"] = frame["emoji_base"].map(lambda values: list(dict.fromkeys(values)))
    frame["n_emoji"] = frame["emojis"].map(len)
    frame["emoji_pos"] = frame["emoji_details"].map(
        lambda values: [float(item["position"]) for item in values]
    )
    frame["text_noemoji"] = frame["text_clean"].map(remove_emojis).str.strip()
    frame["emoji_only"] = frame["text_noemoji"].map(
        lambda value: not value.strip()
    ) & frame["n_emoji"].gt(0)
    gold_values = frame["sent_gold_orig"].copy() if "sent_gold_orig" in frame else pd.Series(
        None, index=frame.index, dtype="object"
    )
    for column in ("sent_gold", "label"):
        if column in frame:
            gold_values = gold_values.where(gold_values.notna(), frame[column])
    frame["sent_gold_orig"] = gold_values
    frame["sent_gold"] = gold_values.map(map_sentiment_label)
    if "sent_gold_source" not in frame:
        frame["sent_gold_source"] = pd.Series(
            "dataset_gold", index=frame.index
        ).where(frame["sent_gold"].notna(), None)
    if "sent_pred_source" not in frame:
        frame["sent_pred_source"] = None
    if "sent_pred_noemoji_source" not in frame:
        frame["sent_pred_noemoji_source"] = None
    if "sent_gold_manual_source" not in frame:
        frame["sent_gold_manual_source"] = pd.Series(
            "manual", index=frame.index
        ).where(frame.get("sent_gold_manual", pd.Series(None, index=frame.index)).notna(), None)
    if "intent_gold_manual_source" not in frame:
        frame["intent_gold_manual_source"] = pd.Series(
            "manual", index=frame.index
        ).where(
            frame.get("intent_gold_manual", pd.Series(None, index=frame.index)).notna(),
            None,
        )
    frame["label_source"] = frame.get(
        "label_source",
        pd.Series("dataset_gold", index=frame.index).where(
            frame["sent_gold"].notna(), "unlabelled"
        ),
    )
    frame["split"] = frame.get("split", pd.Series("none", index=frame.index)).fillna("none")
    frame["uid"] = frame.apply(
        lambda row: str(row["uid"])
        if pd.notna(row.get("uid"))
        else _uid(row["source"], row["lang"], row["text_clean"]),
        axis=1,
    )

    after_normalization = len(frame)
    if filter_records:
        retweet = frame["text_clean"].str.match(r"(?i)^RT\s+@user\b", na=False)
        frame = frame.loc[~retweet].copy()
        after_retweets = len(frame)
        frame = frame.loc[frame["text_clean"].str.len().le(512)].copy()
        after_length = len(frame)
        frame["_dedup_key"] = frame["text_clean"].str.casefold()
        exact_duplicate = frame.duplicated(subset=["lang", "_dedup_key"], keep="first")
        frame = frame.loc[~exact_duplicate].copy()
        frame.drop(columns=["_dedup_key"], inplace=True)
        after_exact = len(frame)
        after_near = after_exact
        if near_deduplicate:
            frame = frame.loc[_remove_near_duplicates(frame)].copy()
            after_near = len(frame)
    else:
        after_retweets = after_length = after_exact = after_near = after_normalization
    if filter_records and not frame["split"].astype(str).ne("none").any():
        frame["split"] = _stratified_splits(frame)
    frame["text_eligible"] = frame["text_noemoji"].map(
        lambda value: len(re.sub(r"\W", "", value, flags=re.UNICODE)) >= 2
    )
    frame = frame.reset_index(drop=True)
    stats = {
        "rows_before": before,
        "rows_after_retweet_filter": after_retweets,
        "rows_after_length_filter": after_length,
        "rows_after_exact_dedup": after_exact,
        "rows_after_near_dedup": after_near,
        "rows_after": len(frame),
        "retweets_removed": after_normalization - after_retweets,
        "long_rows_removed": after_retweets - after_length,
        "near_duplicates_removed": after_exact - after_near,
        "emoji_rows": int(frame["n_emoji"].gt(0).sum()),
        "emoji_only_rows": int(frame["emoji_only"].sum()),
        "language_counts": frame["lang"].value_counts(dropna=False).to_dict(),
        "emoji_rates": frame.assign(has_emoji=frame["n_emoji"].gt(0))
        .groupby("lang")["has_emoji"]
        .mean()
        .fillna(0)
        .to_dict(),
    }
    logger.info("Preprocessing complete: %s", stats)
    return frame, stats


def _stratified_splits(frame: pd.DataFrame) -> pd.Series:
    import numpy as np

    splits = pd.Series("train", index=frame.index)
    rng = np.random.default_rng(42)
    strata = frame.groupby(["lang", "sent_gold"], dropna=False, sort=False).groups.values()
    for indices in strata:
        indices = list(indices)
        shuffled = rng.permutation(indices)
        count = len(shuffled)
        if count < 2:
            continue
        n_test = max(1, round(count * 0.1))
        n_val = max(1, round(count * 0.1)) if count >= 3 else 0
        if n_test + n_val >= count:
            n_val = max(0, count - n_test - 1)
        splits.loc[shuffled[:n_test]] = "test"
        if n_val:
            splits.loc[shuffled[n_test : n_test + n_val]] = "val"
    return splits
