from __future__ import annotations

from collections import Counter
from itertools import combinations
from math import log

import pandas as pd

from emolingua.data.emoji_utils import as_list


def emoji_frequency(
    records: pd.DataFrame, *, lang: str | None = None, top_k: int = 20, base: bool = True
) -> pd.DataFrame:
    if records.empty or "emojis" not in records:
        return pd.DataFrame(
            columns=["lang", "emoji", "count", "doc_freq", "pct_posts", "mean_position"]
        )
    frame = records if lang is None else records.loc[records["lang"].eq(lang)]
    total_by_lang = frame.groupby("lang")["uid"].nunique()
    counts: Counter[tuple[str, str]] = Counter()
    docs: Counter[tuple[str, str]] = Counter()
    positions: dict[tuple[str, str], list[float]] = {}
    for _, row in frame.iterrows():
        language = str(row["lang"])
        tokens = as_list(
            row.get("emoji_base" if base and "emoji_base" in frame else "emojis", [])
        )
        positions_for_row = as_list(row.get("emoji_pos"))
        unique = set(tokens)
        for token_index, token in enumerate(tokens or []):
            key = (language, str(token))
            counts[key] += 1
            positions.setdefault(key, []).append(
                positions_for_row[token_index]
                if token_index < len(positions_for_row)
                else 0.5
            )
        for token in unique:
            docs[(language, str(token))] += 1
    result = pd.DataFrame(
        [
            {
                "lang": language,
                "emoji": token,
                "count": count,
                "doc_freq": docs[(language, token)],
                "pct_posts": docs[(language, token)] / max(int(total_by_lang[language]), 1) * 100,
                "mean_position": sum(positions[(language, token)])
                / len(positions[(language, token)]),
            }
            for (language, token), count in counts.items()
        ]
    )
    if result.empty:
        return result
    return (
        result.sort_values(["lang", "count", "emoji"], ascending=[True, False, True])
        .groupby("lang", group_keys=False)
        .head(top_k)
        .reset_index(drop=True)
    )


def emoji_cooccurrence(
    records: pd.DataFrame,
    *,
    lang: str | None = None,
    emoji_filter: str | None = None,
    kind: str = "emoji",
    min_count: int = 5,
    top_k: int = 20,
) -> pd.DataFrame:
    if kind not in {"emoji", "word"}:
        raise ValueError("kind must be 'emoji' or 'word'.")
    frame = records if lang is None else records.loc[records["lang"].eq(lang)]
    transaction_count = len(frame)
    if not transaction_count:
        return pd.DataFrame(columns=["a", "b", "count", "npmi"])
    supports: Counter[str] = Counter()
    pairs: Counter[tuple[str, str]] = Counter()
    for _, row in frame.iterrows():
        emojis = set(as_list(row.get("emoji_base", row.get("emojis", []))))
        if emoji_filter:
            emojis = {item for item in emojis if item == emoji_filter}
        if kind == "emoji":
            items = sorted(emojis)
            for item in items:
                supports[str(item)] += 1
            pairs.update(combinations(items, 2))
        else:
            words = {
                word.casefold()
                for word in str(row.get("text_noemoji", "")).split()
                if len(word) > 2 and word.isalpha()
            }
            for word in words:
                supports[word] += 1
            for item in emojis:
                supports[str(item)] += 1
                for word in words:
                    pairs[(str(item), word)] += 1
    output = []
    for (left, right), count in pairs.items():
        if count < min_count or supports[left] == 0 or supports[right] == 0:
            continue
        joint = count / transaction_count
        p_left = supports[left] / transaction_count
        p_right = supports[right] / transaction_count
        pmi = log(joint / (p_left * p_right))
        npmi = pmi / -log(joint) if joint < 1 else 1.0
        output.append({"a": left, "b": right, "count": count, "npmi": npmi})
    return pd.DataFrame(output).sort_values("npmi", ascending=False).head(top_k).reset_index(drop=True) if output else pd.DataFrame(columns=["a", "b", "count", "npmi"])
