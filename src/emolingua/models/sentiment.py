from __future__ import annotations

import pandas as pd
import emoji

from emolingua.config import INTENT_THRESHOLD
from emolingua.data.emoji_utils import as_list, remove_emojis
from emolingua.models.registry import ModelRegistry, registry


def classify_records(
    records: pd.DataFrame, *, models: ModelRegistry = registry, intent_labels: list[str] | None = None
) -> pd.DataFrame:
    """Append model-generated predictions without changing source/manual labels."""
    result = records.copy()
    usable = result.get(
        "text_eligible",
        ~result.get("emoji_only", pd.Series(False, index=result.index)).fillna(False),
    ).fillna(False)
    positions = result.index[usable].tolist()
    with_text = result.loc[positions, "text_clean"].fillna("").astype(str).tolist()
    without_text = [remove_emojis(text).strip() for text in with_text]
    with_predictions = models.predict_sentiment(with_text)
    nonempty_positions = [
        position for position, text in zip(positions, without_text) if text
    ]
    without_predictions = models.predict_sentiment(
        [text for text in without_text if text]
    )
    with_by_index = dict(zip(positions, with_predictions))
    without_by_index = dict(zip(nonempty_positions, without_predictions))
    result["sent_pred"] = None
    result["sent_pred_source"] = None
    result["sent_prob"] = None
    result["sent_pred_noemoji"] = None
    result["sent_pred_noemoji_source"] = None
    result["sent_prob_noemoji"] = None
    result["emoji_sentiment_shift"] = None
    for position in positions:
        prediction = with_by_index[position]
        result.at[position, "sent_pred"] = prediction["label"]
        result.at[position, "sent_pred_source"] = "model_prediction"
        result.at[position, "sent_prob"] = prediction["probs"]
        if position in without_by_index:
            no_emoji = without_by_index[position]
            result.at[position, "sent_pred_noemoji"] = no_emoji["label"]
            result.at[position, "sent_pred_noemoji_source"] = "model_prediction"
            result.at[position, "sent_prob_noemoji"] = no_emoji["probs"]
            result.at[position, "emoji_sentiment_shift"] = (
                prediction["probs"]["positive"] - no_emoji["probs"]["positive"]
            )
    if intent_labels:
        intent_usable = result["text_eligible"] | result["n_emoji"].gt(0)
        intent_positions = result.index[intent_usable].tolist()
        intents = [
            " ".join(
                [
                    row["text_clean"],
                    *[
                        emoji.demojize(token).replace(":", " ").replace("_", " ")
                        for token in as_list(row.get("emojis"))
                    ],
                ]
            ).strip()
            for _, row in result.loc[intent_positions].iterrows()
        ]
        predictions = models.predict_intent(intents, intent_labels)
        result["intent_pred"] = None
        result["intent_conf"] = None
        result["intent_top"] = None
        result["intent_tier"] = None
        result["intent_label_source"] = None
        for position, item in zip(intent_positions, predictions):
            result.at[position, "intent_pred"] = item["top"][0]["label"]
            result.at[position, "intent_conf"] = item["top"][0]["score"]
            result.at[position, "intent_top"] = item["top"]
            result.at[position, "intent_tier"] = "T1"
            result.at[position, "intent_label_source"] = "model_prediction"
        result.loc[
            result["intent_conf"].notna()
            & (result["intent_conf"].astype(float) < INTENT_THRESHOLD),
            "intent_pred",
        ] = "uncertain"
    return result
