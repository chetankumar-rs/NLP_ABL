from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def evaluate_predictions(
    records: pd.DataFrame,
    *,
    gold_column: str = "sent_gold",
    prediction_column: str = "sent_pred",
    labels: list[str] | None = None,
    label_source: str = "dataset_gold_vs_model_prediction",
) -> dict:
    if gold_column not in records or prediction_column not in records:
        return {"n": 0, "message": f"Columns {gold_column} and {prediction_column} are required."}
    usable = records[gold_column].notna() & records[prediction_column].notna()
    frame = records.loc[usable]
    if frame.empty:
        return {"n": 0, "message": "No rows contain both an authentic gold label and a prediction."}
    truth = frame[gold_column].astype(str)
    predicted = frame[prediction_column].astype(str)
    labels = labels or ["negative", "neutral", "positive"]
    rng = np.random.default_rng(42)
    macro_scores = []
    truth_values = truth.to_numpy()
    predicted_values = predicted.to_numpy()
    for _ in range(1000):
        indexes = rng.integers(0, len(frame), size=len(frame))
        macro_scores.append(
            f1_score(
                truth_values[indexes],
                predicted_values[indexes],
                labels=labels,
                average="macro",
                zero_division=0,
            )
        )
    return {
        "n": len(frame),
        "label_source": label_source,
        "accuracy": float(accuracy_score(truth, predicted)),
        "macro_f1": float(f1_score(truth, predicted, labels=labels, average="macro", zero_division=0)),
        "macro_f1_ci95": [float(value) for value in np.quantile(macro_scores, [0.025, 0.975])],
        "per_class": classification_report(
            truth, predicted, labels=labels, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(truth, predicted, labels=labels).tolist(),
        "labels": labels,
    }


def evaluate_by_language(records: pd.DataFrame, **kwargs) -> dict[str, dict]:
    if "lang" not in records:
        return {}
    return {
        str(language): evaluate_predictions(group, **kwargs)
        for language, group in records.groupby("lang")
    }
