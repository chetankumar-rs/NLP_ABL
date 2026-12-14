from __future__ import annotations

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline


def evaluate_sentiment_baselines(records: pd.DataFrame) -> dict:
    required = {"sent_gold", "text_noemoji"}
    if not required.issubset(records.columns):
        return {"message": "Gold sentiment labels and text are required."}
    labeled = records.loc[records["sent_gold"].notna()].copy()
    if "split" not in labeled:
        return {"message": "Source train/test splits are required for leakage-safe baselines."}
    train = labeled.loc[labeled["split"].eq("train")]
    test = labeled.loc[labeled["split"].eq("test")]
    if len(train) < 2 or test.empty:
        return {"message": "Not enough train/test gold-labelled records for baselines."}
    if train["sent_gold"].nunique() < 2:
        return {"message": "At least two gold classes are required in training data."}
    y_test = test["sent_gold"].astype(str)
    majority = train["sent_gold"].mode().iloc[0]
    results = {
        "majority": _score(y_test, [majority] * len(test)),
        "label_source": "dataset_gold",
        "n_train": len(train),
        "n_test": len(test),
    }
    try:
        model = make_pipeline(
            TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=1, max_features=200_000),
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        )
        model.fit(train["text_noemoji"].fillna("").astype(str), train["sent_gold"].astype(str))
        results["tfidf_logistic_regression"] = _score(
            y_test, model.predict(test["text_noemoji"].fillna("").astype(str))
        )
    except ValueError as exc:
        results["tfidf_logistic_regression"] = {"message": str(exc)}
    return results


def _score(truth, predicted) -> dict:
    return {
        "accuracy": float(accuracy_score(truth, predicted)),
        "macro_f1": float(
            f1_score(
                truth,
                predicted,
                labels=["negative", "neutral", "positive"],
                average="macro",
                zero_division=0,
            )
        ),
    }
