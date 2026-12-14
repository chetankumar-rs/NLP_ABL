from __future__ import annotations

import pandas as pd
from sklearn.metrics import cohen_kappa_score

ANNOTATION_COLUMNS = [
    "uid",
    "lang",
    "text",
    "intent",
    "sentiment",
    "emoji_role",
    "confidence",
    "notes",
]


def make_annotation_sheet(records: pd.DataFrame, *, n: int, seed: int = 42) -> pd.DataFrame:
    if n < 1:
        raise ValueError("n must be a positive integer.")
    if records.empty:
        return pd.DataFrame(columns=ANNOTATION_COLUMNS)
    if "lang" not in records:
        sample = records.sample(n=min(n, len(records)), random_state=seed)
    else:
        groups = list(records.groupby("lang", dropna=False, sort=True))
        target = min(n, len(records))
        allocations = [int(target * len(group) / len(records)) for _, group in groups]
        for index in sorted(
            range(len(groups)),
            key=lambda item: target * len(groups[item][1]) / len(records) - allocations[item],
            reverse=True,
        )[: target - sum(allocations)]:
            allocations[index] += 1
        samples = [
            group.sample(n=count, random_state=seed)
            for (_, group), count in zip(groups, allocations)
            if count
        ]
        sample = pd.concat(samples) if samples else records.iloc[0:0]
    text = sample["text_raw"] if "text_raw" in sample else sample["text_clean"]
    result = pd.DataFrame(
        {
            "uid": sample["uid"].astype(str),
            "lang": sample["lang"].astype(str),
            "text": text.astype(str),
            "intent": "",
            "sentiment": "",
            "emoji_role": "",
            "confidence": "",
            "notes": "",
        }
    )
    return result.loc[:, ANNOTATION_COLUMNS].reset_index(drop=True)


def import_annotations(records: pd.DataFrame, annotation_sheet: pd.DataFrame) -> pd.DataFrame:
    required = {"uid", "intent", "sentiment"}
    if not required.issubset(annotation_sheet.columns):
        raise ValueError(f"Annotation file must include columns: {', '.join(sorted(required))}.")
    if annotation_sheet["uid"].duplicated().any():
        raise ValueError("Annotation file contains duplicate uid values.")
    annotations = annotation_sheet.loc[:, ["uid", "intent", "sentiment"]].rename(
        columns={"intent": "intent_gold_manual", "sentiment": "sent_gold_manual"}
    )
    annotations = annotations.replace(r"^\s*$", pd.NA, regex=True)
    annotations["intent_gold_manual_source"] = pd.Series(
        "manual", index=annotations.index
    ).where(annotations["intent_gold_manual"].notna(), None)
    annotations["sent_gold_manual_source"] = pd.Series(
        "manual", index=annotations.index
    ).where(annotations["sent_gold_manual"].notna(), None)
    manual_columns = [
        "intent_gold_manual",
        "sent_gold_manual",
        "intent_gold_manual_source",
        "sent_gold_manual_source",
    ]
    return records.drop(columns=manual_columns, errors="ignore").merge(
        annotations, on="uid", how="left", validate="one_to_one"
    )


def inter_annotator_kappa(first: pd.DataFrame, second: pd.DataFrame, axis: str) -> dict:
    if axis not in first or axis not in second or "uid" not in first or "uid" not in second:
        raise ValueError("Both annotation files must include uid and the requested label axis.")
    joined = first[["uid", axis]].merge(
        second[["uid", axis]], on="uid", suffixes=("_a", "_b"), validate="one_to_one"
    )
    valid = joined[f"{axis}_a"].notna() & joined[f"{axis}_b"].notna()
    joined = joined.loc[valid]
    return {
        "axis": axis,
        "n_double": len(joined),
        "cohen_kappa": float(
            cohen_kappa_score(joined[f"{axis}_a"], joined[f"{axis}_b"])
        )
        if len(joined)
        else None,
    }
