from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import emoji


def save_figures(records: pd.DataFrame, frequencies: pd.DataFrame, output: Path) -> list[str]:
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    sns.set_theme(style="whitegrid", palette="colorblind")
    for language, group in frequencies.groupby("lang") if not frequencies.empty else []:
        chart = group.sort_values("count").tail(20)
        figure, axis = plt.subplots(figsize=(10, max(4, len(chart) * 0.32)))
        labels = [emoji.demojize(str(value)) for value in chart["emoji"]]
        axis.barh(labels, chart["count"], color=sns.color_palette()[0])
        axis.set(title=f"Observed top emojis — {language}", xlabel="Emoji occurrences", ylabel="Emoji")
        figure.tight_layout()
        path = output / f"top_emojis_{language}.png"
        figure.savefig(path, dpi=160)
        plt.close(figure)
        paths.append(str(path))

    if "sent_gold" in records and records["sent_gold"].notna().any():
        counts = (
            records.loc[records["sent_gold"].notna()]
            .groupby(["lang", "sent_gold"])
            .size()
            .rename("count")
            .reset_index()
        )
        figure, axis = plt.subplots(figsize=(9, 5))
        sns.barplot(data=counts, x="lang", y="count", hue="sent_gold", ax=axis)
        axis.set(title="Dataset gold sentiment by language", xlabel="Dataset language", ylabel="Posts")
        figure.tight_layout()
        path = output / "gold_sentiment_by_language.png"
        figure.savefig(path, dpi=160)
        plt.close(figure)
        paths.append(str(path))
    return paths
