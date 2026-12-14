from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import spearmanr

from emolingua.data.emoji_utils import as_list


def js_divergence(left: dict[str, float], right: dict[str, float]) -> float:
    labels = sorted(set(left) | set(right))
    if not labels:
        return 0.0
    p = np.asarray([left.get(label, 0.0) for label in labels], dtype=float)
    q = np.asarray([right.get(label, 0.0) for label in labels], dtype=float)
    if p.sum() == 0 or q.sum() == 0:
        return 0.0
    return float(jensenshannon(p / p.sum(), q / q.sum(), base=2) ** 2)


def compare_distributions(
    records: pd.DataFrame,
    *,
    emoji: str,
    axis: str = "sent_gold",
    languages: list[str] | None = None,
    bootstrap_samples: int = 1000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if axis not in records.columns:
        return pd.DataFrame(), pd.DataFrame()
    frame = records.loc[
        records["emoji_base"].map(lambda values: emoji in as_list(values))
    ]
    if languages:
        frame = frame.loc[frame["lang"].isin(languages)]
    frame = frame.loc[frame[axis].notna()]
    distributions = (
        frame.groupby(["lang", axis]).size().unstack(fill_value=0).astype(float)
    )
    if distributions.empty:
        return distributions, pd.DataFrame(columns=["lang1", "lang2", "jsd", "ci_low", "ci_high", "n1", "n2"])
    normalized = distributions.div(distributions.sum(axis=1), axis=0)
    rng = np.random.default_rng(seed)
    comparisons = []
    for lang1, lang2 in combinations(normalized.index.tolist(), 2):
        jsd = js_divergence(normalized.loc[lang1].to_dict(), normalized.loc[lang2].to_dict())
        samples = []
        left_counts = distributions.loc[lang1].to_numpy(dtype=int)
        right_counts = distributions.loc[lang2].to_numpy(dtype=int)
        for _ in range(bootstrap_samples):
            left = rng.multinomial(int(left_counts.sum()), left_counts / left_counts.sum())
            right = rng.multinomial(int(right_counts.sum()), right_counts / right_counts.sum())
            samples.append(
                js_divergence(
                    dict(zip(distributions.columns, left)),
                    dict(zip(distributions.columns, right)),
                )
            )
        low, high = np.quantile(samples, [0.025, 0.975]) if samples else (jsd, jsd)
        comparisons.append(
            {
                "lang1": lang1,
                "lang2": lang2,
                "jsd": jsd,
                "ci_low": float(low),
                "ci_high": float(high),
                "n1": int(left_counts.sum()),
                "n2": int(right_counts.sum()),
            }
        )
    return normalized, pd.DataFrame(comparisons)


def frequency_rank_correlation(frequencies: pd.DataFrame) -> pd.DataFrame:
    if frequencies.empty:
        return pd.DataFrame(columns=["lang1", "lang2", "spearman_rho", "p_value"])
    matrix = frequencies.pivot_table(index="emoji", columns="lang", values="count", fill_value=0)
    rows = []
    for lang1, lang2 in combinations(matrix.columns, 2):
        rho, p_value = spearmanr(matrix[lang1], matrix[lang2])
        rows.append(
            {
                "lang1": lang1,
                "lang2": lang2,
                "spearman_rho": float(rho) if np.isfinite(rho) else None,
                "p_value": float(p_value) if np.isfinite(p_value) else None,
            }
        )
    return pd.DataFrame(rows)
