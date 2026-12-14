from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

from emolingua.config import RAW_DIR
from emolingua.data.manager import register_dataset

logger = logging.getLogger("emolingua.download")

CARDIFF_LANGUAGES = ("english", "hindi", "arabic", "french", "german", "italian", "portuguese", "spanish")
LANGUAGE_CODES = {
    "arabic": "ar",
    "english": "en",
    "french": "fr",
    "german": "de",
    "hindi": "hi",
    "italian": "it",
    "portuguese": "pt",
    "spanish": "es",
}
DATASETS = {
    "tweet_sentiment_multilingual": "cardiffnlp/tweet_sentiment_multilingual",
    "tweet_eval": "cardiffnlp/tweet_eval",
    "go_emotions": "google-research-datasets/go_emotions",
}
CARDIFF_SENTIMENT_LABELS = {
    0: "negative",
    1: "neutral",
    2: "positive",
}


def _export_frame(
    frame: pd.DataFrame,
    output: Path,
    *,
    source: str,
    language: str,
    split_name: str,
) -> int:
    frame = frame.copy()
    if source == "go_emotions":
        frame = frame.drop(columns=["author"], errors="ignore")
    if "text" not in frame.columns:
        raise ValueError(f"{source} split has no text column: {list(frame.columns)}")
    frame["lang"] = language
    frame["source"] = source
    frame["split"] = split_name
    if "label" in frame.columns:
        if source == "tweet_sentiment_multilingual":
            unexpected = set(frame["label"].dropna().unique()) - set(
                CARDIFF_SENTIMENT_LABELS
            )
            if unexpected:
                raise ValueError(f"Unrecognized Cardiff sentiment label IDs: {unexpected}")
            frame["sent_gold_orig"] = frame["label"].map(CARDIFF_SENTIMENT_LABELS)
        else:
            frame["source_label"] = frame["label"]
        if source != "tweet_sentiment_multilingual":
            frame = frame.drop(columns=["label"], errors="ignore")
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output, index=False)
    return len(frame)


def download_cardiff(language: str) -> dict:
    report = {}
    for split in ("train", "validation", "test"):
        try:
            jsonl_path = hf_hub_download(
                repo_id=DATASETS["tweet_sentiment_multilingual"],
                filename=f"data/{language}/{split}.jsonl",
                repo_type="dataset",
                cache_dir=str(RAW_DIR / "hf_cache"),
            )
        except Exception as exc:
            logger.warning("Could not download %s/%s: %s", language, split, exc)
            continue
        path = RAW_DIR / "datasets" / "tweet_sentiment_multilingual" / f"{language}_{split}.parquet"
        source_frame = pd.read_json(jsonl_path, lines=True)
        count = _export_frame(
            source_frame,
            path,
            source="tweet_sentiment_multilingual",
            language=LANGUAGE_CODES.get(language, language),
            split_name=split,
        )
        report[str(path.relative_to(RAW_DIR))] = count
    if not report:
        raise RuntimeError(f"No splits downloaded for config '{language}'.")
    output_paths = [RAW_DIR / path for path in report]
    combined = pd.concat([pd.read_parquet(path) for path in output_paths], ignore_index=True)
    registered = register_dataset(
        combined,
        f"Cardiff multilingual sentiment ({language})",
        source="tweet_sentiment_multilingual",
        licence="Review current Hugging Face dataset card before redistribution.",
        dataset_id=f"tweet_sentiment_multilingual_{LANGUAGE_CODES.get(language, language)}",
    )
    report["registered_dataset_id"] = registered["id"]
    return report


def download_hf_dataset(dataset_name: str, config: str, output_name: str, language: str) -> dict:
    report = {}
    for split_name in ("train", "validation", "test"):
        filename = f"{config}/{split_name}-00000-of-00001.parquet"
        try:
            local_path = hf_hub_download(
                repo_id=DATASETS[dataset_name],
                filename=filename,
                repo_type="dataset",
                cache_dir=str(RAW_DIR / "hf_cache"),
            )
        except Exception as exc:
            logger.warning("Could not download %s/%s: %s", output_name, split_name, exc)
            continue
        path = RAW_DIR / "datasets" / output_name / f"{split_name}.parquet"
        count = _export_frame(
            pd.read_parquet(local_path),
            path,
            source=output_name,
            language=language,
            split_name=split_name,
        )
        report[str(path.relative_to(RAW_DIR))] = count
    if not report:
        raise RuntimeError(f"No splits downloaded for dataset '{output_name}'.")
    combined = pd.concat(
        [pd.read_parquet(RAW_DIR / path) for path in report], ignore_index=True
    )
    registered = register_dataset(
        combined,
        output_name.replace("_", " ").title(),
        source=output_name,
        licence="Review current Hugging Face dataset card before redistribution.",
        dataset_id=output_name,
    )
    report["registered_dataset_id"] = registered["id"]
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download public Hugging Face datasets; source data is not redistributed."
    )
    parser.add_argument(
        "--dataset",
        choices=["all", "tweet_sentiment_multilingual", "tweet_eval_emoji", "tweet_eval_irony", "go_emotions"],
        default="tweet_sentiment_multilingual",
    )
    parser.add_argument("--languages", nargs="+", default=["english", "hindi"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    results = {}
    if args.dataset in {"all", "tweet_sentiment_multilingual"}:
        languages = CARDIFF_LANGUAGES if args.dataset == "all" else args.languages
        for language in languages:
            results.update(download_cardiff(language))
    if args.dataset in {"all", "tweet_eval_emoji"}:
        results.update(download_hf_dataset("tweet_eval", "emoji", "tweet_eval_emoji", "en"))
    if args.dataset in {"all", "tweet_eval_irony"}:
        results.update(download_hf_dataset("tweet_eval", "irony", "tweet_eval_irony", "en"))
    if args.dataset in {"all", "go_emotions"}:
        results.update(download_hf_dataset("go_emotions", "simplified", "go_emotions", "en"))
    manifest_path = RAW_DIR / "datasets" / "download_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
