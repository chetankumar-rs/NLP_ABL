from __future__ import annotations

import argparse
import json
import logging
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd

from emolingua.analysis.emoji_stats import emoji_cooccurrence, emoji_frequency
from emolingua.config import (
    INTENT_MODEL,
    OUTPUT_DIR,
    PROCESSED_DIR,
    RAW_DIR,
    SEED,
    SENTIMENT_MODEL,
)
from emolingua.data.manager import list_datasets, load_dataset, save_processed
from emolingua.data.preprocess import preprocess_records
from emolingua.evaluation.metrics import evaluate_by_language, evaluate_predictions
from emolingua.models.sentiment import classify_records
from emolingua.models.baselines import evaluate_sentiment_baselines
from emolingua.viz.plots import save_figures

logger = logging.getLogger("emolingua")


def run_pipeline(
    frame: pd.DataFrame,
    *,
    source: str = "upload",
    language: str | None = None,
    run_models: bool = False,
    run_intent: bool = False,
    dataset_id: str | None = None,
) -> dict:
    records, card = preprocess_records(frame, source=source, default_language=language)
    if run_models:
        taxonomy_path = Path(__file__).resolve().parents[2] / "configs" / "intent_taxonomy.yaml"
        labels = None
        if run_intent:
            import yaml

            labels = yaml.safe_load(taxonomy_path.read_text(encoding="utf-8"))["intents"]
        records = classify_records(records, intent_labels=labels)
    target_id = dataset_id or source
    target = save_processed(target_id, records, card) if dataset_id else PROCESSED_DIR / f"{target_id}.parquet"
    if not dataset_id:
        records.to_parquet(target, index=False)
        (PROCESSED_DIR / f"{target_id}_data_card.json").write_text(
            json.dumps(card, indent=2, default=str), encoding="utf-8"
        )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    frequencies = emoji_frequency(records, top_k=1000)
    frequencies.to_csv(OUTPUT_DIR / f"{target_id}_emoji_frequency.csv", index=False)
    emoji_cooccurrence(records, min_count=1).to_csv(
        OUTPUT_DIR / f"{target_id}_emoji_cooccurrence.csv", index=False
    )
    figure_paths = save_figures(records, frequencies, OUTPUT_DIR / "figures" / target_id)
    metrics = evaluate_predictions(records)
    package_versions = {}
    for package in ("emolingua", "torch", "transformers", "pandas", "scikit-learn"):
        try:
            package_versions[package] = version(package)
        except PackageNotFoundError:
            package_versions[package] = "not-installed"
    manifest = {
        "dataset_id": target_id,
        "seed": SEED,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "models": {"sentiment": SENTIMENT_MODEL, "intent": INTENT_MODEL},
        "package_versions": package_versions,
        "rows": len(records),
        "figures": figure_paths,
        "label_provenance": "source gold, model predictions, and manual labels are stored separately",
    }
    (OUTPUT_DIR / f"{target_id}_run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    baselines = evaluate_sentiment_baselines(records)
    (OUTPUT_DIR / f"{target_id}_metrics.json").write_text(
        json.dumps(
            {
                "overall": metrics,
                "per_language": evaluate_by_language(records),
                "baselines": baselines,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    return {
        "data_card": card,
        "processed_path": str(target),
        "metrics": metrics,
        "baselines": baselines,
        "figures": figure_paths,
        "run_manifest": str(OUTPUT_DIR / f"{target_id}_run_manifest.json"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EmoLingua preprocessing and analysis.")
    parser.add_argument("--input", type=Path, help="CSV/JSON/JSONL source file.")
    parser.add_argument("--dataset-id", help="Registered dataset ID, or ID to save output under.")
    parser.add_argument("--language", help="Default ISO language code for records without one.")
    parser.add_argument("--models", action="store_true", help="Run the pretrained sentiment model.")
    parser.add_argument("--intent", action="store_true", help="Also run multilingual zero-shot intent.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.input:
        suffix = args.input.suffix.lower()
        if suffix == ".csv":
            source_frame = pd.read_csv(args.input)
        elif suffix in {".json", ".jsonl"}:
            source_frame = pd.read_json(args.input, lines=suffix == ".jsonl")
        else:
            parser.error("Input must be .csv, .json, or .jsonl.")
        outcome = run_pipeline(
            source_frame,
            source="upload",
            language=args.language,
            run_models=args.models,
            run_intent=args.intent,
            dataset_id=args.dataset_id,
        )
        print(json.dumps(outcome, indent=2, default=str))
        return
    ids = [dataset["id"] for dataset in list_datasets()] if args.dataset_id is None else [args.dataset_id]
    if not ids:
        parser.error(f"No datasets registered. Add a file to {RAW_DIR} using the API first.")
    for dataset_id in ids:
        outcome = run_pipeline(
            load_dataset(dataset_id, processed=False),
            source="upload",
            run_models=args.models,
            run_intent=args.intent,
            dataset_id=dataset_id,
        )
        print(json.dumps({"dataset_id": dataset_id, **outcome}, indent=2, default=str))


if __name__ == "__main__":
    main()
