from __future__ import annotations

import argparse

from transformers import AutoModelForSequenceClassification, AutoTokenizer

from emolingua.config import HF_CACHE, INTENT_MODEL, SENTIMENT_MODEL


def download(model_name: str) -> None:
    print(f"Downloading model files for {model_name} to {HF_CACHE}")
    AutoTokenizer.from_pretrained(model_name, cache_dir=HF_CACHE)
    AutoModelForSequenceClassification.from_pretrained(
        model_name, cache_dir=HF_CACHE
    )
    print(f"Verified local cache for {model_name}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache the pretrained EmoLingua NLP models.")
    parser.add_argument("--model", choices=["sentiment", "intent", "all"], default="sentiment")
    args = parser.parse_args()
    if args.model in {"sentiment", "all"}:
        download(SENTIMENT_MODEL)
    if args.model in {"intent", "all"}:
        download(INTENT_MODEL)


if __name__ == "__main__":
    main()
