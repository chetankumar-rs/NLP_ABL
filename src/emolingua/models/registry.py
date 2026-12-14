from __future__ import annotations

import threading

import torch
from transformers import AutoTokenizer, pipeline

from emolingua.config import (
    BATCH_SIZE,
    DEVICE,
    HF_CACHE,
    INTENT_MODEL,
    MAX_LENGTH,
    SENTIMENT_MODEL,
)

class ModelUnavailable(RuntimeError):
    """Raised when a configured model cannot be loaded or used."""


class ModelRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sentiment = None
        self._intent = None
        self.device = self._device_index()

    @staticmethod
    def _device_index() -> int:
        if DEVICE == "cpu":
            return -1
        if DEVICE == "cuda":
            if not torch.cuda.is_available():
                raise ModelUnavailable("DEVICE=cuda was requested but CUDA is unavailable.")
            return 0
        return 0 if torch.cuda.is_available() else -1

    @property
    def device_name(self) -> str:
        return torch.cuda.get_device_name(0) if self.device >= 0 else "cpu"

    def _load(self, task: str):
        model_name = SENTIMENT_MODEL if task == "text-classification" else INTENT_MODEL
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                model_name, cache_dir=str(HF_CACHE)
            )
            return pipeline(
                task,
                model=model_name,
                tokenizer=tokenizer,
                device=self.device,
                model_kwargs={"cache_dir": str(HF_CACHE)},
            )
        except Exception as exc:
            raise ModelUnavailable(
                f"Could not load {model_name}. Download it with scripts\\download_models.py "
                "or check Hugging Face connectivity and local cache."
            ) from exc

    def sentiment_pipeline(self):
        if self._sentiment is None:
            with self._lock:
                if self._sentiment is None:
                    self._sentiment = self._load("text-classification")
        return self._sentiment

    def intent_pipeline(self):
        if self._intent is None:
            with self._lock:
                if self._intent is None:
                    self._intent = self._load("zero-shot-classification")
        return self._intent

    def predict_sentiment(self, texts: list[str]) -> list[dict]:
        if not texts:
            return []
        try:
            classifier = self.sentiment_pipeline()
            raw = classifier(
                texts,
                batch_size=BATCH_SIZE,
                truncation=True,
                max_length=MAX_LENGTH,
                top_k=None,
            )
        except ModelUnavailable:
            raise
        except Exception as exc:
            raise ModelUnavailable(f"Sentiment inference failed: {exc}") from exc
        if isinstance(raw, dict):
            raw = [raw]
        results = []
        for distribution in raw:
            probabilities = {}
            for item in distribution:
                label = str(item["label"]).lower()
                if label.startswith("label_"):
                    index = int(label.split("_")[-1])
                    label = ("negative", "neutral", "positive")[index] if index < 3 else label
                if label in {"negative", "neutral", "positive"}:
                    probabilities[label] = float(item["score"])
            if set(probabilities) != {"negative", "neutral", "positive"}:
                raise ModelUnavailable(
                    "Sentiment model labels were not recognized as negative/neutral/positive."
                )
            total = sum(probabilities.values())
            probabilities = {key: value / total for key, value in probabilities.items()}
            results.append(
                {
                    "label": max(probabilities, key=probabilities.get),
                    "probs": probabilities,
                    "label_source": "model_prediction",
                }
            )
        return results

    def predict_intent(self, texts: list[str], labels: list[str]) -> list[dict]:
        if not texts:
            return []
        try:
            classifier = self.intent_pipeline()
            raw = classifier(
                texts,
                candidate_labels=labels,
                hypothesis_template="The writer is expressing {}.",
                multi_label=True,
                batch_size=BATCH_SIZE,
                truncation=True,
                max_length=MAX_LENGTH,
            )
        except ModelUnavailable:
            raise
        except Exception as exc:
            raise ModelUnavailable(f"Intent inference failed: {exc}") from exc
        if isinstance(raw, dict):
            raw = [raw]
        return [
            {
                "top": [
                    {"label": str(label), "score": float(score)}
                    for label, score in zip(item["labels"][:3], item["scores"][:3])
                ],
                "tier": "T1",
                "label_source": "model_prediction",
            }
            for item in raw
        ]


registry = ModelRegistry()
