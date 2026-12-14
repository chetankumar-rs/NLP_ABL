from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ANNOTATIONS_DIR = DATA_DIR / "annotations"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
HF_CACHE = Path(os.getenv("HF_HOME", str(MODEL_DIR / "huggingface"))).resolve()
SENTIMENT_MODEL = os.getenv(
    "MODEL_SENTIMENT", "cardiffnlp/twitter-xlm-roberta-base-sentiment"
)
INTENT_MODEL = os.getenv(
    "MODEL_INTENT",
    "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
)
DEVICE = os.getenv("DEVICE", "auto")
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "8"))
MAX_LENGTH = int(os.getenv("MAX_LENGTH", "128"))
INTENT_THRESHOLD = float(os.getenv("INTENT_THRESHOLD", "0.5"))
SEED = int(os.getenv("SEED", "42"))

for directory in (RAW_DIR, PROCESSED_DIR, ANNOTATIONS_DIR, MODEL_DIR, OUTPUT_DIR, HF_CACHE):
    directory.mkdir(parents=True, exist_ok=True)
