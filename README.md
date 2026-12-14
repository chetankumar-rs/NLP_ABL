# EmoLingua

EmoLingua is a local research dashboard and API for exploring emoji frequency,
sentiment, communicative intent, and context across languages. It keeps source
sentiment labels separate from model estimates and manual annotations. Model
outputs are hypotheses, not validated cultural meanings.

## Features

- UTF-8 CSV/JSON/JSONL upload, SQLite dataset registry, Parquet records, and data cards.
- Unicode normalization, personal-identifier masking, multilingual language/script
  identification, emoji extraction (including ZWJ sequences, flags, and skin tones),
  exact/near deduplication, and deterministic splits for unsplit uploads.
- Emoji frequency, positions, emoji co-occurrence and emoji/word NPMI.
- CardiffNLP multilingual Twitter sentiment predictions with and without emoji,
  plus multilingual zero-shot intent estimates using the report taxonomy.
- Cross-language sentiment distribution comparison and Jensen-Shannon divergence
  with bootstrap confidence intervals.
- FastAPI endpoints and a responsive Streamlit dashboard, annotation-sheet export,
  evaluation, and CSV/JSON/Markdown results export.

This project does not fabricate dataset labels or performance results. Evaluation
is shown only when predictions and authentic gold labels both exist.

## Requirements and setup (Windows PowerShell)

Use Python 3.10–3.12; Python 3.11 is recommended. Dependencies and PyTorch are
installed only inside the project virtual environment. The provided install
commands select the CPU PyTorch wheel, which works without a GPU. If a compatible
CUDA setup is already available, install the matching PyTorch wheel inside `.venv`
instead.

```powershell
cd "D:\NLP Project"
py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
python -m pip install -r requirements.txt
python -m pip install -e .
```

Activation in later PowerShell windows:

```powershell
cd "D:\NLP Project"
.\.venv\Scripts\Activate.ps1
```

Verify the environment and tests:

```powershell
python -c "import torch, transformers, pandas, fastapi; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
pytest
```

## Download datasets and model weights

Raw public posts and model weights are excluded from Git. Check the dataset cards,
licences, platform conditions, and research ethics requirements before use.

```powershell
# Core English and Hindi gold sentiment data
python scripts\download_datasets.py --dataset tweet_sentiment_multilingual --languages english hindi

# Optional comparison languages, English TweetEval tasks, and GoEmotions
python scripts\download_datasets.py --dataset all

# Sentiment checkpoint, followed by multilingual intent NLI checkpoint
python scripts\download_models.py --model sentiment
python scripts\download_models.py --model intent
```

Dataset Parquet files and the Hugging Face cache are stored below
`data\raw\datasets\` and `data\raw\hf_cache\`. Dataset download provenance and
licensing notes are in [docs/data_sources.md](docs/data_sources.md). Model files
are cached under `models\huggingface\` by default (override with `HF_HOME`).
The sentiment checkpoint is approximately 1.1 GB; the NLI model also requires
substantial disk space and download time. Downloads are not repeated when cached.

The report does not supply a stable, verified direct DravidianCodeMix file URL or
file layout. The application does not guess one. Follow the source information
and licence instructions in the data sources guide before importing any
Kannada-English data. IndicSentiment is optional and is not treated as emoji
frequency evidence.

## Run the application

Start the backend in one activated PowerShell window:

```powershell
uvicorn emolingua.api.main:app --host 127.0.0.1 --port 8000
```

Start the dashboard in another activated PowerShell window:

```powershell
streamlit run frontend\app.py
```

Open the Streamlit URL it prints (normally `http://localhost:8501`). API
documentation is available at `http://127.0.0.1:8000/docs`. To change the API
origin or model settings, copy `.env.example` to `.env`; do not put credentials
there. The API defaults to `http://127.0.0.1:8000/api/v1`.
Prediction endpoints apply a small in-memory per-client limit of 60 requests per
minute. Batch prediction preserves input order and returns one result per input;
it does not apply dataset deduplication or filtering.

### Upload and analyse a dataset

In **Dataset Management**, upload a UTF-8 `.csv`, `.json`, or `.jsonl` file with
a `text` column. Optional columns include `language`/`lang`, `label` or
`sent_gold`, and `split`. Sentiment labels must be named `negative`, `neutral`,
or `positive`; numeric labels are retained as source values but are not guessed.
Uploads are limited to 50 MB. Select **Preprocess and
analyse** to build records and emoji aggregates; model inference is opt-in and
requires downloaded weights. The model checkboxes run predictions, but do not
change any source-gold columns.

Alternatively, run a local CSV/JSON/JSONL pipeline from PowerShell:

```powershell
python -m emolingua.pipeline --input data\my_posts.csv --language hi
python -m emolingua.pipeline --input data\my_posts.csv --language hi --models --intent
```

The processed Parquet output, data card, emoji frequency/co-occurrence tables,
and metrics are written below `data\processed\` and `outputs\`. The API job
runner can process registered dashboard uploads and exposes current job status.

## Architecture

```text
frontend/app.py               Streamlit dashboard (reports/dashboard)
src/emolingua/api/main.py     FastAPI REST API, upload, prediction, exports
src/emolingua/data/           dataset registry, preprocessing, emoji and LID utilities
src/emolingua/models/         lazy sentiment and zero-shot model registry
src/emolingua/analysis/       frequency, NPMI, context, cross-language JSD
src/emolingua/evaluation/     gold-vs-prediction metrics and blind annotation sheets
scripts/                      public dataset and checkpoint download helpers
data/                         local raw, processed, and annotation data (git-ignored)
models/                       local Hugging Face weights (git-ignored)
outputs/                      generated tables and metrics (git-ignored)
```

FastAPI OpenAPI schema: `/docs`. Key endpoints include `/api/v1/health`,
`/api/v1/datasets`, `/api/v1/predict`, `/api/v1/predict/batch`,
`/api/v1/datasets/{id}/emoji-stats`,
`/api/v1/datasets/{id}/compare`, `/api/v1/evaluation/{id}`, and
`/api/v1/export/{id}`.

## Evaluation and limitations

Source gold, model predictions, and manual annotation remain distinct:
`sent_gold`, `sent_pred`, and `sent_gold_manual` are not interchangeable. The
English/Indic model transfer, especially to Kannada and code-mixed Roman text,
must be evaluated rather than assumed. Intent has no gold labels unless the
researcher imports manual annotations; no supervised intent model is claimed.
The dashboard marks small cells (<30 examples) as insufficient. Platform,
sampling, time, language identification, and annotator biases limit interpretation.

Run unit and API validation tests with `pytest`. No dataset-specific metrics are
pre-filled: scores are produced from the data and model checkpoints actually
available in the local environment.
