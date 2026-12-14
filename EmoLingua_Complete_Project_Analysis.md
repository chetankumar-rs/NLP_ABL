# EmoLingua: Complete Project Analysis

> **Scope and evidence.** This document describes the implementation found in
> this workspace, not every feature proposed by
> `EmoLingua_Technical_Implementation_Report.md`. Source code, current
> configuration, tests, local data files, and generated outputs were inspected.
> Statements marked **Implemented**, **Partial**, or **Not implemented** reflect
> that evidence. Example texts and JSON with angle-bracket placeholders are
> illustrative unless explicitly identified as observed output. No model
> prediction is claimed: model checkpoint weights were not present in the
> project's `models` directory when inspected.

## 1. Repository analysis and implementation status

### 1.1 What this application does

EmoLingua is a Python application with a Streamlit research dashboard and a
FastAPI service. It can register/upload text datasets, preprocess text and
emojis, calculate emoji statistics, compare label distributions, export
processed records, and—when checkpoint files are available—request pretrained
sentiment and zero-shot intent estimates.

It preserves dataset sentiment, model predictions, and manual annotations in
separate columns. The implementation is an exploratory analysis tool, not a
validated cultural classifier: observed differences between dataset language
groups should not be presented as general facts about people or cultures.

### 1.2 Feature inventory

| Capability | Status | What the code actually does |
|---|---|---|
| Upload/register datasets | Implemented | Accepts UTF-8 CSV, JSON, or JSONL through the API and writes a Parquet copy plus SQLite metadata. |
| Download Cardiff multilingual sentiment | Implemented | Script retrieves JSONL splits from Hugging Face Hub for eight supported language configs and registers each language as a separate dataset. |
| Download TweetEval and GoEmotions | Implemented in script, not locally downloaded | Script has code paths for TweetEval emoji/irony and GoEmotions. No such local dataset files were found. |
| DravidianCodeMix / IndicSentiment download | Not implemented | Documentation explains manual/import limitations; no downloader or local source dataset found. |
| Text normalization and PII masking | Implemented | NFC normalization, control/format handling, email/URL/handle/phone replacement. Raw text is retained locally. |
| Language identification | Partial | Uses `langid` for sufficiently long text and Unicode range heuristics for four Indic scripts. Dataset language is retained as the assigned language. |
| Emoji sequence extraction | Implemented | `emoji.emoji_list` extracts emoji sequences and positions; base form removes skin-tone and variation selectors. |
| Frequency/co-occurrence | Implemented | Counts emoji occurrences and document frequencies; calculates document-based emoji/word NPMI. |
| Sentiment model | Implemented in code, unavailable in this local checkout | Lazy Transformers pipeline; two passes compare input with emoji versus emoji removed. No model weights or actual predictions were verified. |
| Intent model | Implemented in code, unavailable in this local checkout | Multilingual NLI zero-shot pipeline using a YAML label taxonomy; no fine-tuning or local predictions. |
| Contextual emoji analysis | Partial | Categorizes emoji posts by agreement between with-/without-emoji sentiment predictions, emoji-only, neutral text, or unavailable. It does not learn independent cultural meanings or use emoji sentiment priors. |
| Cross-language comparisons | Implemented for a multilingual input dataset | Calculates sentiment/intent distributions, Jensen–Shannon divergence, bootstrap intervals, and emoji frequency Spearman correlations. Downloaded English and Hindi are currently separate single-language datasets, so they cannot be compared to each other through one dataset ID as downloaded. |
| Model evaluation | Implemented conditionally | Gold-vs-prediction accuracy, classification report, confusion matrix, macro-F1 bootstrap interval, plus majority and TF-IDF baselines. No neural model metric is currently available without predictions. |
| Manual annotation | Partial | Can export a language-proportional blind sample, import manual intent/sentiment columns, and calculate Cohen's kappa in a helper. No kappa API route/UI or adjudication workflow. |
| Dashboard | Implemented | Ten Streamlit navigation pages call the API and render tables, metrics, and Plotly charts. It is not a React/Vite frontend. |
| Fine-tuning, T0/T2 intent, emoji lexicon | Not implemented | No training loop, fine-tuned head, emoji-prior classifier, or Emoji Sentiment Ranking dataset is present. |
| Notebooks | Not present | No `notebooks/` folder exists in the inspected project tree. |

### 1.3 Local data and verified run status

The local SQLite registry lists two processed Cardiff datasets. Each source
language began with 3,033 rows (1,839 train, 324 validation, 870 test) and
balanced 3-class labels in those original split files.

| Registered dataset | Rows after preprocessing | Rows with emojis | Emoji-only rows | Language |
|---|---:|---:|---:|---|
| `tweet_sentiment_multilingual_en` | 3,021 | 65 | 0 | English (`en`) |
| `tweet_sentiment_multilingual_hi` | 2,966 | 29 | 8 | Hindi (`hi`) |

The English data card records 11 retweets removed, one near-duplicate removed,
and no overlength rows. The Hindi card records 49 retweets, six overlength
records, three exact duplicates, and nine near-duplicates removed. Rates and
counts are specific to these checked-out local data and pipeline run; they are
not general dataset properties.

The processed Parquet records contain gold sentiment and preprocessing fields,
but no non-null sentiment predictions or intent predictions were found. The
English metrics artifact contains:

| Baseline (English dataset) | Accuracy | Macro-F1 | Train rows | Test rows |
|---|---:|---:|---:|---:|
| Majority-class baseline | 0.3318 | 0.1661 | 1,831 | 868 |
| Character TF-IDF + logistic regression | 0.5426 | 0.5371 | 1,831 | 868 |

These are observed baseline results saved in the local metrics file, **not**
neural-model results. The same file explicitly reports `n: 0` for
gold-versus-model evaluation because `sent_pred` is absent. Hindi preprocessing
data, figures, and a manifest exist, but no Hindi metrics JSON was found.

### 1.4 What was inspected

The audit included all project-owned Python application files, the scripts,
tests, YAML, requirements, package metadata, environment example, README,
annotation/data/methodology documents, and the original technical report.
The local dataset registry, Parquet schemas and row counts, generated metrics
and figures, and model directories/cache were also inspected.

Large `.venv`, Hugging Face dataset cache, bytecode, and generated artifact
contents are not source-code modules. The `.github/modernize/.runtime` hooks
and generated `src/emolingua.egg-info` are tooling/packaging artifacts, not
EmoLingua runtime features. No notebooks, React files, Docker configuration,
or CI/test fixture directories were found.

## 2. Technology stack

### 2.1 Runtime and libraries actually used

The environment inspected here runs Python 3.11.5. Package versions below are
the versions observed in this `.venv`, not pinned exact versions in the
requirements file.

| Technology | Observed version | What it is and where/how this project uses it |
|---|---:|---|
| Python | 3.11.5 | Application language. API, preprocessing, models, scripts, UI, and tests are Python. `pyproject.toml` allows Python 3.10–3.12. |
| FastAPI | 0.167.0 | Python HTTP API framework. Routes and validation are in `src/emolingua/api/main.py`. |
| Uvicorn | 0.56.0 | ASGI server that runs the FastAPI app from the documented command. |
| Pydantic | 2.14.4 | Validates prediction and process request bodies (`PredictRequest`, `BatchRequest`, etc.). |
| Streamlit | 1.68.0 | Python dashboard framework. `frontend/app.py` renders the UI; there is no separate JavaScript frontend. |
| Requests | 2.34.2 | Streamlit makes HTTP calls to the configurable API base URL. |
| Pandas | 2.3.3 | Dataframe transformations, CSV/JSON parsing, aggregations, and Parquet-facing workflows throughout the app. |
| PyArrow | 23.0.1 | Parquet engine used by pandas for raw and processed records. |
| SQLite (`sqlite3`) | Python standard library | `data/manager.py` stores dataset metadata in `data/metadata.sqlite3`. No ORM is used. |
| Hugging Face Hub client | 0.36.2 | `hf_hub_download` fetches source dataset files in `scripts/download_datasets.py`. |
| Transformers | 4.57.6 | `AutoTokenizer` and `pipeline` load and run pretrained sentiment and zero-shot models in `models/registry.py`. |
| PyTorch | 2.15.0+cpu | Tensor/model runtime used by Transformers; registry checks CUDA availability and otherwise chooses CPU. |
| SentencePiece | 0.2.3 | Tokenization dependency for multilingual transformer tokenizers; source code uses `AutoTokenizer`, not SentencePiece APIs directly. |
| `emoji` | 2.16.0 | Emoji extraction, removal, and text descriptions in `data/emoji_utils.py`, `models/sentiment.py`, and `viz/plots.py`. |
| `regex` | 2026.12.10 | Unicode-aware control-character and script/text processing in `data/emoji_utils.py`. |
| `langid` | 1.1.6 | Cached language identifier in `data/lid.py`. |
| RapidFuzz | 3.14.7 | Near-duplicate comparison with `rapidfuzz.fuzz.ratio` in `data/preprocess.py`. |
| NumPy | 2.2.6 | Random sampling/bootstrap, arrays, and numerical calculations in evaluation and cross-language analysis. |
| SciPy | 1.17.1 | Jensen–Shannon distance and Spearman correlation helpers in `analysis/crosslingual.py`. |
| scikit-learn | 1.9.1 | Classification metrics, Cohen's kappa, TF-IDF and logistic-regression baseline. |
| Plotly | 6.9.0 | Interactive dashboard charts via `plotly.express`. |
| Matplotlib | 3.11.2 | Static PNG generation in `viz/plots.py`. |
| Seaborn | 0.13.2 | Static statistical chart styling and sentiment chart. |
| PyYAML | 6.0.4 | Reads intent taxonomy in API and pipeline. |
| python-dotenv | 1.2.4 | Loads optional project `.env` settings in `config.py` and dashboard. |
| python-multipart | 0.0.34 | Parses multipart upload forms/files in FastAPI. |
| pytest | 8.4.2 | Runs the three project test modules. |
| HTTPX | 0.29.0 | Used by FastAPI/Starlette `TestClient` in API tests. |

### 2.2 Installed but not directly used, and planned-but-absent tools

* `datasets` 4.8.5 and SQLAlchemy 2.1.10 happened to be installed in the
  environment when inspected, but there are no project imports for them.
  `datasets` was removed from the current `requirements.txt`; the downloader
  uses direct Hub file downloads because Cardiff's dataset script is not
  supported by current `datasets`.
* `sentencepiece` is installed as tokenizer support, but there is no direct
  project import of that package.
* There is no `fasttext`, Lingua, Indic NLP toolkit, spaCy, NLTK, ONNX Runtime,
  PEFT, Jupyter notebook stack, React, TypeScript, Vite, Tailwind, or Recharts
  implementation.
* `requirements.txt` uses bounded version ranges, not a fully locked,
  hash-pinned reproducibility lockfile.

### 2.3 Configuration and run commands

`src/emolingua/config.py` reads `.env`, establishes project-relative `data`,
`models`, and `outputs` paths, and reads model names, `DEVICE`, `BATCH_SIZE`,
`MAX_LENGTH`, `INTENT_THRESHOLD`, and random seed from environment variables.
`.env.example` defaults to CPU/GPU auto-selection, batch size 8, max length 128,
threshold 0.5, local model cache, and API URL on localhost. A process-level
`HF_HOME` environment variable can override the example cache path.

`pyproject.toml` declares package metadata and setuptools source discovery
under `src`. The documented commands are:

```powershell
python scripts\download_datasets.py --dataset tweet_sentiment_multilingual --languages english hindi
python scripts\download_models.py --model sentiment
python scripts\download_models.py --model intent
uvicorn emolingua.api.main:app --host 127.0.0.1 --port 8000
streamlit run frontend\app.py
python -m emolingua.pipeline --input data\my_posts.csv --language hi
pytest
```

The download commands need network access. The model scripts do not install
packages and do not fine-tune models.

## 3. Dataset analysis

### 3.1 Dataset sources: implemented vs documented candidates

| Dataset | Source and URL | Implementation/local evidence | Role and labels |
|---|---|---|---|
| CardiffNLP `tweet_sentiment_multilingual` | [Hugging Face dataset](https://huggingface.co/datasets/cardiffnlp/tweet_sentiment_multilingual) | Downloaded English and Hindi JSONL train/validation/test files; normalized Parquet splits under `data/raw/datasets/tweet_sentiment_multilingual/`. Local manifest and raw cache exist. | Primary source of actual three-class sentiment annotations. Raw integer IDs 0/1/2 are mapped by downloader to `negative`/`neutral`/`positive` in `sent_gold_orig`; source split names are retained. |
| TweetEval `emoji` | [CardiffNLP TweetEval](https://huggingface.co/datasets/cardiffnlp/tweet_eval), `emoji` config | Downloader has a Hub Parquet path. No local TweetEval files or registry entry were found. | Optional English emoji-class task; source label is kept as `source_label`, not treated as sentiment. Not run in this workspace. |
| TweetEval `irony` | Same repository, `irony` config | Downloader path exists; no local files. | Optional English irony task. No irony classifier or evaluation run is implemented. |
| GoEmotions `simplified` | [Google Research GoEmotions](https://huggingface.co/datasets/google-research-datasets/go_emotions) | Downloader path exists and drops `author`; no local data found. | Optional English Reddit emotion data. Source labels are retained as source labels; no emotion-specific model workflow is implemented. |
| DravidianCodeMix | [GitHub project](https://github.com/bharathichezhiyan/DravidianCodeMix-Dataset) / [Zenodo record](https://zenodo.org/record/4750858) | Mentioned in docs/report only. No importer, downloaded file, or local record. | Potential Kannada/Tamil/Malayalam-English code-mixed source. Do not claim it was used. |
| IndicSentiment | [AI4Bharat Hugging Face dataset](https://huggingface.co/datasets/ai4bharat/IndicSentiment) | Mentioned as optional in documentation, but no downloader/local data or use in code. | Not used for emoji statistics or model evaluation in the inspected state. |
| Emoji Sentiment Ranking | [Novak et al. paper](https://arxiv.org/abs/1509.07761) | Proposed in original report only; no lexicon file or code exists. | Not used as a rule-based baseline or prior. |

The project downloader supports the eight Cardiff language config names Arabic,
English, French, German, Hindi, Italian, Portuguese, and Spanish. The local
registry confirms only English and Hindi. No dataset was generated or manually
labelled in the repository; the Cardiff source labels are actual dataset
annotations. User uploads and manual annotations are supported but no
user-created/uploaded dataset was counted in the local registry at inspection.

### 3.2 Local file layout and verified columns

```text
data/
  metadata.sqlite3
  raw/
    tweet_sentiment_multilingual_en.parquet
    tweet_sentiment_multilingual_hi.parquet
    datasets/
      download_manifest.json
      tweet_sentiment_multilingual/
        english_{train,validation,test}.parquet
        hindi_{train,validation,test}.parquet
    hf_cache/                       # downloaded Cardiff JSONL Hub cache
  processed/
    tweet_sentiment_multilingual_en.parquet
    tweet_sentiment_multilingual_en_data_card.json
    tweet_sentiment_multilingual_hi.parquet
    tweet_sentiment_multilingual_hi_data_card.json
  annotations/                     # currently only placeholder
```

The local metadata database stores dataset id/name/source/languages/row count,
licence note, raw and processed paths, and a processed flag. Parquet is used
for source and processed records. The split Parquet files each contain
`text`, `label`, `lang`, `source`, `split`, and `sent_gold_orig`.

Processed records contain source fields and derived columns such as
`text_raw`, `text_clean`, `lang_pred`, `lang_mismatch`, `script`,
`emoji_details`, `emojis`, `emoji_base`, `emoji_set`, `n_emoji`, `emoji_pos`,
`text_noemoji`, `emoji_only`, `sent_gold`, label provenance, `uid`, and
`text_eligible`. There are also columns initialized for prediction/manual
provenance. No model prediction columns with non-null predictions were present.

### 3.3 Data loading and label handling

`scripts/download_datasets.py` calls `hf_hub_download` for Cardiff JSONL files,
reads each with pandas, writes a Parquet copy, concatenates successful splits,
and calls `register_dataset`. For TweetEval and GoEmotions it expects split
Parquet objects in the Hub repository. Failed individual split downloads are
logged; the helper errors only if no split was obtained, so a partially fetched
dataset could be registered.

`data/manager.py` writes uploaded or downloaded source frames to
`data/raw/<dataset_id>.parquet`. SQLite registration uses stable IDs for the
downloaded Cardiff datasets and a generated short UUID for ordinary uploads.
`load_dataset` selects raw/processed Parquet. `save_processed` writes Parquet
and a data-card JSON and updates the DB row.

Cardiff's downloaded integer label is explicitly mapped by the downloader:
`0 -> negative`, `1 -> neutral`, `2 -> positive`. `preprocess_records` then
prefers `sent_gold_orig`, retains original values, maps recognized strings to
the three sentiment classes, and leaves unknown numeric values unmapped rather
than guessing. Other source tasks' labels are stored as `source_label`, not
silently treated as polarity. Model predictions are separate from source and
manual label columns.

### 3.4 Local counts and data caveats

The original English and Hindi downloaded split sizes were the same:
1,839 train + 324 validation + 870 test = 3,033 rows per language. Each split
was class-balanced in the inspected Parquet files (e.g. train: 613 per class;
validation: 108 per class; test: 290 per class).

After preprocessing, English retained 3,021 rows with 65 emoji-containing
posts (about 2.15%) and Hindi retained 2,966 with 29 emoji-containing posts
(about 0.98%). This low emoji count—especially Hindi—limits emoji-conditional
inference and comparisons. Dataset language labels are operational labels,
not nationality or culture. The data source/platform and sampling period also
limit generalization.

## 4. NLP and machine-learning implementation

### 4.1 Text normalization and record preparation

**Implementation:** `data/emoji_utils.py:normalise_text` and
`data/preprocess.py:preprocess_records`.

1. Select `text_raw` if present, otherwise `text`; fill missing text with an
   empty string.
2. Normalize Unicode to NFC.
3. Replace most control/format characters with spaces but preserve newline,
   tab, zero-width joiner, and variation selector needed for emoji/text
   handling; collapse repeated whitespace.
4. Replace emails with `<email>`, URLs with `http`, handles with `@user`, and
   phone-like patterns with `<phone>`.
5. Keep original input text in `text_raw`; normalized text is `text_clean`.
6. Preserve supplied source language/splits, map sentiment separately, and
   calculate eligibility and data-card statistics.

**Why:** consistent matching, fewer direct identifiers in downstream text,
retained auditability, and a separate emoji-masked view.

Illustrative input: `Hi @alex, call me at 555-123-4567 😊`
could normalize to a string similar to `Hi @user, call me at <phone> 😊`.
Exact phone matching depends on the implemented regex; this is a format
illustration, not a claimed runtime trace.

Dataset preparation filters records by (a) normalized retweet prefix
`RT @user`, (b) length above 512 characters, (c) exact duplicate
case-folded text within a language, and (d) near duplicate. Near-duplicate
candidates are bucketed by language, length/20, and first eight case-folded
characters; `rapidfuzz.fuzz.ratio` of at least 95 removes a later candidate.
Rows marked `text_eligible` have at least two non-word-stripped non-emoji
characters. Emoji-only records are flagged, not categorically removed from
frequency analysis.

For records with no supplied non-`none` split, `_stratified_splits` shuffles
within `(lang, sent_gold)` strata with seed 42, assigning approximately 10%
test, 10% validation for sufficiently large strata, remainder train. Existing
source splits are preserved. If a dataset has any non-`none` split, missing
split values are not automatically filled.

### 4.2 Language detection and script identification

**Implementation:** `data/lid.py:detect_language`, `detect_script`, and
`_dominant_indic_script`.

* The supplied dataset/user language is retained as `lang` when present.
  Text-based prediction is recorded separately as `lang_pred`; a mismatch flag
  is computed.
* Devanagari, Kannada, Tamil, and Malayalam Unicode ranges map directly to
  `hi`, `kn`, `ta`, and `ml`. This is a script heuristic, not general language
  understanding.
* Otherwise, fewer than 15 alphabetic characters returns no language
  prediction. Longer text is classified by a cached `langid` identifier and
  accepted only if its normalized confidence is at least 0.6.
* `detect_script` can return `latin`, one of those four Indic scripts, `mixed`,
  `other`, or `unknown`. It does not specifically identify every supported
  language's script or transliteration.

**Example:** Kannada-script `ನಮಸ್ಕಾರ` maps to the Kannada script/language
shortcut (`kn`). Romanized Kannada is not detected by this Unicode shortcut
and can be mistaken for another Latin-script language.

### 4.3 Emoji extraction and normalization

**Implementation:** `data/emoji_utils.py:extract_emojis`, `base_emoji`,
`remove_emojis`, and `as_list`; wired by `preprocess_records`.

`emoji.emoji_list()` returns emoji sequences and their start/end offsets.
Relative position is `match_start / max(len(text), 1)`. `emojis` keeps
original sequences and repeats. `emoji_base` removes skin-tone modifiers and
text-vs-emoji variation selectors; `emoji_set` deduplicates base forms while
preserving first order. ZWJ sequences and flags are treated as emoji by the
emoji library. `remove_emojis` uses `emoji.replace_emoji`.

**Example:** `Great job 👏👏` gives two original emoji observations; its unique
emoji set contains one base `👏`. The API frequency endpoint can choose raw or
base forms with its `base` flag.

### 4.4 Frequency, position, and co-occurrence statistics

**Implementation:** `analysis/emoji_stats.py`.

`emoji_frequency` iterates through records and computes per language and emoji:

* `count`: total emoji occurrences (repeated emoji in one post count repeatedly)
* `doc_freq`: number of distinct posts containing the emoji
* `pct_posts`: `doc_freq / unique UID count for language * 100`
* `mean_position`: average relative offset of occurrences.

`emoji_cooccurrence` builds per-post transactions. For emoji pairs it counts
posts containing both distinct emojis; for word associations it uses
case-folded whitespace tokens longer than two characters and `isalpha()`.
It reports normalized PMI:

`NPMI(x,y) = log(P(x,y)/(P(x)P(y))) / -log(P(x,y))`

Pairs below `min_count` are filtered and the top `top_k` by NPMI returned.
This tokenization is simple and not a linguistically aware tokenizer; word
statistics for Indic scripts/code-mixing should be interpreted cautiously.

### 4.5 Sentiment inference

**Implementation:** `models/registry.py:ModelRegistry.predict_sentiment` and
`models/sentiment.py:classify_records`.

`classify_records` sends eligible `text_clean` to the sentiment pipeline, then
sends the same texts with emoji removed for a second pass. Outputs are assigned
to `sent_pred`, `sent_prob`, `sent_pred_noemoji`, and
`sent_prob_noemoji`; the positive probability difference is stored as
`emoji_sentiment_shift`. Source gold is not overwritten. If a record is not
eligible for text-based sentiment, it does not receive sentiment output.

`ModelRegistry` loads the model/tokenizer lazily (on first prediction) under a
thread lock; CPU is selected when CUDA is unavailable, or a requested CUDA
device that does not exist triggers an explicit error. Inference uses configured
batch size 8, truncation, and max length 128. Transformer output labels are
normalized to negative/neutral/positive (including `LABEL_0/1/2` fallback
mapping) and probabilities are normalized to sum to one.

**Emoji ablation example (conceptual):** compare model probabilities for
`"Thanks for helping 🙏"` and `"Thanks for helping"`. The measured difference
would be a model response to changing the input—not proof that the emoji caused
the sentiment or has a universal meaning. No actual model outputs are available
in this workspace.

### 4.6 Intent classification

**Implementation:** taxonomy in `configs/intent_taxonomy.yaml`;
`ModelRegistry.predict_intent`; orchestration in
`models/sentiment.py:classify_records`.

The taxonomy has ten labels:
`affection`, `agreement`, `gratitude`, `praise`, `humor`, `sarcasm`,
`frustration`, `request_question`, `greeting`, and `other`.

The implementation uses Transformers' `zero-shot-classification` pipeline
with multilingual NLI model, a single-label-independent (`multi_label=True`)
scoring mode, and English hypothesis template:
`The writer is expressing {}.` The premise includes cleaned text and appended
English emoji descriptions produced by `emoji.demojize`. The top three
candidate labels/scores are retained; best score below the configured 0.5
threshold becomes `uncertain`. Predictions are tagged as model-generated.

Sentiment describes polarity; intent describes what the writer is doing.
For example, gratitude and request can both have neutral or positive sentiment.
That conceptual distinction is represented in code, but model output quality
is unverified without the checkpoint and manual gold labels.

No supervised intent dataset, T0 emoji-prior model, T2 fine-tuning, translated
hypothesis ablation, or confidence-threshold calibration is implemented.

### 4.7 Context-aware emoji interpretation

`analysis/context.py:context_summary` counts, for posts containing the queried
base emoji:

* `emoji_only` when no text remains or record is flagged emoji-only
* `unavailable` if either sentiment prediction is missing
* `text_neutral` when the without-emoji prediction is neutral
* `congruent` when with- and without-emoji labels match
* `incongruent` when labels differ.

This is a simple prediction-agreement heuristic. It is not a trained
context-sensitive emoji model, does not compare sentiment against a lexicon or
empirical language-specific emoji prior, and does not compute token windows
around emoji. With model weights absent, existing non-emoji posts are expected
to be unavailable rather than meaningfully classified.

### 4.8 Cross-language comparisons

**Implementation:** `analysis/crosslingual.py`.

* `js_divergence` aligns label categories, normalizes distributions, and
  returns squared base-2 Jensen–Shannon distance.
* `compare_distributions` filters rows containing the selected base emoji and
  non-null target label, computes each language's proportions, then pairwise
  JSD and 95% intervals from 1,000 multinomial draws with seed 42.
* `frequency_rank_correlation` pivots emoji counts by language and computes
  pairwise Spearman rho and p-values.

The comparison supports a chosen sentiment/intent column. Results are
descriptive and sample-dependent. With current registry data (one language per
downloaded dataset ID), combining languages requires a single multilingual
uploaded/registered dataset; separate English and Hindi IDs are not merged by
the comparison route.

### 4.9 Evaluation and baselines

`evaluation/metrics.py:evaluate_predictions` uses rows with both authentic
gold and prediction labels and reports:

* accuracy;
* per-class precision, recall and F1 plus macro/weighted aggregates via
  scikit-learn `classification_report`;
* macro-F1;
* a row-resampled 95% bootstrap interval for macro-F1 (1,000 resamples,
  seed 42);
* confusion matrix and ordered label list.

`evaluate_by_language` repeats this for each language. The metric helper returns
an explanatory `n: 0` object if required columns or joint non-null rows are
missing.

`models/baselines.py:evaluate_sentiment_baselines` requires gold labels and
source train/test splits. It computes a majority-class baseline and a
character TF-IDF (2–5 character n-grams, up to 200,000 features) plus balanced
logistic-regression baseline (`max_iter=1000`, seed 42). It reports accuracy
and macro-F1; these baselines do not involve the pretrained transformer.

`evaluation/annotation.py:inter_annotator_kappa` can calculate Cohen's kappa
for two UID-aligned annotator tables. It is not exposed as an API operation or
dashboard view.

No model-weighted research result, intent agreement, weighted-F1 top-level
metric, per-script metric table, error-bucket export, Krippendorff alpha,
significance correction, or fine-tuning evaluation was found. The actual
English baseline numbers in §1.3 are the only saved performance metrics
identified locally.

## 5. Pretrained model explanation

### 5.1 Sentiment model

* **Hugging Face ID:** `cardiffnlp/twitter-xlm-roberta-base-sentiment`
* **Architecture:** XLM-RoBERTa base encoder with a sequence-classification
  head, as indicated by the Cardiff model and used through
  `AutoModelForSequenceClassification` / Transformers pipeline.
* **Purpose:** three-way tweet sentiment classification. Expected labels in
  this project are negative, neutral, positive.
* **Input:** normalized text as a string; inference is batched, truncated to
  128 tokens by default.
* **Output:** label scores/probabilities for all three classes. Project code
  selects the maximum probability and stores all normalized scores.
* **Training status:** externally pretrained/fine-tuned checkpoint loaded for
  inference; this project contains no model training or fine-tuning code.

### 5.2 Intent model

* **Hugging Face ID:**
  `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`
* **Architecture:** multilingual DeBERTa-v3 base sequence classifier trained
  for natural-language inference; used as a zero-shot classification model.
* **Purpose:** score the ten candidate communicative-intent labels without
  project-specific supervised training.
* **Input:** premise (text plus demojized emoji names) and English hypothesis
  template for each candidate label.
* **Output:** candidate labels and scores, sorted by Transformers; EmoLingua
  keeps the top three and applies its uncertainty threshold to the top score.
* **Training status:** pretrained NLI checkpoint; no project intent fine-tuning.

### 5.3 Tokenizer, loading, and observed availability

The download helper uses `AutoTokenizer.from_pretrained` and
`AutoModelForSequenceClassification.from_pretrained` for both model IDs.
Runtime `ModelRegistry` separately loads `AutoTokenizer` and a Transformers
pipeline, passing the configured cache directory and CPU/GPU device. Tokenizer
subword vocabulary/embedding lookup is part of each pretrained model stack;
the application has no separately trained embedding model or hand-built word
vectors.

The project's `models/` folder contained only `.gitkeep`; there were no model
weight files in the local model cache checked. A separate cache visible to the
process contained only a few sentiment tokenizer/config files, not a usable
model weight file; no intent model cache was found. Consequently:

* the API health response reports models as not loaded until first use;
* loading/prediction is not verified and should fail with
  `MODEL_UNAVAILABLE` until valid model weights can be downloaded or supplied;
* no actual per-example sentiment or intent values can honestly be included.

### 5.4 Prediction pipeline example (format-only)

For illustrative request `{"text":"Thanks for your help 🙏","language":"en"}`:

1. Pydantic validates nonblank text and length (maximum 1,000 characters).
2. `preprocess_records` normalizes, detects script/language, and extracts emoji.
   Prediction mode disables dataset-level filtering so duplicates, retweets,
   and long (up to request limit) text do not disappear or reorder results.
3. The sentiment model receives text with emoji and text without emoji.
4. The intent model receives text plus an English emoji description.
5. The API returns a structure in this form (scores below are placeholders,
   not predictions):

```json
{
  "id": null,
  "language": {"value": "en", "source": "user", "script": "latin"},
  "emojis": ["🙏"],
  "sentiment": {
    "with_emoji": "<label-to-probability mapping>",
    "without_emoji": "<label-to-probability mapping>",
    "emoji_shift": "<positive-probability difference>"
  },
  "intent": {
    "tier": "T1",
    "top": [{"label": "<taxonomy label>", "score": "<model score>"}],
    "label": "<best label or uncertain>",
    "uncertain": "<boolean>"
  },
  "congruence": "<congruent|incongruent|emoji_only|text_neutral>",
  "label_source": "model_prediction",
  "notes": ["Predictions are model estimates, not validated cultural meanings."]
}
```

Actual API sentiment values are probability mappings, not nested `{label,probs}`
objects. Actual intent results may contain up to three labels. The user's
language is reported as user-provided; otherwise code uses prediction LID,
fallback detection, then `und`.

## 6. End-to-end application workflow

### 6.1 Detailed implemented flow

```mermaid
flowchart TD
    A[Public Cardiff files or user CSV/JSON/JSONL] --> B[Download helper or FastAPI upload]
    B --> C[Pandas DataFrame]
    C --> D[Register source Parquet and SQLite metadata]
    D --> E[preprocess_records]
    E --> E1[NFC and identifier normalization]
    E --> E2[Language and script audit]
    E --> E3[Emoji extraction and text-without-emoji]
    E --> E4[Dataset-only retweet, length, exact and near-dedup filters]
    E1 --> F[Processed DataFrame plus data card]
    E2 --> F
    E3 --> F
    E4 --> F
    F --> G[Parquet processed store]
    F --> H[Emoji frequency and NPMI tables]
    F --> I[Static Matplotlib/Seaborn figures]
    F --> J[Majority and TF-IDF baselines]
    F --> K[Optional pretrained inference]
    K --> K1[XLM-R sentiment on text with emoji]
    K --> K2[XLM-R sentiment on text without emoji]
    K --> K3[mDeBERTa NLI zero-shot intents]
    K1 --> L[Predictions stored in separate columns]
    K2 --> L
    K3 --> L
    L --> M[Gold-vs-prediction evaluation when both exist]
    G --> N[FastAPI analysis, evaluation and export routes]
    H --> N
    I --> O[outputs/ PNG, CSV, JSON manifest]
    J --> O
    M --> N
    P[Streamlit pages] <--> N
    N --> Q[API JSON/CSV/JSON/Markdown responses]
    Q --> P
```

**Important distinction:** the API dataset-processing job currently calls the
full non-model `run_pipeline` when models are unchecked. When model options are
checked it has a separate preprocessing/inference path that writes processed
records and an emoji-frequency CSV; that branch does not run every static
figure, baseline, and manifest step that `run_pipeline` performs.

### 6.2 Short college-presentation explanation

“EmoLingua accepts multilingual text posts and keeps their original sentiment
annotations separate from anything predicted by a model. It cleans text,
detects script and likely language, extracts emoji sequences, and calculates
how frequently emojis appear and which emojis or words occur with them. If
pretrained model weights are available, it compares sentiment predictions on
the post with and without its emoji and uses a multilingual zero-shot model to
estimate communicative intent. FastAPI provides the analysis and export
endpoints, and a Streamlit dashboard lets a user browse datasets, charts,
comparisons, predictions, and annotations. Comparisons are descriptive; they
do not prove an emoji has one fixed cultural meaning.”

### 6.3 Application entry points and persistence

* Backend: `uvicorn emolingua.api.main:app --host 127.0.0.1 --port 8000`.
* Frontend: `streamlit run frontend\app.py` (normally port 8501).
* Batch/local pipeline: `python -m emolingua.pipeline --input ...`, or use
  `--dataset-id` for a registered dataset.
* Dataset metadata: SQLite; rows: Parquet; run artifacts: CSV, JSON, PNG.
* API jobs are FastAPI `BackgroundTasks` with status stored in an in-memory
  Python dictionary, not a persistent queue/database table.

## 7. Frontend and backend

### 7.1 Dashboard pages

All pages are functions in `frontend/app.py`; sidebar navigation uses a radio
control. The `api` helper calls `API_BASE_URL` (default
`http://127.0.0.1:8000/api/v1`) with `requests`, shows connection/HTTP errors,
and returns successful responses.

| Page | Actual function and behavior |
|---|---|
| Overview | `page_overview`: health/model/device status, registered/processed counts, dataset table, provenance warning. |
| Dataset Management | `page_datasets`: CSV/JSON/JSONL upload, optional default language, list datasets, select a dataset, request processing, manually refresh in-memory job status. |
| Emoji Frequency | `page_emoji_frequency`: select dataset/language/top K; Plotly bar chart and counts; choose emoji and show emoji/word co-occurrence table. |
| Sentiment Analysis | `page_distribution(..., "sentiment")`: gold/pred/manual label source, counts and Plotly bar; warns under 30 examples. |
| Intent Classification | Same distribution page for intent; source choices are gold/pred/manual, but no model/manual values appear unless inference/annotation exists. |
| Cross-Lingual Comparison | `page_cross_lingual`: choose emoji, languages and sentiment/intent source; grouped proportion bars, JSD table, frequency rank correlation, small-cell warning. It depends on a single dataset having multiple languages. |
| Contextual Emoji Analysis | `page_context`: emoji and language selectors, displays congruent/incongruent/neutral/emoji-only/unavailable counts. |
| Model Evaluation | `page_evaluation`: displays metrics only if rows with gold and predictions exist; then reports metrics, baselines, per-language and manual-intent comparisons. |
| Text Prediction | `page_predict`: single text and language form; optional CSV batch up to 256 rows; shows output and allows JSON download. Requires models to be loadable. |
| Export Results | `page_export`: download CSV/JSON/Markdown record export, blind annotation CSV, and import manual labels. |

Plotly creates interactive dashboard bars; Matplotlib/Seaborn creates saved
static top-emoji and sentiment-by-language PNGs. Empty states and low sample
warnings are present. The UI shows source labels and caveats but has no user
authentication, no React app, and no browser-side model inference.

### 7.2 API routes

All routes are prefixed `/api/v1`. “Input/output” below reflects
`src/emolingua/api/main.py`.

| Method and route | Input | Output/purpose |
|---|---|---|
| `GET /health` | None | `{status, models:{sentiment,intent}, device}`. Model flags indicate loaded-in-memory registry objects, not weight availability. |
| `GET /datasets` | None | Dataset registry list with id/name/source/languages/row count/licence/processed flag. |
| `POST /datasets/upload` | Multipart `file`, form `name`, optional `default_language` | HTTP 201; `{dataset_id,n_rows,warnings}`. Only `.csv`, `.json`, `.jsonl`, UTF-8, max 50 MB; must contain `text` or `text_raw`; nonempty records. |
| `POST /datasets/{dataset_id}/process` | JSON `{models:boolean,intent:boolean}` | HTTP 202; `{job_id}`. Schedules preprocessing with optional inference. |
| `GET /jobs/{job_id}` | Job ID path | In-memory queued/running/completed/failed status with progress/message and optional error/result. |
| `GET /datasets/{dataset_id}/emoji-stats` | Optional `lang`, `top_k` 1–500 (default 20), `min_count` >=1, `base` bool | `{lang,items,label_source:"observed_counts"}`; each item has emoji count/doc frequency/post percentage/mean position. |
| `GET /datasets/{dataset_id}/cooccurrence` | Optional `lang`, `emoji`; `kind=emoji|word`; top K 1–500; `min_count` | `{items:[{a,b,count,npmi}],metric:"NPMI"}`. |
| `GET /datasets/{dataset_id}/distribution` | `axis=sentiment|intent`, source `gold|pred|manual`, optional `lang`,`emoji` | `{n,labels,insufficient,label_source}` or empty-label message if column absent. |
| `GET /datasets/{dataset_id}/compare` | Required `emoji`, optional comma-separated `langs`; `axis=gold|pred|intent_pred|intent_manual` | `{emoji,axis,per_lang,jsd,frequency_rank_correlations}`. |
| `GET /datasets/{dataset_id}/context` | Required `emoji`, optional `lang` | Count categories from `context_summary`. |
| `POST /predict` | JSON `{"text":"...", "language":null|"en"|...}`; nonblank 1–1,000 characters | One prediction object as described in §5.4; 503 when model unavailable. |
| `POST /predict/batch` | JSON `{"items":[{"id":?,"text":"...","language":?}]}`; 1–256 items, each text 1–1,000 chars | `{"results":[...]}`; preserves order and avoids dataset dedup/filter behavior. |
| `GET /evaluation/{run_id}` | Dataset ID | Overall and per-language sentiment metrics, manual-gold intent metrics, TF-IDF/majority baselines; empty metrics where predictions/annotations are absent. |
| `GET /annotation/sample/{dataset_id}` | Optional `lang`, `n` default 200 | Blind CSV with `uid,lang,text,intent,sentiment,emoji_role,confidence,notes`. |
| `POST /annotation/import/{dataset_id}` | Multipart annotated CSV | Merges `uid,intent,sentiment` into manual gold columns; returns number with manual annotations. |
| `GET /export/{run_id}` | `format=csv|json|md` (default CSV) | Streaming processed-record export, or concise Markdown metadata summary. |

### 7.3 Validation and error handling

Pydantic validates prediction input lengths and blank strings and batch item
count. Upload routes validate extension, size, UTF-8 and basic schema. The API
has custom HTTP and request-validation handlers and a 60-request-per-minute
in-memory per-client prediction limiter. Model errors are converted to
`MODEL_UNAVAILABLE`/HTTP 503; other prediction errors are logged and surfaced
as `JOB_FAILED`/HTTP 500. Dataset job exceptions are logged and stored on the
job status. SQLite uses parameterized SQL for dataset lookups/updates.

The error envelope is implemented as `{"error":{...}}` for HTTP and validation
handlers; frontend displays server errors but does not normalize all possible
envelope formats. There is no auth or persistent job queue. The API CORS
allowlist is limited to localhost/127.0.0.1 port 8501, with credentials
disabled.

## 8. Project structure and file responsibilities

### 8.1 Source and support tree

```text
EmoLingua/
├── EmoLingua_Technical_Implementation_Report.md  # original specification
├── EmoLingua_Complete_Project_Analysis.md         # this analysis document
├── README.md                                      # setup, usage, limitations
├── requirements.txt                               # bounded Python dependencies
├── pyproject.toml                                 # package/build/pytest config
├── .gitignore                                     # excludes venv/data/models/outputs
├── .env.example                                   # non-secret runtime defaults
├── configs/
│   └── intent_taxonomy.yaml                       # ten zero-shot labels
├── docs/
│   ├── annotation_guidelines.md                   # annotator definitions/examples
│   ├── data_sources.md                            # sources, licensing cautions
│   └── methodology.md                             # interpretation caveats
├── frontend/
│   └── app.py                                     # Streamlit pages and API client
├── scripts/
│   ├── download_datasets.py                       # Hub data download/adaptation
│   └── download_models.py                         # cache tokenizer/model weights
├── src/emolingua/
│   ├── __init__.py
│   ├── config.py                                  # paths and environment settings
│   ├── pipeline.py                                # offline pipeline and CLI
│   ├── api/
│   │   ├── __init__.py
│   │   └── main.py                                # FastAPI app, routes, jobs
│   ├── analysis/
│   │   ├── __init__.py
│   │   ├── context.py                             # prediction congruence categories
│   │   ├── crosslingual.py                        # JSD, bootstrap, Spearman
│   │   └── emoji_stats.py                         # frequency, NPMI
│   ├── data/
│   │   ├── __init__.py
│   │   ├── emoji_utils.py                         # emoji/text normalization helpers
│   │   ├── lid.py                                 # langid and script heuristics
│   │   ├── manager.py                             # SQLite registry/Parquet storage
│   │   └── preprocess.py                          # cleaning, labels, splits
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── annotation.py                          # blind samples, import, kappa
│   │   └── metrics.py                             # classification metrics/bootstrap
│   ├── models/
│   │   ├── __init__.py
│   │   ├── baselines.py                           # majority and TF-IDF + LR
│   │   ├── registry.py                            # lazy model loading/inference
│   │   └── sentiment.py                           # sentiment ablation/intent fields
│   └── viz/
│       ├── __init__.py
│       └── plots.py                               # static PNG charts
└── tests/
    ├── test_api.py                                # health, validation, batch regression
    ├── test_api_workflow.py                       # upload-to-export integration
    └── test_nlp.py                                # preprocessing and analysis unit tests
```

### 8.2 Data/artifact tree currently observed

```text
data/
├── metadata.sqlite3
├── raw/
│   ├── tweet_sentiment_multilingual_en.parquet
│   ├── tweet_sentiment_multilingual_hi.parquet
│   ├── hf_cache/datasets--cardiffnlp--tweet_sentiment_multilingual/...
│   └── datasets/
│       ├── download_manifest.json
│       └── tweet_sentiment_multilingual/
│           ├── english_{train,validation,test}.parquet
│           └── hindi_{train,validation,test}.parquet
└── processed/
    ├── tweet_sentiment_multilingual_en.parquet
    ├── tweet_sentiment_multilingual_en_data_card.json
    ├── tweet_sentiment_multilingual_hi.parquet
    └── tweet_sentiment_multilingual_hi_data_card.json
models/
└── .gitkeep                    # no project-local model checkpoint weights
outputs/
├── tweet_sentiment_multilingual_en_metrics.json
├── tweet_sentiment_multilingual_en_run_manifest.json
├── tweet_sentiment_multilingual_{en,hi}_emoji_{frequency,cooccurrence}.csv
└── figures/tweet_sentiment_multilingual_{en,hi}/
    ├── top_emojis_{en,hi}.png
    └── gold_sentiment_by_language.png
```

### 8.3 Module-to-module relationships

`config.py` establishes shared paths/model settings. Downloader and upload
routes call `data.manager.register_dataset`. Pipeline and API job call
`data.preprocess.preprocess_records`; the latter creates the record columns
consumed by `analysis`, `models`, `evaluation`, and `viz`. API owns the
`ModelRegistry` singleton and calls `classify_records`, then returns records or
analysis through JSON/streamed files. Streamlit never loads data/model weights
directly; it calls these API routes. Tests exercise those layers, including
upload → processing → statistics/comparison → annotation/export.

## 9. Sample execution and example interpretation

### 9.1 Supported illustrative inputs

These are examples a user can submit; any model-dependent labels are
unverified:

* English: `That was exactly what I needed, thank you 🙏`
* Hindi: `आज का दिन बहुत अच्छा है 😊`
* Emoji-only: `😂`
* Contrast for an emoji ablation: `Wonderful, another delay 🙄` and the same
  text without the emoji.

The input page allows auto-detect, English, Hindi, Kannada, Tamil, Malayalam.
The backend accepts any non-empty optional language string; the frontend's
selector is narrower. Script shortcuts work for four Indic scripts; romanized
code-mixed input can be ambiguous.

### 9.2 Actual prediction response contract

No checkpoint weights were available, so this report does not invent an actual
prediction. The API output format in §5.4 is derived from `_predict_items`.
Expected model-dependent field values are not known until models are downloaded
and run.

### 9.3 Verified visual and analytical outputs

The local output folder contains four static PNGs: top observed emoji charts
and gold sentiment-by-language bars for English and Hindi. It also contains
emoji frequency and co-occurrence CSVs, an English baseline metrics JSON, and
run manifests. The live API/dashboard was previously smoke-tested in this
workspace; the dataset listing and emoji stats endpoints responded, and the
Streamlit page rendered. Emoji frequency values are observed counts, not
predicted labels. No visualization generated here is a neural-model result.

## 10. Evaluation and results

### 10.1 Implemented metrics and where they live

| Metric/process | Implementation | Available when |
|---|---|---|
| Accuracy | `evaluation/metrics.py:evaluate_predictions`; `sklearn.metrics.accuracy_score` | Gold and predictions both present. |
| Precision, recall, per-class F1 | `classification_report` output in `per_class` | Same. |
| Macro-F1 | `f1_score(..., average="macro")` | Same. |
| Macro-F1 95% interval | 1,000 row-resampling bootstrap replicates, seed 42 | Same. |
| Confusion matrix | `confusion_matrix` with configured label order | Same. |
| Language-wise evaluation | `evaluate_by_language` | Same, with `lang` column. |
| Majority baseline | `models/baselines.py` | Authentic gold labels and train/test splits. |
| TF-IDF + logistic regression baseline | Character 2–5 gram vectorizer, balanced LR | Same and at least two train classes. |
| JSD and interval | `analysis/crosslingual.py` multinomial bootstrap | Emoji-conditioned label counts in two or more languages. |
| Emoji frequency rank correlation | Spearman rho/p-value | Frequency table contains two or more languages. |
| Cohen's kappa | `evaluation/annotation.py:inter_annotator_kappa` | Two matching annotation frames with `uid` and label axis. |

The dashboard's Model Evaluation page and `/evaluation/{run_id}` show
gold-versus-model metrics only where labels overlap. API output also includes
baseline metrics. The annotation function for kappa is not wired to API/UI.

### 10.2 Actual versus unavailable results

* **Actual measured locally:** English majority baseline: accuracy 0.331797,
  macro-F1 0.166090; English char-TF-IDF + logistic regression: accuracy
  0.542627, macro-F1 0.537085; trained on 1,831 source-gold train rows and
  evaluated on 868 test rows after preprocessing.
* **Actual local labels:** downloaded source train/validation/test labels are
  balanced across the three Cardiff classes; processed row counts and emoji
  incidence appear in §1.3/§3.4.
* **No measured pretrained sentiment performance:** saved English overall
  evaluation has `n=0` and message `"Columns sent_gold and sent_pred are
  required."`; processed English/Hindi have no model prediction values.
* **No measured intent accuracy/agreement:** no predictions/manual annotations
  were present. The intent outputs are hypothetical until model and annotation
  data are available.
* **No fabricated results:** model scores, precision/recall, JSD comparisons,
  and kappa values are not presented as measured where the required input data
  is absent.

## 11. Limitations, incomplete implementation, and improvements

### 11.1 Current limitations

1. **Model checkpoints missing:** repository model directory has no model
   weights. API model inference, actual sentiment, intent, and contextual
   congruence are unverified until downloaded. Large checkpoints need disk,
   memory, and network access.
2. **Low emoji coverage:** only 65 English and 29 Hindi processed posts contain
   emojis; this is too sparse for robust claims or many per-emoji comparisons.
3. **Dataset breadth:** Cardiff English and Hindi are the only local registered
   datasets. Optional sources are download-script/documentation paths, not
   analyzed local data.
4. **No Kannada source data:** Kannada support in script detection/UI is not
   evidence of Kannada dataset/model performance.
5. **Language identification:** `langid` and script ranges can misclassify
   short text, transliteration, or code-mixing. Dataset-provided language is
   authoritative when supplied.
6. **Context heuristic:** congruence is a comparison of model labels, not
   validated emoji semantics. It has no empirical emoji prior, neighbourhood
   features, or explicit sarcasm detector.
7. **No intent gold corpus:** intent is zero-shot only unless a human imports
   annotations. No T0/T2 models, training, calibration, or model-vs-human
   validation exists by default.
8. **Separate language registrations:** current English and Hindi datasets are
   each single-language, preventing cross-language analysis between those two
   downloaded datasets unless combined into one dataset.
9. **Word co-occurrence tokenizer:** whitespace splitting and alphabetic test
   are weak for Indic scripts, token morphology, and code-mixing.
10. **Processing performance:** preprocessing uses pandas row-wise operations
    and pairwise fuzzy comparisons inside candidate buckets; CPU-only
    processing can be slow. API job progress is coarse and held at a stage
    percentage during long steps.
11. **Job persistence/scale:** API jobs and rate-limit counters live in
    process memory; they disappear on restart and do not coordinate across
    multiple worker processes.
12. **No auth / local-oriented configuration:** default commands bind to
    localhost and CORS is local; production/network exposure would need
    authentication, authorization, deployment hardening, and privacy review.
13. **Annotation workflow:** sample is proportionally stratified by language,
    not by emoji/sentiment/error strata as proposed in the report. Import does
    not validate taxonomy membership or adjudicate conflicts.
14. **Data provenance/licensing:** downloader writes a generic “review current
    dataset card” licence note; researchers must check source terms and avoid
    redistribution of social-media text.
15. **No notebooks/report bundle:** no research notebooks, error-analysis
    export, ZIP bundle, confusion-matrix PNG, or reproducibility lockfile is
    present.

### 11.2 Suggested next improvements (not implemented)

* Download and verify both checkpoints in the project's chosen local cache;
  run one CPU prediction and one end-to-end inference test before claiming
  model functionality.
* Acquire appropriately licensed emoji-rich Kannada/code-mixed and additional
  language data; measure emoji support per language and report minimum sample
  counts.
* Merge/derive a verified multilingual dataset view for cross-language
  comparisons while preserving source platform and split provenance.
* Add tests for model output mapping, missing model response, invalid labels,
  short/emoji-only input, split leakage, NPMI edge cases, and API error
  envelopes.
* Improve performance with vectorized preprocessing, bounded batches, progress
  updates, cached predictions keyed by model revision, and persistent task
  storage if scale requires it.
* Add independent human annotation with multiple fluent annotators and a
  documented agreement/adjudication process. Validate uncertainty threshold
  on held-out manual labels.
* Use script-aware Indic tokenization for word association; distinguish
  transliteration from native script where data supports it.
* Track model/dataset revisions, cache hashes, compute environment, and run
  configuration in manifests; currently manifests log basic versions/platform
  and model IDs, but not all provenance.
* Clarify UI/API failures and distinguish loaded model status from checkpoint
  availability.

## 12. Presentation and viva preparation

### 12.1 Problem statement

Many sentiment systems treat an emoji as a fixed positive/negative signal.
In reality, emoji interpretation depends on words, intent, language, and
conversational context. The practical problem is to build an inspectable
pipeline that measures emoji use and compares model interpretations without
confusing source labels with model guesses or claiming cultural truths from
small datasets.

### 12.2 Objectives and proposed system

The implemented objectives are to preprocess multilingual text, extract emoji
features, analyze frequency and co-occurrence, optionally compare sentiment
with/without emoji, estimate communicative intent with zero-shot NLI, expose
analysis through an API and dashboard, and export data/annotation sheets.

The existing-system limitation motivating the project is fixed lexicon or
language-agnostic emoji polarity. The proposed system combines dataset
sentiment labels, context-preserving model input, emoji masking, intent labels,
language/script metadata, descriptive cross-language statistics, and human
annotation tooling. Its novelty is an integrated exploratory workflow and
explicit label provenance—not a new transformer architecture or proven new
cross-cultural finding.

### 12.3 Two-minute explanation

“My project is EmoLingua, a multilingual emoji sentiment and intent analysis
dashboard. The idea is that the same emoji can be used differently depending
on the text and language, so a fixed emoji-to-sentiment dictionary can be
misleading.

The application accepts CSV, JSON, and JSONL posts, or downloads the Cardiff
multilingual Twitter sentiment dataset. It normalizes text, masks common
identifiers, records language and script information, and extracts emojis,
including their sequence and position. It then calculates emoji occurrence,
document frequency, and emoji/word co-occurrence statistics.

The source sentiment labels are kept distinct from model predictions and
manual annotations. If pretrained weights are installed, a multilingual
XLM-RoBERTa sentiment model analyzes each post both with and without its emoji.
A multilingual DeBERTa NLI model estimates one of ten communication intents
without project-specific training. The FastAPI backend serves these operations
and the Streamlit dashboard presents the results and exports.

In the current local setup, English and Hindi Cardiff datasets are available,
but their emoji counts are small and the pretrained model weights are not
present. I therefore report actual source counts and a TF-IDF baseline, but do
not claim neural-model accuracy or cultural conclusions. More licensed,
emoji-rich data and human validation are required.”

### 12.4 Five-minute technical explanation

“The application is divided into data, analysis, model, evaluation, API, and
presentation layers. `data/manager.py` stores dataset metadata in SQLite and
records in Parquet. The download script fetches Cardiff JSONL files from the
Hugging Face Hub, maps the three Cardiff sentiment IDs, and preserves their
train, validation, and test splits. The upload route supports CSV, JSON, and
JSONL.

`preprocess_records` normalizes Unicode, replaces common direct identifiers,
keeps source text for audit, and records the language supplied by the source
alongside an independent language-detection audit. Script detection uses
Unicode ranges for Devanagari, Kannada, Tamil, and Malayalam; `langid` handles
longer Latin-script text. The emoji library extracts emoji sequences and
positions. Repeated emoji occurrences remain in the occurrence counts, while
document frequency counts each emoji once per post.

The analysis layer calculates emoji frequency and normalized PMI for
emoji/emoji or emoji/word pairs. For language comparisons, the code aligns
label distributions and calculates squared Jensen–Shannon divergence with a
multinomial bootstrap interval. These are descriptive statistics, not
statistical proof of cultural differences.

The model registry lazily loads the Cardiff Twitter XLM-R sentiment checkpoint
and the MoritzLaurer multilingual DeBERTa-v3 NLI checkpoint. Sentiment has a
three-class output. It runs once on text with the emoji and once on text with
emoji removed; the probability difference is an ablation feature. Intent uses
the ten labels in `intent_taxonomy.yaml`, adds demojized emoji names, and scores
English hypothesis templates with the zero-shot NLI pipeline. The best
intent below threshold becomes uncertain. Neither model is fine-tuned in this
project.

Evaluation is strictly conditional on having both authentic gold labels and
predictions. It includes accuracy, per-class precision/recall/F1,
macro-F1, a row bootstrap interval, and confusion matrix. Two train/test
baselines are implemented: majority class and character TF-IDF plus balanced
logistic regression. Manual annotations can be exported/imported, and a helper
calculates Cohen's kappa.

FastAPI exposes dataset, analysis, prediction, evaluation, annotation, and
export routes. Streamlit calls those endpoints and renders ten pages. On the
local data, 3,021 English and 2,966 Hindi records remain after preprocessing.
Only 65 English and 29 Hindi records contain emojis. The English TF-IDF
baseline has measured accuracy about 0.543 and macro-F1 about 0.537 on 868 test
rows; that is not a transformer result. No model checkpoint weights or model
predictions are currently available, so neural performance remains to be
measured. The key limitations are data sparsity, missing Kannada data,
unvalidated zero-shot intent, simple Indic tokenization, and local in-memory
jobs.”

### 12.5 Existing system, proposed system, advantages and limits

* **Existing system:** conventional sentiment classification and fixed
  lexicon-based emoji polarity may ignore language and text context.
* **Proposed system:** one auditable pipeline that compares observed emoji
  statistics, source gold labels, contextual sentiment estimates, and
  human annotations through an API/dashboard.
* **Advantages:** source/prediction/manual separation; model-optional CPU
  design; reproducible seed-based splits and sampling; downloadable tabular
  output; emoji sequence extraction; transparent warnings.
* **Limitations:** no validated project-trained classifier; weights missing
  locally; sparse emojis; only English/Hindi data present; language and
  platform confounding; intent is zero-shot and not validated; context is a
  heuristic.
* **Future enhancements:** add licensed multilingual emoji-rich corpora,
  multiple annotators, calibrated and evaluated intent classification, model
  revision/prediction cache, multilingual dataset aggregation, script-aware
  tokenization, scalable jobs, and security/deployment controls.

### 12.6 Forty-five likely viva questions and accurate answers

1. **What problem does EmoLingua address?**  
   It provides tools to examine how emoji use and model-predicted sentiment or
   intent vary with text and language, rather than assuming a fixed emoji
   polarity.

2. **What does sentiment mean here?**  
   A three-way polarity label: negative, neutral, or positive.

3. **What does intent mean?**  
   The communicative act, such as gratitude, greeting, sarcasm, or request.
   It is a different axis from polarity.

4. **Why are sentiment and intent separate?**  
   A user can express gratitude neutrally, or ask a question positively.
   Intent describes purpose; sentiment describes attitude.

5. **Which frontend is used?**  
   Streamlit in `frontend/app.py`; React/Vite/TypeScript is mentioned in the
   original plan but is not implemented.

6. **Which backend framework is used?**  
   FastAPI with Uvicorn, Pydantic request validation, and API routes in
   `src/emolingua/api/main.py`.

7. **How is dataset metadata stored?**  
   In a SQLite database accessed via Python's `sqlite3` library.

8. **Where are dataset records stored?**  
   As Parquet files, with pandas and PyArrow.

9. **Which local datasets are available?**  
   Cardiff multilingual sentiment English and Hindi; 3,021 and 2,966
   preprocessed rows respectively.

10. **Were Kannada comments used?**  
    No. Kannada script detection exists, but no Kannada dataset is locally
    registered or processed.

11. **What are the Cardiff sentiment labels?**  
    Negative, neutral, and positive; downloader maps IDs 0, 1, and 2 to those
    strings.

12. **How is text cleaned?**  
    NFC normalization, control/whitespace handling, direct-identifier
    placeholders, retweet/length/duplicate filtering for dataset mode.

13. **Is raw text retained?**  
    Yes, as `text_raw` in local processed records. It should be treated as
    potentially sensitive social text.

14. **How are emails and handles handled?**  
    Emails become `<email>`, URLs `http`, handles `@user`, and phone-like
    strings `<phone>`.

15. **How does language identification work?**  
    Dataset language is kept as the assigned language; script shortcuts map
    four Indic Unicode ranges, and `langid` classifies sufficiently long
    remaining text with a confidence threshold.

16. **Can it reliably identify Romanized Kannada?**  
    No such reliability is established. Romanized code-mixed text is a known
    limitation and can be confused with other Latin-script languages.

17. **How are emoji sequences extracted?**  
    `emoji.emoji_list()` extracts matches and positions. It supports grapheme
    sequences such as ZWJ emoji through the emoji library.

18. **Are repeated emojis counted?**  
    Yes, occurrence count includes repeats. Document frequency counts a given
    emoji at most once per post.

19. **What does `emoji_base` do?**  
    It removes skin-tone modifiers and variation selectors while retaining the
    original emoji sequence in `emojis`.

20. **How is emoji position calculated?**  
    Start index divided by string length, giving a relative offset from 0 to 1.

21. **What is NPMI?**  
    Normalized pointwise mutual information, a normalized association score
    based on joint and marginal document probabilities.

22. **How are words tokenized for association?**  
    Simply by whitespace, then case-folded and filtered for alphabetic tokens
    longer than two characters. It is not Indic-aware morphological
    tokenization.

23. **Which sentiment model is configured?**  
    `cardiffnlp/twitter-xlm-roberta-base-sentiment`.

24. **What is XLM-RoBERTa?**  
    A multilingual transformer encoder based on RoBERTa-style training; the
    configured checkpoint has a sequence-classification head for sentiment.

25. **Which intent model is configured?**  
    `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`.

26. **Why use zero-shot NLI for intent?**  
    The application has no built-in gold intent corpus; NLI can score candidate
    label hypotheses without project-specific supervised training. Its output
    still requires evaluation.

27. **Are the models trained in this project?**  
    No. The code loads pretrained checkpoints; there is no fine-tuning loop.

28. **Are model weights currently installed?**  
    No usable weights were present in the project model directory at
    inspection. Do not claim local model inference works until weights are
    downloaded and smoke-tested.

29. **How does the emoji ablation work?**  
    Sentiment is run on text with emoji and again after emoji removal; positive
    probability difference is recorded as `emoji_sentiment_shift`.

30. **Does that prove the emoji caused the change?**  
    No. It measures the model response to two different inputs and is an
    observational ablation, not a causal or cultural conclusion.

31. **How does the same emoji get different interpretations?**  
    The design allows interpretation to depend on surrounding text, language,
    and model scores. The current context measure is only a prediction
    agreement heuristic; the project has not established actual cultural
    differences.

32. **How does the system handle sarcasm?**  
    Sarcasm is a candidate intent label in zero-shot classification and manual
    taxonomy. There is no separate validated sarcasm detector in the app.

33. **What happens when model weights are unavailable?**  
    Model loading/inference raises `ModelUnavailable`; prediction endpoints
    return HTTP 503 with a `MODEL_UNAVAILABLE` error.

34. **What does unsupported language mean here?**  
    The endpoint accepts optional language metadata, but model coverage and
    accuracy are not guaranteed. Detection may return no language or `und`;
    model errors are surfaced rather than inventing a prediction.

35. **How is cross-language distribution difference measured?**  
    Squared base-2 Jensen–Shannon divergence, with intervals from multinomial
    resampling; emoji-frequency ranks can also be compared with Spearman rho.

36. **What is the minimum sample-size rule?**  
    The dashboard warns when a label cell has fewer than 30 records. It is a
    caution threshold, not proof of statistical adequacy.

37. **Which performance metrics are implemented?**  
    Accuracy, per-class precision/recall/F1, macro-F1, bootstrap macro-F1
    interval, and confusion matrix.

38. **What results can you claim now?**  
    Local source row/emoji counts and the saved English majority and TF-IDF
    baselines. No pretrained sentiment or intent performance is measured.

39. **What are the actual English baseline results?**  
    Majority baseline accuracy 0.3318 and macro-F1 0.1661; character TF-IDF +
    balanced logistic regression accuracy 0.5426 and macro-F1 0.5371 on 868
    test rows.

40. **Why is the English neural evaluation empty?**  
    No `sent_pred` values exist in the processed dataset; the metric helper
    explicitly returns `n=0` when the prediction column is absent.

41. **How are intent labels chosen?**  
    Ten candidate strings from `configs/intent_taxonomy.yaml`; the highest
    zero-shot score is selected unless below threshold, in which case output is
    `uncertain`.

42. **How are manual labels added?**  
    Export a blind annotation CSV, fill `uid`, `intent`, `sentiment`, then
    import it. The API stores separate manual-gold columns.

43. **How is annotator agreement calculated?**  
    A helper aligns rows by `uid` and uses scikit-learn Cohen's kappa for two
    annotators; it is not connected to an API endpoint or dashboard page.

44. **Why use both SQLite and Parquet?**  
    SQLite is a lightweight dataset index/status store; Parquet stores
    tabular records efficiently and preserves nested/list-like columns.

45. **What is the project's main research limitation?**  
    The local English/Hindi datasets contain few emoji-bearing posts, while
    model checkpoints and human intent validation are absent. Claims about
    cross-language emoji meaning would be premature.

## Appendix A. Important source map

| File | Main entry/functions | Role |
|---|---|---|
| `src/emolingua/config.py` | module constants | Paths and environment-controlled models/device/batch settings. |
| `src/emolingua/data/emoji_utils.py` | `normalise_text`, `extract_emojis`, `base_emoji`, `remove_emojis`, `as_list` | Text/emoji utilities. |
| `src/emolingua/data/lid.py` | `detect_language`, `detect_script` | Language and script heuristics. |
| `src/emolingua/data/preprocess.py` | `preprocess_records`, `_remove_near_duplicates`, `_stratified_splits` | Record schema, label preservation, filtering and splits. |
| `src/emolingua/data/manager.py` | `register_dataset`, `list_datasets`, `load_dataset`, `save_processed` | SQLite and Parquet persistence. |
| `src/emolingua/analysis/emoji_stats.py` | `emoji_frequency`, `emoji_cooccurrence` | Frequency and NPMI. |
| `src/emolingua/analysis/crosslingual.py` | `js_divergence`, `compare_distributions`, `frequency_rank_correlation` | Pairwise language comparisons. |
| `src/emolingua/analysis/context.py` | `context_summary` | Agreement-based context categories. |
| `src/emolingua/models/registry.py` | `ModelRegistry`, `ModelUnavailable` | Thread-safe lazy Transformers loading and inference. |
| `src/emolingua/models/sentiment.py` | `classify_records` | Sentiment ablation and optional intent columns. |
| `src/emolingua/models/baselines.py` | `evaluate_sentiment_baselines` | Majority and TF-IDF/LR baselines. |
| `src/emolingua/evaluation/metrics.py` | `evaluate_predictions`, `evaluate_by_language` | Classification evaluation. |
| `src/emolingua/evaluation/annotation.py` | `make_annotation_sheet`, `import_annotations`, `inter_annotator_kappa` | Human annotation support. |
| `src/emolingua/viz/plots.py` | `save_figures` | Static charts. |
| `src/emolingua/pipeline.py` | `run_pipeline`, `main` | Offline pipeline and CLI. |
| `src/emolingua/api/main.py` | FastAPI app, schemas, route handlers, `_run_job`, `_predict_items` | Backend entry point. |
| `frontend/app.py` | `page_*`, `api` | Streamlit frontend/API client. |
| `scripts/download_datasets.py` | `download_cardiff`, `download_hf_dataset`, `main` | Dataset download/adaptation. |
| `scripts/download_models.py` | `download`, `main` | Hugging Face tokenizer/model cache download. |
| `tests/test_nlp.py` | preprocessing, emoji, metrics, annotation tests | NLP unit tests. |
| `tests/test_api.py` | health, validation, batch preservation tests | API tests. |
| `tests/test_api_workflow.py` | upload/process/statistics/annotation/export workflow | Integration-style API workflow test. |

## Appendix B. Evidence and interpretation notes

* The original technical report is a proposal/specification. It includes
  candidate datasets, alternate models, React architecture, notebooks,
  fine-tuning, additional metrics, and workflows that are not necessarily
  implemented. This analysis labels those gaps rather than treating report
  prose as runtime evidence.
* Local dataset counts and baseline metrics above were read from actual
  Parquet/data-card/metrics artifacts. Model predictions and pretrained-model
  results were not found.
* The repository's local `.venv` has some packages installed beyond the
  current requirements; installed status alone does not mean the application
  imports or uses them.
* This document is educational documentation, not a dataset redistribution
  licence or a claim that source social-media posts may be republished.
