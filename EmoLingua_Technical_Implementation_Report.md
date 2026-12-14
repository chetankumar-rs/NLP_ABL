# EmoLingua: Cross-Lingual Emoji Sentiment and Intent Analysis
## Technical Implementation Report (agent-ready specification)

**Audience:** AI coding agent (e.g., Antigravity) implementing the project from scratch.
**Conventions:** `[VERIFIED]` = confirmed on the source page while preparing this report. `[VERIFY]` = exists to the author's knowledge but must be checked before use. `[ASSUMPTION]` / `[DECISION]` = open choice, default stated. No experimental results are included or implied; every metric is produced by running the pipeline.

---

## 1. Project Overview

### 1.1 Problem statement
The same emoji (e.g., 😂, 🙏, 😊, 🙄) can signal different sentiments and communicative intents (affection, agreement, sarcasm, frustration, gratitude…) depending on the surrounding text and the language community. Sentiment tools often treat emojis as language-independent polarity cues.

### 1.2 Research gap
- Emoji sentiment lexicons are mostly language-agnostic or European-language based (e.g., Emoji Sentiment Ranking, 751 emojis, 13 European languages `[VERIFIED]` arXiv:1509.07761).
- Public multilingual sentiment data exists; **public multilingual emoji-intent data with gold labels was not found** `[VERIFIED by search; absence is not proof]`. Intent therefore needs manual annotation plus model predictions.
- Indian languages (Hindi, Kannada, Tamil, Malayalam) are under-covered, and are frequently code-mixed with English.

### 1.3 Objectives
| # | Objective | Output |
|---|---|---|
| O1 | Emoji frequency/co-occurrence per language | tables, charts |
| O2 | Sentiment classification (text w/ emoji, and text w/ emoji masked) | per-record labels + probabilities |
| O3 | Communicative-intent classification | per-record labels + confidence |
| O4 | Same-emoji cross-language comparison | divergence scores, side-by-side charts |
| O5 | Manual evaluation of a sample | agreement + error analysis |
| O6 | Dashboard + API to explore and export | web app |

### 1.4 Scope and limitations
- **In scope:** analysis of text posts/comments containing emojis; English + Hindi + Kannada (core); optional Tamil, Malayalam, Spanish, Arabic, French, German, Italian, Portuguese (comparison only).
- **Out of scope:** emoji prediction/generation, image/sticker analysis, chatbots, real-time social-media scraping, user-level profiling.
- **Limitations (state in final report):** "language community" is operationalised as the dataset's language label, not culture or nationality; platform differences (Twitter vs YouTube vs reviews) are confounded with language; model-inferred intent is a hypothesis until manually validated.

---

## 2. Technology Stack

| Layer | Choice | Justification |
|---|---|---|
| Language | Python 3.10–3.12 | NLP ecosystem |
| Data | `pandas`, `pyarrow` (parquet), `datasets` (HF) | fast IO, dataset loading |
| Emoji handling | `emoji` (PyPI) + `regex` (`\X` grapheme clusters) | extract emojis, handle ZWJ sequences, skin tones, flags; `demojize` for text names |
| Language ID | `fasttext` lid.176 `[VERIFY]` or `lingua-language-detector` `[VERIFY]`; Unicode-script heuristic for code-mixed text | fast CPU; script heuristic needed because dataset labels may be Roman-script Kannada |
| Dedup | exact hash + `rapidfuzz` near-dup (threshold 0.95) | simple, CPU |
| Sentiment model (primary) | `cardiffnlp/twitter-xlm-roberta-base-sentiment` `[VERIFIED]` (XLM-R base, tweets; fine-tuned on Ar, En, Fr, De, Hi, It, Es, Pt; labels Negative/Neutral/Positive) | emoji-aware tweet domain, includes Hindi, ~1.1 GB weights |
| Sentiment (alt / fine-tune base) | `cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual` `[VERIFIED]` (fine-tuned on `tweet_sentiment_multilingual`); `FacebookAI/xlm-roberta-base` `[VERIFY]` | comparison and fine-tuning |
| Indic-specialised alt | `google/muril-base-cased` `[VERIFY]`, `ai4bharat/IndicBERTv2-MLM-only` `[VERIFY]` | optional Indic comparison; fine-tune only |
| Intent (zero-shot) | multilingual NLI zero-shot: `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` `[VERIFY]` or `joeddav/xlm-roberta-large-xnli` `[VERIFY]` (large; GPU preferred) | no intent training data exists |
| Intent (supervised, optional) | fine-tune XLM-R base on the manually annotated subset (k-fold CV) | only if annotation ≥ ~150 per class `[ASSUMPTION]` |
| ML utils | `scikit-learn`, `scipy`, `numpy`, `statsmodels` (optional) | metrics, bootstrap, JSD, kappa |
| DL runtime | `torch`, `transformers`, optional `peft` (LoRA), optional `onnxruntime` | CPU fallback, low-VRAM fine-tune |
| Baselines | TF-IDF + LogisticRegression; Emoji Sentiment Ranking lexicon rule | cheap, interpretable |
| Backend | FastAPI + Uvicorn + Pydantic v2 | typed validation, auto OpenAPI, async |
| Storage | SQLite (SQLAlchemy) for metadata/jobs; Parquet for records | zero-ops |
| Frontend | React + Vite + TypeScript + Tailwind + Recharts (or Plotly.js for heatmaps) | responsive, standard |
| Fallback UI | Streamlit `[DECISION]` if React time-boxed out | reduces risk |
| Notebooks/Reports | Jupyter, Matplotlib/Seaborn (static figures for paper) | research outputs |
| Quality | `pytest`, `ruff`, `pre-commit`, `.env` config | |
| Packaging | `requirements.txt` pinned, optional Dockerfile (CPU) | reproducibility |

No paid APIs. All models are downloaded once from the Hugging Face Hub and cached.

---

## 3. Dataset Collection

### 3.1 Verified candidate datasets
| ID | Dataset | Source | Language(s) | Labels | Format / access | Use in project | Licence / notes |
|---|---|---|---|---|---|---|---|
| D1 | **tweet_sentiment_multilingual** (CardiffNLP) | `https://huggingface.co/datasets/cardiffnlp/tweet_sentiment_multilingual` `[VERIFIED]` | Arabic, English, French, German, **Hindi**, Italian, Portuguese, Spanish (configs: `arabic, english, french, german, hindi, italian, portuguese, spanish, all`) | sentiment (3-class; confirm label ids on card `[VERIFY]`) | HF `datasets`, parquet; train/val/test | **Primary sentiment gold + emoji-bearing tweets** for En/Hi + 6 comparison languages | licence not stated in listing; check dataset card; tweets → platform terms apply |
| D2 | **TweetEval – emoji** | `https://huggingface.co/datasets/cardiffnlp/tweet_eval` (config `emoji`) `[VERIFIED]` | English | 20 emoji classes (emoji **removed from text**; SemEval-2018 Task 2) | parquet; train/val/test | emoji-vs-context study (does text alone predict the emoji?), emoji vocabulary | HF licence shown as "unknown"; card states task licences/Twitter terms may apply |
| D3 | **TweetEval – irony** | same repo, config `irony` `[VERIFIED]` (SemEval-2018 Task 3, English tweets) | English | irony binary | parquet | auxiliary English sarcasm/irony signal and sanity set | same as D2 |
| D4 | **DravidianCodeMix** (FIRE) | GitHub `https://github.com/bharathichezhiyan/DravidianCodeMix-Dataset`; Zenodo `https://zenodo.org/record/4750858` `[VERIFIED]`; shared task: `https://dravidian-codemix.github.io/2021/index.html` | **Kannada-English** (~7,000), Tamil-English (~44,000), Malayalam-English (~20,000) code-mixed YouTube comments | sentiment (FIRE 2021: positive, negative, unknown state, mixed feelings, not-intended-language) + offensive-language labels | files in repo/Zenodo (format: check) | **Kannada** (and Tamil/Malayalam) sentiment + comments to mine for emojis | check licence on GitHub/Zenodo `[VERIFY]`; YouTube comments → privacy care |
| D5 | **IndicSentiment** (AI4Bharat) | `https://huggingface.co/datasets/ai4bharat/IndicSentiment` `[VERIFIED]` | 10+ Indic languages incl. Assamese, Bengali, Hindi (card lists "+7"; Kannada expected, confirm `[VERIFY]`) | positive/negative (card text also mentions neutral; confirm) | HF repo, per-language JSON (`data/test/*.json`) | **Sentiment-only evaluation of Indic models.** Product-review translations: **expect few/no emojis; do not use for emoji statistics** | a derivative card reports the original as CC0; confirm on the original card `[VERIFY]` |
| D6 | **GoEmotions** (Google) | `https://huggingface.co/datasets/google-research-datasets/go_emotions` `[VERIFIED]` | English (Reddit) | 27 emotions + neutral, multi-label | HF; simplified split 43,410/5,426/5,427 | optional English emotion→intent mapping aid and validation of intent taxonomy | Apache-2.0; **drop `author` column** (Reddit usernames) |
| R1 | **Emoji Sentiment Ranking** (Novak et al. 2015) | paper `https://arxiv.org/abs/1509.07761` `[VERIFIED]`; lexicon file is distributed by the authors (locate via the paper; do not hard-code a URL) | 13 European languages | per-emoji sentiment scores (751 emojis) | CSV (per authors) | baseline lexicon + emoji prior | cite paper |

### 3.2 Candidates considered and rejected
| Dataset | Reason |
|---|---|
| `dhruv0808/indic_sentiment_analyzer` (HF) `[VERIFIED to exist]` | LLM-synthetic text, CC BY-NC → not real emoji usage |
| iSarcasm (arXiv:1911.03123, 4,484 English tweets with author-labelled sarcasm) `[VERIFIED paper]` | English-only; optional only. Obtain via the authors' release (link not verified) |
| Raw Twitter/X scraping | ToS/cost risk; unnecessary |

### 3.3 Coverage gap and strategy
- **Hindi + English:** D1 gives emoji-bearing tweets with gold sentiment.
- **Kannada:** D4 (Kannada-English YouTube comments). **Emoji density in D4 is unknown: measure it in Phase 2.** If < ~2% of rows contain emojis, Kannada emoji statistics will be thin; fallback options `[DECISION]`: (a) report Kannada with explicit low-n warnings, (b) add a small self-collected set of public Kannada YouTube comments via the official YouTube Data API (free quota; `[VERIFY]` terms; store only text + video id, no usernames), (c) drop to Hindi + English + Tamil/Malayalam from D4.
- **No gold intent labels exist** → intent labels come from (i) model predictions (zero-shot, tagged `pred`), (ii) manual annotation of a sample (tagged `gold_manual`).
- **Platform confound:** D1 = Twitter, D4 = YouTube. Document it; where possible compare languages within the same platform (D1 languages against each other) and treat D4 comparisons as exploratory.

### 3.4 Unified schema (Parquet, one row per post)
| Column | Type | Notes |
|---|---|---|
| `uid` | str | `{source}_{hash}` |
| `source` | enum | `tse_multi`, `tweeteval_emoji`, `dravidian`, `indicsent`, `goemo`, `upload` |
| `lang` | str | ISO code assigned by **dataset label** (primary) |
| `lang_pred` | str | LID prediction (audit) |
| `script` | enum | `latin`, `devanagari`, `kannada`, `tamil`, `malayalam`, `mixed` |
| `text_raw` / `text_clean` | str | raw kept for audit; clean = normalised |
| `emojis` | list[str] | in order, with repeats |
| `emoji_set` | list[str] | unique |
| `n_emoji` | int | |
| `emoji_pos` | list[float] | relative positions 0–1 (start/middle/end) |
| `text_noemoji` | str | text with emojis removed (for masking ablation) |
| `sent_gold` | enum/null | **dataset annotation**, mapped to {negative, neutral, positive} |
| `sent_gold_orig` | str/null | original label before mapping |
| `sent_pred`, `sent_prob` | enum, list[float] | model output (with emoji) |
| `sent_pred_noemoji` | enum | model output on `text_noemoji` |
| `intent_pred`, `intent_conf` | enum, float | zero-shot/fine-tuned output |
| `intent_gold_manual` | enum/null | manual annotation |
| `split` | enum | `train/val/test/none` (source split preserved) |
| `label_source` | enum | `dataset_gold`, `model_pred`, `manual` (per label group) |

**Hard rule:** columns ending `_gold`/`_manual` are never overwritten by model output.

### 3.5 Label harmonisation `[ASSUMPTION]`
- D1: map to {negative, neutral, positive} per the card.
- D4: positive→positive, negative→negative, `unknown state`→neutral (or exclude; make configurable), `mixed feelings`→exclude from the 3-class evaluation (keep in descriptive stats), `not intended language`→exclude. Record `sent_gold_orig`.
- D5: map to 3-class; absent neutral simply means no neutral rows.

### 3.6 Cleaning and preprocessing pipeline
1. Load → unify schema; keep `text_raw`.
2. Unicode NFC normalisation; strip control chars; collapse whitespace.
3. Replace `@user`/URLs with placeholders `@user`, `http` (matches the XLM-T model's preprocessing).
4. **Emoji extraction:** use `emoji.emoji_list()` / grapheme regex; record order and positions; normalise skin-tone modifiers and gender variants to a base emoji in `emoji_base` (keep the original in `emojis`); keep ZWJ sequences intact (e.g., 👨‍👩‍👧). Treat variation selector U+FE0F consistently. Do not count text emoticons (`:)`) as emojis; optional separate counter.
5. Language ID: dataset label is authoritative; run LID + script heuristic for audit and for uploaded data; mark `lang_pred != lang` rows; for code-mixed rows keep the dataset label and set `script`.
6. De-duplication: exact (lowercased `text_clean`) then near-duplicate (rapidfuzz ratio ≥ 95 within language); drop retweets (`RT @`) and copy-paste spam; keep first occurrence; log counts.
7. Filters: min 2 non-emoji characters; max length 512 chars; drop emoji-only rows from text-based classification but keep them in emoji frequency stats (flag `emoji_only`).
8. Splits: preserve source splits; for uploads without splits, stratified 80/10/10 by language and label with fixed seed.
9. Emit `data/processed/*.parquet` + `data_card.json` (row counts before/after each step per language).

### 3.7 Licensing, privacy, ethics
- Re-check licence of each dataset on its page before use; cite all sources; do **not** commit raw data to a public repo; ship download scripts instead.
- Remove usernames/handles (replace with `@user`), URLs, emails, phone numbers; drop GoEmotions `author`.
- Dashboard shows aggregated stats; sample texts shown only for the local user; no re-identification attempts; do not redistribute raw social media text.
- Known limitations to report: sampling bias (platform, time, topic), annotator bias (e.g., GoEmotions annotators were English-speaking raters in India `[VERIFIED]`), noisy distant labels, code-mixing/romanisation, class imbalance.

---

## 4. System Architecture

### 4.1 Components
| Component | Responsibility |
|---|---|
| Data layer | download, schema unification, cleaning, emoji extraction, dedup, parquet store |
| NLP layer | emoji stats, sentiment, intent, context features, cross-lingual metrics |
| Evaluation layer | metrics, baselines, manual-annotation tooling, agreement, error analysis |
| Backend | FastAPI app wrapping pipelines, model registry, job queue (background tasks) |
| Frontend | React dashboard |
| Reporting | figure/table export, Markdown/CSV/JSON bundle |

### 4.2 Architecture diagram
```mermaid
flowchart LR
  subgraph DATA["Data Processing"]
    A1[Public datasets D1-D6 / upload] --> A2[Loader & schema unifier]
    A2 --> A3[Cleaner / normaliser]
    A3 --> A4[Emoji extractor]
    A3 --> A5[Language ID + script]
    A4 --> A6[Dedup & filters]
    A5 --> A6
    A6 --> A7[(Parquet store + SQLite metadata)]
  end
  subgraph NLP["NLP Models"]
    B1[Emoji frequency / co-occurrence / PMI]
    B2[Sentiment: XLM-T, with and without emoji]
    B3[Intent: zero-shot NLI / fine-tuned XLM-R]
    B4[Context features: incongruence, position, neighbours]
    B5[Cross-lingual comparison: JSD, bootstrap CI]
  end
  A7 --> B1
  A7 --> B2
  A7 --> B3
  B2 --> B4
  B3 --> B4
  B1 --> B5
  B4 --> B5
  subgraph EVAL["Evaluation"]
    C1[Gold-label metrics per language]
    C2[Baselines]
    C3[Manual annotation sample + kappa]
    C4[Error analysis]
  end
  B2 --> C1
  C2 --> C1
  B3 --> C3
  B5 --> C4
  C3 --> C4
  subgraph BE["Backend: FastAPI"]
    D1[Model registry singleton]
    D2[REST API + job runner]
    D3[Export service]
  end
  A7 --> D2
  B2 --> D1
  B3 --> D1
  C1 --> D2
  B5 --> D2
  D2 --> D3
  subgraph FE["Frontend: React"]
    E1[Dashboard pages]
    E2[Predict playground]
    E3[Export]
  end
  D2 <--> E1
  D2 <--> E2
  D3 --> E3
```

### 4.3 Data flow
1. Dataset downloaded/uploaded → unified schema → cleaned parquet.
2. Emoji stats computed (no GPU).
3. Batch sentiment (two passes: with emoji, emoji-masked) and intent inference → cached columns in parquet.
4. Aggregations per (language, emoji) → `agg_*.parquet`.
5. Cross-language metrics computed from aggregates.
6. Evaluation on gold labels; manual sample exported → annotated → imported → agreement + model-vs-human metrics.
7. API serves aggregates; frontend renders; export bundle generated.

### 4.4 Run modes
- **Offline pipeline** (`python -m emolingua.pipeline run --config configs/default.yaml`): produces all artefacts.
- **Online API:** serves precomputed aggregates plus live `/predict`.

---

## 5. NLP and Machine Learning Methodology

### 5.1 Label spaces (kept separate)
| Axis | Labels | Meaning |
|---|---|---|
| **Sentiment** | `negative`, `neutral`, `positive` (+ `mixed` only where source provides it) | polarity of the post's expressed attitude |
| **Communicative intent** | `affection`, `agreement`, `gratitude`, `praise`, `humor`, `sarcasm`, `frustration`, `request_question`, `greeting`, `other` `[DECISION: finalise taxonomy in Phase 2 after reading 100 samples]` | what the writer is doing with the message |

Examples of why they differ: 🙏 in a thank-you vs. a plea (both can be positive/neutral in sentiment but differ in intent); 🙄 with a positive sentence → sentiment may be negative or positive, intent `sarcasm`. Sarcasm and frustration are intents, **not** sentiment classes.

Annotator rule: intent is annotated for the whole post, with the emoji's contribution noted in a separate optional field `emoji_role` ∈ {reinforces, softens, contradicts, standalone}.

### 5.2 Emoji frequency and co-occurrence
- Per language: emoji counts, document frequency, % posts with ≥1 emoji, top-K emojis, emoji-per-post distribution, position (start/middle/end).
- Co-occurrence: emoji–emoji PMI/NPMI (min count 5), emoji–word PMI on `text_noemoji` tokens (top associated words per emoji per language; whitespace tokeniser for Latin, `indic-nlp`/simple regex for Indic; `[DECISION]` stop-word handling).
- Use `emoji_base` for aggregation; offer toggle in UI for raw variants.
- Minimum support: report an (emoji, language) cell only if n ≥ 30 `[ASSUMPTION]`; otherwise mark "insufficient data".

### 5.3 Sentiment classification
| Step | Detail |
|---|---|
| Primary model | `cardiffnlp/twitter-xlm-roberta-base-sentiment` (zero-shot w.r.t. this project; fine-tuning not required) |
| Inference | max_length 128, batch size 32 (GPU) / 8–16 (CPU), `torch.inference_mode`, softmax probabilities saved |
| Two passes | (a) `text_clean` with emojis, (b) `text_noemoji` |
| Derived features | `emoji_sentiment_shift = P(pos|with) − P(pos|without)`; `delta_neg` similarly |
| Optional fine-tune | fine-tune `xlm-roberta-base` or the XLM-T checkpoint on D1 train (+D4 Kannada train mapped) with HF Trainer, fp16 if GPU, else LoRA/`peft` or fewer epochs; early stopping on val macro-F1 |
| Fallbacks | (1) `twitter-xlm-roberta-base-sentiment-multilingual` checkpoint; (2) TF-IDF+LR; (3) Emoji Sentiment Ranking rule for emoji-only text |
| Kannada caveat | the primary model's fine-tuning languages exclude Kannada; evaluate on D4 before trusting it. Roman-script Kannada is a known risk → report separately by `script` |

### 5.4 Communicative-intent classification
Three tiers; report all tiers separately, never merged.
| Tier | Method | Needs training data | Output tag |
|---|---|---|---|
| T0 | Baseline: emoji-prior rule (most frequent intent per emoji from the manual set) | manual set | `pred_t0` |
| T1 | **Zero-shot NLI** over the intent taxonomy with a multilingual NLI model; hypothesis template in English ("The writer is expressing {label}."); input = `text_clean` + English emoji names appended via `emoji.demojize` (ablation: with/without names) | none | `pred_t1` |
| T2 | **Fine-tuned XLM-R** (classification head) on manually annotated data using stratified k-fold CV; LoRA if memory limited | manual set (≥ ~150/class ideal; if fewer, merge rare classes `[DECISION]`) | `pred_t2` |
- Confidence thresholding: if max prob < τ (tuned on validation annotations, default 0.5), output `uncertain`.
- Multi-label is not required; use single primary intent; keep top-2 for analysis.
- Hypothesis wording is language-neutral (English) while premise is multilingual; test a translated-hypothesis variant for Hindi only if time permits.

### 5.5 Context-aware emoji interpretation
Interpretation is a function of (emoji, language, text context), implemented as per-record features and per-cell aggregates:
- `congruence` ∈ {congruent, incongruent, emoji_only, text_neutral}: compare `sent_pred_noemoji` with the emoji's prior polarity from Emoji Sentiment Ranking (R1) **and** with the emoji's language-specific empirical polarity (from D1 gold, train split only).
- Context neighbourhood: the 3 tokens before/after each emoji (for the word-association view).
- Sentiment-shift (5.3) and intent distribution conditioned on `lang` and on `congruence`.
- Per-record output shows: text, emojis, sentiment (with/without), intent, congruence, confidence.

### 5.6 Handling sarcasm, ambiguity, context-dependence
- Sarcasm is a **candidate flag**, not a claim: `sarcasm_candidate = (congruence==incongruent) OR intent_pred==sarcasm`. English-only auxiliary signal: classifier fine-tuned/evaluated on TweetEval irony (D3); not applied to Hindi/Kannada as if validated.
- Ambiguous emojis (😂, 🙏, 😅, 🙃, 😭, 🔥) are listed in an "ambiguity set" and reported with entropy of their intent distribution (higher entropy = more ambiguous).
- Low-confidence and annotator-disagreement rows are surfaced in error analysis, not hidden.
- The report must state: cross-lingual differences observed are differences in model-predicted and sample-annotated usage in these datasets; they are not established cultural meanings. Claims require manual validation (Section 7.4) and sufficient n per cell.

### 5.7 Cross-lingual comparison
- For emoji e and languages (l1, l2): compare sentiment distributions and intent distributions with **Jensen–Shannon divergence**, plus per-class proportion differences with bootstrap 95% CI (1,000 resamples) or two-proportion z-test with multiple-comparison correction (Benjamini–Hochberg) `[DECISION]`.
- Emoji rank correlation (Spearman) of frequency rankings between languages.
- Heatmap: emojis × languages for P(positive), P(sarcasm_candidate), etc.
- Control for platform/source: also run comparisons within D1 only.
- Prefer gold sentiment (D1/D4) for sentiment comparisons; predicted values labelled as such.

### 5.8 Model efficiency
- Load each model once at API startup (lifespan) or lazily on first use; keep in a registry dict.
- Device auto-select: CUDA if available else CPU; `torch.set_num_threads(os.cpu_count())`.
- CPU speedups: dynamic int8 quantisation `torch.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)` (verify accuracy drop on val before enabling); sort by length and batch; optional ONNX export `[optional]`.
- Cache predictions in parquet keyed by `uid` + model name + revision; never re-run completed records.

---

## 6. Implementation Modules

| # | Module (`src/emolingua/...`) | Purpose | Input | Processing | Output | Depends on | Requirements |
|---|---|---|---|---|---|---|---|
| M1 | `data/manager.py` | download/register datasets | config list, uploads | HF `datasets.load_dataset`, GitHub/Zenodo file download scripts, schema mapping per source | `data/raw/*`, unified parquet, `data_card.json` | `datasets`, `requests` | idempotent; per-source adapter class; checksum log; no raw data committed |
| M2 | `data/preprocess.py` | clean + emoji extraction + LID + dedup | unified parquet | steps in §3.6 | `data/processed/records.parquet` | M1, `emoji`, `fasttext`/`lingua`, `rapidfuzz` | deterministic; step-wise counts logged; unit-tested emoji edge cases |
| M3 | `analysis/emoji_stats.py` | frequency, co-occurrence, positions | processed records | counts, NPMI, emoji–word PMI | `agg_emoji_freq.parquet`, `agg_cooc.parquet`, `agg_emoji_words.parquet` | M2 | min-support filter; `emoji_base` toggle |
| M4 | `models/sentiment.py` | sentiment inference/fine-tune | records | two-pass inference; optional Trainer fine-tune; baselines | prediction columns, `models/sentiment_*/` | `transformers`, `torch`, `sklearn` | batch + CPU fallback; resumable; config-driven model name |
| M5 | `models/intent.py` | intent inference/fine-tune | records, taxonomy yaml | T0/T1/T2 per §5.4; threshold | `intent_pred_*`, probabilities | `transformers`, M7 outputs for T0/T2 | taxonomy in `configs/intent_taxonomy.yaml`; tier tag stored |
| M6 | `analysis/crosslingual.py` | comparison metrics | aggregates + predictions | JSD, CI, Spearman, congruence tables | `agg_compare.parquet` | M3–M5 | seeds fixed; min-n guard |
| M7 | `evaluation/annotation.py` | manual sample + import + agreement | records, preds | stratified sampling (§7.4); export CSV (+ optional Label Studio config); import; kappa/alpha | `annotation_sample.csv`, `annotations_merged.parquet`, `agreement.json` | M2, M4, M5 | blind to model predictions in annotator sheet; unique `uid`; guideline file |
| M8 | `evaluation/metrics.py` | metrics + error analysis | gold + pred | accuracy, P/R/F1 per class, macro F1, confusion matrix, per-language, bootstrap CI, baseline table | `metrics.json`, confusion PNGs, `errors.csv` | M4, M5, M7 | never mix gold with preds; report n per cell |
| M9 | `viz/plots.py` | static figures | aggregates | bar, heatmap, confusion, distribution (Matplotlib/Seaborn) | `reports/figures/*.png` | M3–M8 | colour-blind-safe palette; emoji font fallback (Noto Color Emoji) |
| M10 | `reporting/builder.py` | export bundle | all artefacts | Markdown + CSV + JSON bundle, run manifest | `reports/run_<id>/` | M3–M9 | includes config, versions, seeds |
| M11 | `api/` | REST API | HTTP | §9 | JSON | M1–M10 | validation, errors, model registry |
| M12 | `frontend/` | dashboard | API | §8 | UI | M11 | responsive, accessible |

---

## 7. Evaluation Methodology

### 7.1 Splits
- Use source-provided train/val/test for D1/D2/D3/D6; D4 per its shared-task split if included in repo, else stratified 80/10/10 `[VERIFY]`.
- Zero-shot models: evaluate on test only. Fine-tuned models: train on train, tune on val, report on test **once**.
- Intent: no gold from datasets → k-fold CV (k=5) on the manual set for T2; T1 evaluated on the whole manual set; set aside a held-out 20% manual test not used for τ or hyperparameters.
- Fixed seeds; log in `run_manifest.json`.

### 7.2 Metrics
Accuracy, per-class precision/recall/F1, **macro-F1 (primary)**, weighted-F1, confusion matrix (row-normalised and counts), per language and overall; bootstrap 95% CI on macro-F1; class distribution shown next to each table.

### 7.3 Baseline vs proposed (sentiment)
| System | Description |
|---|---|
| B0 | Majority class |
| B1 | TF-IDF (char 2–5 n-grams) + LogisticRegression, trained per language on train |
| B2 | Emoji Sentiment Ranking rule (emoji-only prior; text ignored) |
| P1 | XLM-T sentiment zero-shot |
| P2 | XLM-T/XLM-R fine-tuned on train (optional) |
| P3 | P1/P2 on emoji-masked text (ablation → quantifies emoji contribution) |
Report all on identical test sets. For intent: B0 majority, T0 emoji-prior, T1, T2.

### 7.4 Manual annotation
- **Sampling:** per language, stratify by (top-20 emojis by frequency) × (predicted sentiment) with proportional + a minimum floor per cell; plus an oversample of `congruence==incongruent` and `sarcasm_candidate` rows (flagged) `[DECISION]`. Target size: ~200 per language for En/Hi/Kn (≈600 total) `[ASSUMPTION: adjust to annotator capacity]`.
- **Annotators:** ≥2 native/fluent speakers per language where possible; 20–30% of items double-annotated; others single. If only one annotator exists, state the limitation and do not claim agreement.
- **Sheet columns:** `uid, lang, text, intent, sentiment, emoji_role, confidence(1-3), notes` — model predictions hidden.
- **Guidelines file** `docs/annotation_guidelines.md`: label definitions with 2 examples each, decision rules (annotate the writer's intent in context; if text-only is ambiguous, use the emoji; if both ambiguous → `other`), handling of emoji-only posts, code-mixing, quotes of others, offensive content (annotators may skip).
- **Agreement:** Cohen's κ (2 annotators), Fleiss' κ or Krippendorff's α (≥3); report per language and per label axis; adjudicate disagreements to produce final gold (document the process).
- **Pilot:** 30 items annotated by all annotators → refine guidelines before full run.

### 7.5 Per-language and error analysis
- Table: metrics per language and per script.
- Error buckets: sarcasm/irony, emoji-only, code-mixed Roman script, negation, mixed sentiment, short text, multiple emojis with conflicting polarity, domain slang.
- Sample 20 errors per bucket per language into `errors.csv` with a free-text diagnosis column.
- Model-vs-human: confusion matrix of T1/T2 against `intent_gold_manual`.

### 7.6 Limitations to report
Small manual set, annotator subjectivity, label-mapping assumptions (D4), platform/time confounds, English-centric NLI hypotheses, un-validated model transfer to Kannada.

---

## 8. Frontend and Dashboard

Stack: React + Vite + TS + Tailwind, Recharts/Plotly, TanStack Query, React Router. Mobile-first, dark/light mode, emoji rendered via system/Noto Color Emoji font.

| Page | Contents |
|---|---|
| Overview | project summary, dataset/run status, key counts, disclaimer on model-vs-gold labels |
| Datasets | list of datasets with source/licence/row counts; upload (CSV/JSON: `text` required, `language`, `label` optional); "run pipeline" button + job progress |
| Language Analysis | language selector; top emojis bar chart; emoji-per-post histogram; position chart |
| Emoji Explorer | pick an emoji → frequency by language, sentiment distribution (gold vs predicted tabs), intent distribution, top associated words, example sentences (local only) |
| Sentiment | distribution by language, with/without emoji comparison, sentiment-shift plot |
| Intent | distribution by language/emoji; tier selector (T0/T1/T2); `uncertain` rate |
| Context Comparison | same emoji, different contexts: congruent vs incongruent, side-by-side |
| Cross-Language | emoji × language heatmap, JSD ranking table, min-n warnings, CI error bars |
| Predict | textarea (+ optional language) → table of emojis, sentiment (with/without), intent top-3 with confidence, congruence, caveat text; batch upload |
| Evaluation | metrics tables, confusion matrices, baseline comparison, agreement scores, error browser |
| Export | CSV/JSON/PNG/Markdown bundle download |

UI rules: every chart labels its **label source** (`dataset gold` / `model prediction` / `manual`); empty/insufficient-data states; loading skeletons; no raw text shown by default for uploaded datasets without a toggle.

---

## 9. Backend and API Design

**Framework:** FastAPI (Uvicorn), Pydantic v2 schemas, SQLAlchemy+SQLite, `BackgroundTasks` for jobs (no Celery `[DECISION]`), CORS configured for the frontend origin.

### 9.1 Endpoints (`/api/v1`)
| Method | Path | Purpose | Request | Response (200) |
|---|---|---|---|---|
| GET | `/health` | liveness + model status | – | `{status, models:{sentiment:bool,intent:bool}, device}` |
| GET | `/datasets` | list datasets | – | `[{id,name,source,languages,n_rows,licence,processed:bool}]` |
| POST | `/datasets/upload` | upload CSV/JSON | multipart `file`, form `name`, `default_language?` | `{dataset_id, n_rows, warnings:[]}` |
| POST | `/datasets/{id}/process` | start preprocessing/analysis job | `{steps:[...], models:{sentiment,intent}}` | `202 {job_id}` |
| GET | `/jobs/{job_id}` | job status | – | `{status, progress, message, error?}` |
| GET | `/datasets/{id}/emoji-stats` | frequency stats | query `lang?, top_k=20, min_count=5, base=true` | `{lang, items:[{emoji,count,doc_freq,pct}]}` |
| GET | `/datasets/{id}/cooccurrence` | emoji/word PMI | `lang, emoji?, kind=emoji|word, top_k` | `{items:[{a,b,count,npmi}]}` |
| GET | `/datasets/{id}/distribution` | sentiment/intent distributions | `axis=sentiment|intent, lang?, emoji?, source=gold|pred|manual, tier?` | `{n, labels:{...}, insufficient:bool}` |
| GET | `/datasets/{id}/compare` | cross-language | `emoji, langs=hi,en,kn, axis` | `{emoji, per_lang:[...], jsd:[{l1,l2,value,ci}]}` |
| GET | `/datasets/{id}/context` | congruence analysis | `emoji, lang` | `{congruent:{...}, incongruent:{...}, examples?}` |
| POST | `/predict` | single text | `{text, language?}` | see §9.2 |
| POST | `/predict/batch` | up to 256 texts | `{items:[{id?,text,language?}]}` | `{results:[...]}` |
| GET | `/evaluation/{run_id}` | metrics | – | `{per_language:{...}, baselines:{...}, agreement:{...}}` |
| GET | `/annotation/sample/{dataset_id}` | download annotator sheet | `lang, n` | CSV |
| POST | `/annotation/import` | upload annotated CSV | multipart | `{n_imported, kappa?}` |
| GET | `/export/{run_id}` | bundle | `format=zip|csv|json|md` | file stream |

### 9.2 `/predict` structure
Request: `{"text": "string 1-1000 chars", "language": "en|hi|kn|auto"}`
Response:
```json
{
  "language": {"value": "hi", "source": "user|detected", "script": "devanagari"},
  "emojis": ["<emoji>"],
  "sentiment": {"with_emoji": {"label": "<label>", "probs": {"negative": 0.0, "neutral": 0.0, "positive": 0.0}},
                "without_emoji": {"label": "<label>", "probs": {"negative": 0.0, "neutral": 0.0, "positive": 0.0}},
                "emoji_shift": 0.0},
  "intent": {"tier": "T1", "top": [{"label": "<label>", "score": 0.0}], "uncertain": false},
  "congruence": "congruent|incongruent|emoji_only|text_neutral",
  "label_source": "model_prediction",
  "notes": ["Predictions are model estimates, not validated cultural meaning."]
}
```
(Numbers above are format placeholders, not results.)

### 9.3 Validation and errors
- Pydantic validation: text 1–1000 chars, batch ≤ 256, upload ≤ 50 MB, allowed extensions `.csv,.json,.jsonl`, required column `text`, UTF-8 only.
- Error envelope: `{"error": {"code": "VALIDATION_ERROR|NOT_FOUND|MODEL_UNAVAILABLE|INSUFFICIENT_DATA|JOB_FAILED", "message": "...", "details": {}}}` with HTTP 400/404/409/422/503.
- Strip/escape control chars; never execute uploaded content; sanitise filenames; rate-limit predict (simple in-memory limiter).

### 9.4 Model loading and efficiency
Lifespan loads the sentiment model; the intent model loads lazily (large). Singleton `ModelRegistry`, thread lock around first load, `run_in_threadpool` for inference, request-level micro-batching optional. Config: `MODEL_SENTIMENT`, `MODEL_INTENT`, `DEVICE=auto|cpu|cuda`, `QUANTIZE=true|false`, `BATCH_SIZE`, `MAX_LENGTH`, `HF_HOME` cache dir.

---

## 10. Project Folder Structure
```
emolingua/
├── README.md
├── pyproject.toml / requirements.txt     # pinned versions
├── .env.example
├── Makefile                              # setup, data, process, eval, api, test
├── configs/
│   ├── default.yaml                      # datasets, models, thresholds, seeds
│   ├── datasets.yaml                     # source adapters, licences, label maps
│   └── intent_taxonomy.yaml
├── data/                                 # git-ignored
│   ├── raw/  interim/  processed/  annotations/
├── docs/
│   ├── annotation_guidelines.md
│   ├── data_sources.md                   # links, licences, access dates
│   └── methodology.md
├── scripts/
│   ├── download_data.py
│   ├── run_pipeline.py
│   └── make_annotation_sheet.py
├── src/emolingua/
│   ├── config.py  logging.py
│   ├── data/        manager.py  adapters/{tse_multi,tweeteval,dravidian,indicsent,goemo}.py  preprocess.py  emoji_utils.py  lid.py
│   ├── analysis/    emoji_stats.py  crosslingual.py  context.py
│   ├── models/      registry.py  sentiment.py  intent.py  baselines.py  finetune.py
│   ├── evaluation/  metrics.py  annotation.py  agreement.py  errors.py
│   ├── viz/         plots.py
│   ├── reporting/   builder.py
│   └── api/         main.py  deps.py  schemas.py  routers/{datasets,analysis,predict,evaluation,export,annotation}.py  jobs.py
├── frontend/
│   ├── package.json  vite.config.ts
│   └── src/ pages/ components/ api/ hooks/ types/
├── notebooks/        01_eda.ipynb  02_sentiment_eval.ipynb  03_intent_eval.ipynb  04_crosslingual.ipynb
├── reports/          run_<id>/  figures/
├── tests/            unit/ integration/ fixtures/
└── docker/           Dockerfile.cpu  docker-compose.yml
```

---

## 11. Implementation Roadmap

| Phase | Tasks | Deliverable | Done when |
|---|---|---|---|
| 1. Environment | repo, venv, pinned deps, config system, CPU/GPU check, pre-commit | runnable skeleton, `make test` passes | models download & a dummy inference runs on CPU |
| 2. Dataset acquisition | adapters for D1, D4 (+D2, D3, D5, D6), licence log, `data_sources.md`; **measure emoji density per language**; finalise Kannada fallback | raw + unified parquet, `data_card.json` | row counts and emoji rates per language printed |
| 3. Preprocessing | M2 incl. emoji edge cases, LID, dedup, splits | `records.parquet` | unit tests on emoji extraction and dedup pass |
| 4. NLP implementation | M3 stats; M4 sentiment (two-pass, baselines); M5 intent T0/T1; M6 comparison | prediction columns + aggregates | pipeline runs end-to-end on a 1k-row sample then full data |
| 5. Model evaluation | M8 metrics on gold; annotation sheet (M7), pilot → full annotation; agreement; T2 fine-tune (optional); error analysis | `metrics.json`, `agreement.json`, `errors.csv` | tables/figures reproducible from one command |
| 6. Backend | M11 endpoints, job runner, registry, validation | OpenAPI docs, API tests | all endpoints respond on sample run |
| 7. Frontend | pages in §8, charts, predict playground, export | working UI | all pages render against real aggregates |
| 8. Integration & testing | e2e run, CPU-only run, load test on `/predict/batch`, accessibility check | CI green, test report | clean-clone setup works from README |
| 9. Final documentation | methodology, reproducibility, limitations, paper/report draft, demo walkthrough | `docs/`, `reports/`, README | a reviewer can reproduce all tables |

Suggested effort `[ASSUMPTION]`: ~12–14 weeks part-time; manual annotation is the schedule risk → start guideline pilot in Phase 4.

---

## 12. Testing and Expected Results

### 12.1 Tests
| Level | Examples |
|---|---|
| Unit | emoji extractor: ZWJ family, skin tones, flags, keycaps, VS16, repeated emojis, emoji-only text, text emoticons excluded; normaliser; dedup; label mapping per source; JSD/NPMI on toy distributions; metric functions vs sklearn on toy data |
| Model smoke | model loads on CPU; returns 3 probabilities summing to ~1; batch result equals single-item result within tolerance |
| Data integrity | no gold column modified after prediction step; `uid` unique; split leakage check (no duplicate text across train/test) |
| API | schema validation (empty text, 1,001 chars, bad file type, batch 257), error envelope, job lifecycle, `/predict` determinism |
| Integration | tiny fixture dataset (≈50 rows, 3 languages) runs the full pipeline → API → export |
| Frontend | component tests + one Playwright e2e `[optional]` |
| Reproducibility | same seed → identical aggregates (hash compare) |

### 12.2 Expected outputs (formats only; no values claimed)
- `agg_emoji_freq.parquet`: `lang, emoji, count, doc_freq, pct_posts`.
- `metrics.json`: `{"sentiment": {"<lang>": {"n":int,"accuracy":float,"macro_f1":float,"per_class":{...},"ci95":[float,float]}}, "baselines": {...}, "intent": {...}}`.
- `agreement.json`: `{"<lang>": {"axis":"intent","n_double":int,"cohen_kappa":float}}`.
- Figures: top-emoji bars per language; emoji × language heatmap; sentiment (with vs without emoji) grouped bars; intent stacked bars per emoji; confusion matrices; JSD ranking bars with CI; sentiment-shift violin/box plot.

### 12.3 Verification checklist
1. Pipeline on fixture data completes and produces all artefacts.
2. Row counts after each preprocessing step are monotonic and logged.
3. Spot-check 50 random emoji extractions per language by eye.
4. Gold vs predicted columns are distinct everywhere (DB, parquet, API, UI labels).
5. Reproduce the metrics table twice from a clean clone.
6. Model on a trivial sentence set behaves sanely (clearly positive/negative sentences) — sanity only, not a performance claim.
7. CPU-only run completes (slower) with `DEVICE=cpu`.
8. UI states "insufficient data" for cells below min-n.

---

## 13. Research Documentation

### 13.1 How to document the methodology
Follow dataset-card and model-card style: for each dataset (source, access date, licence, filters, counts), for each model (HF id, revision hash, preprocessing, inference parameters), plus the annotation protocol, taxonomy rationale, label-mapping decisions, and every `[DECISION]/[ASSUMPTION]` resolved with the final choice.

### 13.2 Reproducibility requirements
- Pinned `requirements.txt` + Python version; seeds for numpy/torch/sampling; `run_manifest.json` (config, git commit, package versions, model revisions, dataset hashes, hardware).
- Deterministic splits and sampling; cached predictions keyed by model revision.
- One-command regeneration of every table/figure (`make reproduce`).
- Data not redistributed: scripts + checksums only.

### 13.3 Potential research contributions (conditional on results)
1. Per-emoji, per-language sentiment/intent profiles for English, Hindi and Kannada(-English code-mixed) under a shared taxonomy.
2. Quantification of emoji contribution to sentiment via the masking ablation.
3. A small, documented, manually annotated emoji-intent sample with agreement statistics (shareable if source licences allow).
4. Evidence on whether off-the-shelf multilingual sentiment models transfer to Kannada code-mixed text with emojis.
5. A reusable open-source pipeline and dashboard.
Frame contributions as exploratory; avoid claims of general cultural findings.

### 13.4 Limitations and future work
- Limitations: see §1.4, §3.7, §7.6.
- Future: larger multi-annotator intent corpus; more Indian languages and scripts (Roman-script handling, transliteration normalisation); time-aware analysis; emoji-sequence semantics; platform-controlled sampling; comparison with larger open LLMs as annotators (validated against humans); user-study of dashboard.

---

## Appendix A. Open decisions (defaults)
| # | Decision | Default |
|---|---|---|
| 1 | Final intent taxonomy | list in §5.1, revisit after reading 100 samples |
| 2 | D4 `unknown state`/`mixed` handling | neutral / exclude |
| 3 | Kannada emoji sparsity fallback | report with warnings; consider YouTube Data API collection |
| 4 | Intent NLI model | mDeBERTa multilingual NLI (CPU-friendlier) before XLM-R large |
| 5 | Min support per (emoji, language) | n ≥ 30 |
| 6 | Multiple-testing correction | Benjamini–Hochberg |
| 7 | Frontend | React; Streamlit only if time runs short |
| 8 | Manual set size | ~200/language |

## Appendix B. Source list (verified during preparation)
- tweet_sentiment_multilingual — https://huggingface.co/datasets/cardiffnlp/tweet_sentiment_multilingual
- TweetEval — https://huggingface.co/datasets/cardiffnlp/tweet_eval ; paper https://arxiv.org/abs/2010.12421
- SemEval-2018 Task 2 (Multilingual Emoji Prediction) — https://aclanthology.org/S18-1003/
- SemEval-2018 Task 3 (Irony Detection) — https://aclanthology.org/S18-1005/
- DravidianCodeMix — https://github.com/bharathichezhiyan/DravidianCodeMix-Dataset ; https://zenodo.org/record/4750858 ; paper https://arxiv.org/abs/2106.09460 ; FIRE 2021 findings https://arxiv.org/abs/2111.09811
- IndicSentiment — https://huggingface.co/datasets/ai4bharat/IndicSentiment
- GoEmotions — https://huggingface.co/datasets/google-research-datasets/go_emotions ; paper https://arxiv.org/abs/2005.00547
- Emoji Sentiment Ranking — https://arxiv.org/abs/1509.07761
- iSarcasm — https://arxiv.org/abs/1911.03123
- XLM-T sentiment model — https://huggingface.co/cardiffnlp/twitter-xlm-roberta-base-sentiment ; multilingual-tuned variant https://huggingface.co/cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual ; paper https://arxiv.org/abs/2104.12250
