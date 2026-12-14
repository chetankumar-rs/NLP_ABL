# Dataset sources and local handling

EmoLingua downloads sources on request and does not commit raw posts. Review each
source card and its current licence/terms before academic or public redistribution.
Dataset terms and access can change; this project makes no claim that raw social
media text may be redistributed.

| Source | Dataset identifier | Purpose | Local download |
|---|---|---|---|
| CardiffNLP multilingual tweet sentiment | `cardiffnlp/tweet_sentiment_multilingual` | Primary sentiment gold data for English, Hindi, and comparison languages | `data/raw/datasets/tweet_sentiment_multilingual/` |
| TweetEval emoji | `cardiffnlp/tweet_eval`, config `emoji` | English emoji classification task; label is not sentiment | `data/raw/datasets/tweet_eval_emoji/` |
| TweetEval irony | `cardiffnlp/tweet_eval`, config `irony` | English auxiliary irony data; label is not sentiment | `data/raw/datasets/tweet_eval_irony/` |
| GoEmotions | `google-research-datasets/go_emotions`, config `simplified` | Optional English emotion data; author identifiers are dropped | `data/raw/datasets/go_emotions/` |
| DravidianCodeMix | FIRE 2021 / DravidianCodeMix release | Kannada-English code-mixed sentiment; check the release licence and file layout before import | Manually place permitted files under `data/raw/dravidian/` |
| IndicSentiment | `ai4bharat/IndicSentiment` | Optional Indic sentiment evaluation; product reviews are not used as emoji-frequency evidence | Download and review the current card before use |

Use `python scripts/download_datasets.py --dataset all` to fetch the supported
Hugging Face sources. `--dataset tweet_sentiment_multilingual --languages
english hindi` fetches just the core configs. Source label values and split names
are preserved in the saved Parquet files; the download manifest records local
file row counts. Hugging Face caching lives under `data/raw/hf_cache/`.

The report does not establish a verifiable stable direct download URL or exact
file layout for DravidianCodeMix, so no guessed downloader is used. Import only
files whose licence and provenance have been checked, using CSV/JSON upload or
the pipeline's tabular input. Kannada conclusions remain exploratory unless an
appropriate licensed dataset is available.
