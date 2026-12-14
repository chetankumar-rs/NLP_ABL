from __future__ import annotations

import os
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
API_BASE = os.getenv("API_BASE_URL", "http://127.0.0.1:8000/api/v1").rstrip("/")
PAGES = [
    "Overview",
    "Dataset Management",
    "Emoji Frequency",
    "Sentiment Analysis",
    "Intent Classification",
    "Cross-Lingual Comparison",
    "Contextual Emoji Analysis",
    "Model Evaluation",
    "Text Prediction",
    "Export Results",
]

st.set_page_config(page_title="EmoLingua", page_icon="🌐", layout="wide")


def api(method: str, path: str, **kwargs):
    try:
        response = requests.request(method, f"{API_BASE}{path}", timeout=kwargs.pop("timeout", 30), **kwargs)
    except requests.RequestException as exc:
        st.error(f"Cannot reach the API at {API_BASE}. Start the backend and retry. Details: {exc}")
        return None
    if not response.ok:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        st.error(f"API returned {response.status_code}: {detail}")
        return None
    return response


def dataset_choices():
    response = api("GET", "/datasets")
    if response is None:
        return []
    return response.json()


def selected_dataset(datasets):
    if not datasets:
        st.info("Upload or download a dataset to begin analysis.")
        return None
    labels = {
        f"{item['name']} · {item['id']} ({item['n_rows']:,} rows)": item["id"]
        for item in datasets
    }
    preferred = st.session_state.get("dataset_id")
    default_index = next(
        (index for index, value in enumerate(labels.values()) if value == preferred), 0
    )
    choice = st.selectbox("Dataset", list(labels), index=default_index)
    dataset_id = labels[choice]
    st.session_state["dataset_id"] = dataset_id
    state = next(item for item in datasets if item["id"] == dataset_id)
    if not state["processed"]:
        st.warning("Preprocess this dataset from Dataset Management before exploring analysis.")
        return None
    return dataset_id


def page_overview():
    st.title("EmoLingua")
    st.subheader("Cross-lingual emoji sentiment and intent analysis")
    st.write(
        "Explore observed emoji usage, compare sentiment with and without emoji, "
        "and inspect multilingual intent-model estimates."
    )
    health = api("GET", "/health")
    if health is not None:
        details = health.json()
        columns = st.columns(3)
        columns[0].metric("API", details["status"])
        columns[1].metric("Inference device", details["device"])
        columns[2].metric("Loaded models", sum(details["models"].values()))
        st.caption(
            "Model status indicates models already loaded in memory; models load on first inference."
        )
    items = dataset_choices()
    processed = [item for item in items if item["processed"]]
    a, b = st.columns(2)
    a.metric("Registered datasets", len(items))
    b.metric("Processed datasets", len(processed))
    st.info(
        "Gold labels come only from source annotations; model estimates are labelled separately. "
        "Observed dataset differences are not validated cultural meanings."
    )
    if items:
        st.dataframe(pd.DataFrame(items), use_container_width=True, hide_index=True)


def page_datasets():
    st.title("Dataset Management")
    st.write("Upload UTF-8 CSV/JSON/JSONL with a `text` column. Max file size: 50 MB.")
    with st.form("upload_dataset"):
        uploaded = st.file_uploader("Dataset file", type=["csv", "json", "jsonl"])
        name = st.text_input("Dataset name")
        language = st.text_input("Default ISO language (optional)", placeholder="en")
        upload_clicked = st.form_submit_button("Upload dataset")
    if upload_clicked:
        if not uploaded or not name.strip():
            st.warning("Choose a file and enter a dataset name.")
        else:
            response = api(
                "POST",
                "/datasets/upload",
                files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)},
                data={"name": name, "default_language": language},
                timeout=60,
            )
            if response is not None:
                details = response.json()
                st.success(f"Uploaded {details['n_rows']:,} records. Dataset ID: {details['dataset_id']}")
                st.session_state["dataset_id"] = details["dataset_id"]

    items = dataset_choices()
    if items:
        st.subheader("Registered datasets")
        st.dataframe(pd.DataFrame(items), use_container_width=True, hide_index=True)
        selected = st.selectbox(
            "Dataset to process",
            items,
            format_func=lambda item: f"{item['name']} ({item['id']})",
        )
        with st.form("process_dataset"):
            run_sentiment = st.checkbox("Run sentiment model (downloads/loads weights if needed)")
            run_intent = st.checkbox("Run zero-shot intent model", disabled=not run_sentiment)
            process_clicked = st.form_submit_button("Preprocess and analyse")
        if process_clicked:
            response = api(
                "POST",
                f"/datasets/{selected['id']}/process",
                json={"models": run_sentiment, "intent": run_intent},
            )
            if response is not None:
                st.session_state["job_id"] = response.json()["job_id"]
                st.info(f"Job queued: {st.session_state['job_id']}")
        job_id = st.session_state.get("job_id")
        if job_id:
            if st.button("Refresh processing status"):
                response = api("GET", f"/jobs/{job_id}")
                if response is not None:
                    job = response.json()
                    st.write(f"{job['status']} — {job['progress']}% — {job['message']}")
                    if job.get("error"):
                        st.error(job["error"])
                    if job["status"] == "completed":
                        st.success("Processing completed. Reload the page to see updated dataset status.")


def page_emoji_frequency(dataset_id: str):
    st.title("Emoji Frequency Analysis")
    datasets = dataset_choices()
    item = next((value for value in datasets if value["id"] == dataset_id), {})
    languages = ["All"] + item.get("languages", [])
    lang = st.selectbox("Language", languages)
    top_k = st.slider("Top emojis", min_value=5, max_value=100, value=20)
    response = api(
        "GET",
        f"/datasets/{dataset_id}/emoji-stats",
        params={"lang": None if lang == "All" else lang, "top_k": top_k},
    )
    if response is None:
        return
    items = response.json()["items"]
    if not items:
        st.info("No emoji observations are available for this selection.")
        return
    frame = pd.DataFrame(items)
    st.caption("Label source: observed emoji counts in the uploaded dataset.")
    st.plotly_chart(
        px.bar(frame, x="emoji", y="count", color="lang", hover_data=["doc_freq", "pct_posts"]),
        use_container_width=True,
    )
    st.dataframe(frame, use_container_width=True, hide_index=True)
    selected_emoji = st.selectbox("Co-occurrence for emoji", frame["emoji"].unique())
    kind = st.radio("Associated items", ["emoji", "word"], horizontal=True)
    min_count = st.slider("Minimum co-occurrence count", min_value=1, max_value=30, value=5)
    cooccurrence = api(
        "GET",
        f"/datasets/{dataset_id}/cooccurrence",
        params={
            "lang": None if lang == "All" else lang,
            "emoji": selected_emoji,
            "kind": kind,
            "min_count": min_count,
        },
    )
    if cooccurrence is not None:
        st.dataframe(pd.DataFrame(cooccurrence.json()["items"]), use_container_width=True)


def page_distribution(dataset_id: str, axis: str):
    title = "Sentiment Analysis" if axis == "sentiment" else "Intent Classification"
    st.title(title)
    items = dataset_choices()
    item = next((value for value in items if value["id"] == dataset_id), {})
    langs = ["All"] + item.get("languages", [])
    lang = st.selectbox("Language", langs)
    source_options = ["gold", "pred", "manual"]
    source = st.selectbox("Label source", source_options, index=0)
    response = api(
        "GET",
        f"/datasets/{dataset_id}/distribution",
        params={"axis": axis, "source": source, "lang": None if lang == "All" else lang},
    )
    if response is None:
        return
    data = response.json()
    st.caption(f"Label source: {data.get('label_source', source)} · n={data['n']}")
    if data["insufficient"]:
        st.warning("Fewer than 30 labelled records are available; treat this as insufficient data.")
    if not data["labels"]:
        st.info(data.get("message", "No labels are available for this source and axis."))
        return
    frame = pd.DataFrame(
        [{"label": label, "count": count} for label, count in data["labels"].items()]
    )
    st.plotly_chart(px.bar(frame, x="label", y="count"), use_container_width=True)
    st.dataframe(frame, use_container_width=True, hide_index=True)
    if axis == "sentiment":
        st.write(
            "Model predictions are not ground truth. The emoji-masking ablation is available in "
            "Text Prediction for individual examples; aggregate ablation appears after model processing."
        )


def page_cross_lingual(dataset_id: str):
    st.title("Cross-Lingual Comparison")
    stats = api("GET", f"/datasets/{dataset_id}/emoji-stats", params={"top_k": 100})
    if stats is None:
        return
    items = stats.json()["items"]
    if not items:
        st.info("No emoji statistics are available.")
        return
    emojis = list(dict.fromkeys(item["emoji"] for item in items))
    emoji = st.selectbox("Emoji", emojis)
    lang_values = sorted(set(item["lang"] for item in items))
    languages = st.multiselect("Languages", lang_values, default=lang_values[:3])
    if not languages:
        st.warning("Choose at least one language.")
        return
    axis = st.selectbox(
        "Comparison axis",
        ["gold", "pred", "intent_pred", "intent_manual"],
        format_func=lambda value: {
            "gold": "Sentiment — dataset gold",
            "pred": "Sentiment — model prediction",
            "intent_pred": "Intent — model prediction",
            "intent_manual": "Intent — manual annotation",
        }[value],
    )
    response = api(
        "GET",
        f"/datasets/{dataset_id}/compare",
        params={"emoji": emoji, "langs": ",".join(languages), "axis": axis},
    )
    if response is None:
        return
    data = response.json()
    distributions = data["per_lang"]
    if distributions:
        rows = [
            {"language": language, "label": label, "proportion": proportion}
            for language, values in distributions.items()
            for label, proportion in values.items()
        ]
        st.caption(f"Label source: {data['axis']}; comparisons are descriptive.")
        st.plotly_chart(
            px.bar(pd.DataFrame(rows), x="language", y="proportion", color="label", barmode="group"),
            use_container_width=True,
        )
        st.dataframe(pd.DataFrame(data["jsd"]), use_container_width=True)
        correlations = data["frequency_rank_correlations"]
        if correlations:
            st.subheader("Emoji frequency rank correlation")
            st.dataframe(pd.DataFrame(correlations), use_container_width=True, hide_index=True)
        if any(min(pair["n1"], pair["n2"]) < 30 for pair in data["jsd"]):
            st.warning("At least one comparison has fewer than 30 records; interpret cautiously.")
    else:
        st.warning("No gold/predicted sentiment labels are available for this emoji.")


def page_context(dataset_id: str):
    st.title("Contextual Emoji Analysis")
    stats = api("GET", f"/datasets/{dataset_id}/emoji-stats", params={"top_k": 100})
    if stats is None or not stats.json()["items"]:
        st.info("No emoji observations are available.")
        return
    items = stats.json()["items"]
    emoji = st.selectbox("Emoji", list(dict.fromkeys(item["emoji"] for item in items)))
    languages = ["All"] + sorted(set(item["lang"] for item in items))
    lang = st.selectbox("Language", languages)
    response = api(
        "GET",
        f"/datasets/{dataset_id}/context",
        params={"emoji": emoji, "lang": None if lang == "All" else lang},
    )
    if response is not None:
        data = response.json()
        st.caption("Context categories use model sentiment predictions, not gold emotion labels.")
        cols = st.columns(5)
        for col, key in zip(
            cols,
            ["congruent", "incongruent", "text_neutral", "emoji_only", "unavailable"],
        ):
            col.metric(key.replace("_", " ").title(), data[key])
        st.metric("Posts containing this emoji", data["n"])


def page_evaluation(dataset_id: str):
    st.title("Model Evaluation")
    st.caption("Evaluation is computed only where authentic gold labels and model predictions coexist.")
    response = api("GET", f"/evaluation/{dataset_id}")
    if response is None:
        return
    result = response.json()
    overall = result["overall"]
    if not overall.get("n"):
        st.info(overall.get("message", "No comparable gold and prediction labels are available."))
        return
    st.metric("Evaluation records", overall["n"])
    st.metric("Macro F1", f"{overall['macro_f1']:.3f}")
    st.metric("Accuracy", f"{overall['accuracy']:.3f}")
    st.write("Overall metrics")
    st.json(overall)
    st.write("Train/test baselines")
    st.json(result.get("baselines", {}))
    st.write("Per-language metrics")
    st.json(result["per_language"])
    st.write("Intent model versus manual annotations")
    intent_metrics = result["intent"]
    if intent_metrics.get("n"):
        st.json(intent_metrics)
        st.json(result["intent_per_language"])
    else:
        st.info(intent_metrics.get("message", "No manually annotated intent examples are available."))


def page_predict():
    st.title("Text Prediction")
    st.caption("Model-generated estimates; not validated cultural meanings.")
    with st.form("predict_form"):
        text = st.text_area("Post text (1–1,000 characters)", max_chars=1000)
        language = st.selectbox("Language", ["Auto-detect", "en", "hi", "kn", "ta", "ml"])
        submitted = st.form_submit_button("Analyse")
    if submitted:
        if not text.strip():
            st.warning("Enter text to analyse.")
        else:
            response = api(
                "POST",
                "/predict",
                json={"text": text, "language": None if language == "Auto-detect" else language},
                timeout=600,
            )
            if response is not None:
                result = response.json()
                st.write("Language", result["language"])
                st.write("Emojis", result["emojis"] or "No emoji found")
                st.write("Sentiment with emoji", result["sentiment"]["with_emoji"])
                st.write("Sentiment without emoji", result["sentiment"]["without_emoji"])
                st.write("Emoji sentiment shift", result["sentiment"]["emoji_shift"])
                st.write("Intent top results", result["intent"])
                st.write("Context category", result["congruence"])
                st.info(result["notes"][0])

    st.subheader("Batch prediction")
    batch_file = st.file_uploader("Upload CSV with a text column (up to 256 rows)", type=["csv"])
    if st.button("Analyse batch", disabled=batch_file is None):
        try:
            batch_frame = pd.read_csv(batch_file)
        except (ValueError, pd.errors.ParserError) as exc:
            st.error(f"Could not read the CSV: {exc}")
            return
        if "text" not in batch_frame or batch_frame.empty:
            st.error("Batch CSV must contain a non-empty `text` column.")
            return
        if len(batch_frame) > 256:
            st.error("Batch limit is 256 rows.")
            return
        batch_items = []
        for index, row in batch_frame.iterrows():
            if pd.isna(row["text"]) or not str(row["text"]).strip():
                st.error(f"Batch row {index + 1} has no text.")
                return
            item_id = row.get("id")
            language_value = row.get("language")
            batch_items.append(
                {
                    "id": str(item_id) if pd.notna(item_id) else str(index),
                    "text": str(row["text"]),
                    "language": str(language_value)
                    if pd.notna(language_value) and str(language_value).strip()
                    else None,
                }
            )
        response = api(
            "POST", "/predict/batch", json={"items": batch_items}, timeout=600
        )
        if response is not None:
            results = response.json()["results"]
            st.dataframe(pd.json_normalize(results), use_container_width=True)
            st.download_button(
                "Download batch predictions as JSON",
                data=pd.Series(results).to_json(orient="values", force_ascii=False, indent=2),
                file_name="emolingua_predictions.json",
                mime="application/json",
            )


def page_export(dataset_id: str):
    st.title("Export Results")
    format_name = st.selectbox("Format", ["csv", "json", "md"])
    response = api("GET", f"/export/{dataset_id}", params={"format": format_name})
    if response is not None:
        st.download_button(
            "Download processed results",
            data=response.content,
            file_name=f"{dataset_id}.{format_name}",
            mime=response.headers.get("content-type", "application/octet-stream"),
        )
    annotation = api("GET", f"/annotation/sample/{dataset_id}", params={"n": 200})
    if annotation is not None:
        st.download_button(
            "Download blind annotation sheet",
            data=annotation.content,
            file_name=f"{dataset_id}_annotation.csv",
            mime="text/csv",
        )
    st.subheader("Import manual labels")
    annotation_file = st.file_uploader(
        "Annotated CSV (uid, intent, sentiment)", type=["csv"], key="annotation_import"
    )
    if st.button("Import annotations", disabled=annotation_file is None):
        imported = api(
            "POST",
            f"/annotation/import/{dataset_id}",
            files={
                "file": (
                    annotation_file.name,
                    annotation_file.getvalue(),
                    annotation_file.type,
                )
            },
            timeout=60,
        )
        if imported is not None:
            st.success(f"Imported manual labels for {imported.json()['n_imported']} records.")


st.sidebar.title("EmoLingua")
page = st.sidebar.radio("Navigate", PAGES)
if page == "Overview":
    page_overview()
elif page == "Dataset Management":
    page_datasets()
elif page == "Text Prediction":
    page_predict()
else:
    dataset_id = selected_dataset(dataset_choices())
    if dataset_id:
        if page == "Emoji Frequency":
            page_emoji_frequency(dataset_id)
        elif page == "Sentiment Analysis":
            page_distribution(dataset_id, "sentiment")
        elif page == "Intent Classification":
            page_distribution(dataset_id, "intent")
        elif page == "Cross-Lingual Comparison":
            page_cross_lingual(dataset_id)
        elif page == "Contextual Emoji Analysis":
            page_context(dataset_id)
        elif page == "Model Evaluation":
            page_evaluation(dataset_id)
        elif page == "Export Results":
            page_export(dataset_id)
