from __future__ import annotations

import io
import json
import logging
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path
from typing import Literal

import pandas as pd
import yaml
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from emolingua.analysis.context import context_summary
from emolingua.analysis.crosslingual import (
    compare_distributions,
    frequency_rank_correlation,
)
from emolingua.analysis.emoji_stats import emoji_cooccurrence, emoji_frequency
from emolingua.config import INTENT_THRESHOLD, OUTPUT_DIR
from emolingua.data.manager import (
    dataset_record,
    list_datasets,
    load_dataset,
    register_dataset,
    save_processed,
)
from emolingua.data.lid import detect_language, detect_script
from emolingua.data.emoji_utils import as_list
from emolingua.data.preprocess import preprocess_records
from emolingua.evaluation.annotation import import_annotations, make_annotation_sheet
from emolingua.evaluation.metrics import evaluate_by_language, evaluate_predictions
from emolingua.models.registry import ModelUnavailable, registry
from emolingua.models.sentiment import classify_records
from emolingua.models.baselines import evaluate_sentiment_baselines
from emolingua.pipeline import run_pipeline

logger = logging.getLogger(__name__)
app = FastAPI(title="EmoLingua API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

_jobs: dict[str, dict] = {}
_prediction_requests: dict[str, deque[float]] = defaultdict(deque)
_prediction_limit = 60
_prediction_window = 60.0
_intent_taxonomy = (
    Path(__file__).resolve().parents[3] / "configs" / "intent_taxonomy.yaml"
)


@app.exception_handler(HTTPException)
async def http_error_handler(request, exc: HTTPException) -> JSONResponse:
    detail = exc.detail if isinstance(exc.detail, dict) else {"message": str(exc.detail)}
    return JSONResponse(status_code=exc.status_code, content={"error": detail})


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={
            "error": {
                "code": "VALIDATION_ERROR",
                "message": "Request validation failed.",
                "details": jsonable_encoder(exc.errors()),
            }
        },
    )


@app.middleware("http")
async def prediction_rate_limit(request, call_next):
    if request.url.path in {"/api/v1/predict", "/api/v1/predict/batch"}:
        now = time.monotonic()
        client = request.client.host if request.client else "unknown"
        requests = _prediction_requests[client]
        while requests and now - requests[0] >= _prediction_window:
            requests.popleft()
        if len(requests) >= _prediction_limit:
            return JSONResponse(
                status_code=429,
                content={
                    "error": {
                        "code": "RATE_LIMITED",
                        "message": "Prediction limit exceeded; retry after the current minute.",
                    }
                },
            )
        requests.append(now)
    return await call_next(request)


class ProcessRequest(BaseModel):
    models: bool = False
    intent: bool = False


class PredictRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1000)
    language: str | None = None

    @field_validator("text")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Text must contain a non-whitespace character.")
        return value


class BatchItem(BaseModel):
    id: str | None = None
    text: str = Field(min_length=1, max_length=1000)
    language: str | None = None

    @field_validator("text")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Text must contain a non-whitespace character.")
        return value


class BatchRequest(BaseModel):
    items: list[BatchItem] = Field(min_length=1, max_length=256)


def _records(dataset_id: str) -> pd.DataFrame:
    record = dataset_record(dataset_id)
    if record is None:
        raise HTTPException(status_code=404, detail={"code": "NOT_FOUND", "message": "Dataset not found."})
    if not record["processed"]:
        raise HTTPException(
            status_code=409,
            detail={"code": "INSUFFICIENT_DATA", "message": "Process this dataset before analysis."},
        )
    return load_dataset(dataset_id)


def _run_job(job_id: str, dataset_id: str, request: ProcessRequest) -> None:
    _jobs[job_id] = {"status": "running", "progress": 5, "message": "Preprocessing records."}
    try:
        source = load_dataset(dataset_id, processed=False)
        if request.models or request.intent:
            _jobs[job_id].update(progress=45, message="Running model predictions.")
            if request.intent:
                _intent_taxonomy.parent.mkdir(parents=True, exist_ok=True)
                labels = yaml.safe_load(_intent_taxonomy.read_text(encoding="utf-8"))["intents"]
            else:
                labels = None
            records, card = preprocess_records(source, source="upload")
            records = classify_records(records, intent_labels=labels)
            path = save_processed(dataset_id, records, card)
            frequencies = emoji_frequency(records, top_k=1000)
            frequencies.to_csv(OUTPUT_DIR / f"{dataset_id}_emoji_frequency.csv", index=False)
            outcome = {
                "data_card": card,
                "processed_path": str(path),
                "metrics": evaluate_predictions(records),
            }
        else:
            _jobs[job_id].update(progress=25, message="Building dataset and emoji statistics.")
            outcome = run_pipeline(
                source,
                source="upload",
                run_models=False,
                dataset_id=dataset_id,
            )
        _jobs[job_id] = {
            "status": "completed",
            "progress": 100,
            "message": "Processing completed.",
            "result": outcome,
        }
    except Exception as exc:
        logger.exception("Dataset processing failed for %s", dataset_id)
        _jobs[job_id] = {
            "status": "failed",
            "progress": 100,
            "message": "Dataset processing failed.",
            "error": str(exc),
        }


@app.get("/api/v1/health")
def health() -> dict:
    return {
        "status": "ok",
        "models": {
            "sentiment": registry._sentiment is not None,
            "intent": registry._intent is not None,
        },
        "device": registry.device_name,
    }


@app.get("/api/v1/datasets")
def datasets() -> list[dict]:
    return list_datasets()


@app.post("/api/v1/datasets/upload", status_code=201)
async def upload_dataset(
    file: UploadFile = File(...),
    name: str = Form(..., min_length=1, max_length=120),
    default_language: str | None = Form(None),
) -> dict:
    filename = Path(file.filename or "").name
    suffix = Path(filename).suffix.lower()
    if suffix not in {".csv", ".json", ".jsonl"}:
        raise HTTPException(status_code=400, detail={"code": "VALIDATION_ERROR", "message": "Upload .csv, .json, or .jsonl files only."})
    content = await file.read(50 * 1024 * 1024 + 1)
    if len(content) > 50 * 1024 * 1024:
        raise HTTPException(status_code=413, detail={"code": "VALIDATION_ERROR", "message": "Upload limit is 50 MB."})
    try:
        decoded = content.decode("utf-8-sig")
        if suffix == ".csv":
            frame = pd.read_csv(io.StringIO(decoded))
        else:
            frame = pd.read_json(io.StringIO(decoded), lines=suffix == ".jsonl")
    except (UnicodeDecodeError, ValueError, pd.errors.ParserError) as exc:
        raise HTTPException(status_code=400, detail={"code": "VALIDATION_ERROR", "message": f"Could not parse UTF-8 data: {exc}"}) from exc
    if "text" not in frame.columns and "text_raw" not in frame.columns:
        raise HTTPException(status_code=422, detail={"code": "VALIDATION_ERROR", "message": "Data must have a 'text' or 'text_raw' column."})
    if frame.empty:
        raise HTTPException(status_code=422, detail={"code": "VALIDATION_ERROR", "message": "Dataset contains no records."})
    if default_language and "lang" not in frame and "language" not in frame:
        frame["lang"] = default_language
    try:
        info = register_dataset(frame, name)
    except Exception as exc:
        logger.exception("Dataset registration failed")
        raise HTTPException(status_code=500, detail={"code": "JOB_FAILED", "message": str(exc)}) from exc
    return {"dataset_id": info["id"], "n_rows": info["n_rows"], "warnings": []}


@app.post("/api/v1/datasets/{dataset_id}/process", status_code=202)
def process_dataset(dataset_id: str, request: ProcessRequest, background: BackgroundTasks) -> dict:
    if dataset_record(dataset_id) is None:
        raise HTTPException(status_code=404, detail={"code": "NOT_FOUND", "message": "Dataset not found."})
    job_id = uuid.uuid4().hex
    _jobs[job_id] = {"status": "queued", "progress": 0, "message": "Queued."}
    background.add_task(_run_job, job_id, dataset_id, request)
    return {"job_id": job_id}


@app.get("/api/v1/jobs/{job_id}")
def job_status(job_id: str) -> dict:
    if job_id not in _jobs:
        raise HTTPException(status_code=404, detail={"code": "NOT_FOUND", "message": "Job not found."})
    return _jobs[job_id]


@app.get("/api/v1/datasets/{dataset_id}/emoji-stats")
def emoji_stats(
    dataset_id: str,
    lang: str | None = None,
    top_k: int = Query(default=20, ge=1, le=500),
    min_count: int = Query(default=1, ge=1),
    base: bool = True,
) -> dict:
    records = _records(dataset_id)
    stats = emoji_frequency(records, lang=lang, top_k=top_k, base=base)
    if min_count > 1 and not stats.empty:
        stats = stats.loc[stats["count"] >= min_count]
    return {"lang": lang, "items": stats.to_dict(orient="records"), "label_source": "observed_counts"}


@app.get("/api/v1/datasets/{dataset_id}/cooccurrence")
def cooccurrence(
    dataset_id: str,
    lang: str | None = None,
    emoji: str | None = None,
    kind: Literal["emoji", "word"] = "emoji",
    top_k: int = Query(default=20, ge=1, le=500),
    min_count: int = Query(default=5, ge=1),
) -> dict:
    records = _records(dataset_id)
    items = emoji_cooccurrence(
        records, lang=lang, emoji_filter=emoji, kind=kind, min_count=min_count, top_k=top_k
    )
    return {"items": items.to_dict(orient="records"), "metric": "NPMI"}


@app.get("/api/v1/datasets/{dataset_id}/distribution")
def distribution(
    dataset_id: str,
    axis: Literal["sentiment", "intent"] = "sentiment",
    lang: str | None = None,
    emoji: str | None = None,
    source: Literal["gold", "pred", "manual"] = "gold",
) -> dict:
    records = _records(dataset_id)
    column = {
        ("sentiment", "gold"): "sent_gold",
        ("sentiment", "pred"): "sent_pred",
        ("sentiment", "manual"): "sent_gold_manual",
        ("intent", "gold"): "intent_gold",
        ("intent", "pred"): "intent_pred",
        ("intent", "manual"): "intent_gold_manual",
    }[(axis, source)]
    if column not in records:
        return {"n": 0, "labels": {}, "insufficient": True, "message": f"No {source} {axis} labels available."}
    filtered = records.loc[records[column].notna()]
    if lang:
        filtered = filtered.loc[filtered["lang"].eq(lang)]
    if emoji:
        filtered = filtered.loc[
            filtered["emoji_base"].map(lambda values: emoji in as_list(values))
        ]
    counts = filtered[column].astype(str).value_counts()
    return {
        "n": int(len(filtered)),
        "labels": counts.to_dict(),
        "insufficient": len(filtered) < 30,
        "label_source": source,
    }


@app.get("/api/v1/datasets/{dataset_id}/compare")
def compare(
    dataset_id: str,
    emoji: str,
    langs: str | None = None,
    axis: Literal["gold", "pred", "intent_pred", "intent_manual"] = "gold",
) -> dict:
    records = _records(dataset_id)
    column = {
        "gold": "sent_gold",
        "pred": "sent_pred",
        "intent_pred": "intent_pred",
        "intent_manual": "intent_gold_manual",
    }[axis]
    languages = [value.strip() for value in langs.split(",")] if langs else None
    normalized, pairs = compare_distributions(
        records, emoji=emoji, axis=column, languages=languages
    )
    rank_correlation = frequency_rank_correlation(
        emoji_frequency(records, top_k=1000)
    )
    return {
        "emoji": emoji,
        "axis": column,
        "per_lang": normalized.to_dict(orient="index"),
        "jsd": pairs.to_dict(orient="records"),
        "frequency_rank_correlations": rank_correlation.to_dict(orient="records"),
    }


@app.get("/api/v1/datasets/{dataset_id}/context")
def context(dataset_id: str, emoji: str, lang: str | None = None) -> dict:
    return context_summary(_records(dataset_id), emoji=emoji, lang=lang)


def _predict_items(items: list[BatchItem]) -> list[dict]:
    input_records = pd.DataFrame(
        [
            {"uid": item.id or str(index), "text": item.text, "lang": item.language}
            for index, item in enumerate(items)
        ]
    )
    records, _ = preprocess_records(
        input_records, source="prediction", filter_records=False
    )
    labels = yaml.safe_load(_intent_taxonomy.read_text(encoding="utf-8"))["intents"]
    predicted = classify_records(records, intent_labels=labels)
    output = []
    for (index, row), item in zip(predicted.iterrows(), items):
        language = item.language or row["lang_pred"] or detect_language(item.text) or "und"
        sentiment = row.get("sent_prob")
        sentiment_without = row.get("sent_prob_noemoji")
        intent_top = row.get("intent_top", [])
        top_score = intent_top[0]["score"] if intent_top else 0.0
        if not intent_top or top_score < INTENT_THRESHOLD:
            intent_label = "uncertain"
        else:
            intent_label = intent_top[0]["label"]
        if row.get("emoji_only"):
            congruence = "emoji_only"
        elif not row.get("text_noemoji"):
            congruence = "emoji_only"
        elif not row.get("sent_pred_noemoji") or row.get("sent_pred_noemoji") == "neutral":
            congruence = "text_neutral"
        elif row.get("sent_pred") == row.get("sent_pred_noemoji"):
            congruence = "congruent"
        else:
            congruence = "incongruent"
        output.append(
            {
                "id": item.id,
                "language": {
                    "value": language,
                    "source": "user" if item.language else "detected",
                    "script": detect_script(item.text),
                },
                "emojis": row["emojis"],
                "sentiment": {
                    "with_emoji": sentiment,
                    "without_emoji": sentiment_without,
                    "emoji_shift": row.get("emoji_sentiment_shift"),
                },
                "intent": {
                    "tier": "T1",
                    "top": intent_top,
                    "label": intent_label,
                    "uncertain": intent_label == "uncertain",
                },
                "congruence": congruence,
                "label_source": "model_prediction",
                "notes": [
                    "Predictions are model estimates, not validated cultural meanings."
                ],
            }
        )
    return output


@app.post("/api/v1/predict")
def predict(request: PredictRequest) -> dict:
    try:
        return _predict_items([BatchItem(text=request.text, language=request.language)])[0]
    except ModelUnavailable as exc:
        raise HTTPException(status_code=503, detail={"code": "MODEL_UNAVAILABLE", "message": str(exc)}) from exc
    except Exception as exc:
        logger.exception("Prediction request failed")
        raise HTTPException(status_code=500, detail={"code": "JOB_FAILED", "message": str(exc)}) from exc


@app.post("/api/v1/predict/batch")
def predict_batch(request: BatchRequest) -> dict:
    try:
        return {"results": _predict_items(request.items)}
    except ModelUnavailable as exc:
        raise HTTPException(status_code=503, detail={"code": "MODEL_UNAVAILABLE", "message": str(exc)}) from exc
    except Exception as exc:
        logger.exception("Batch prediction request failed")
        raise HTTPException(status_code=500, detail={"code": "JOB_FAILED", "message": str(exc)}) from exc


@app.get("/api/v1/evaluation/{run_id}")
def evaluation(run_id: str) -> dict:
    records = _records(run_id)
    intent_labels = yaml.safe_load(_intent_taxonomy.read_text(encoding="utf-8"))["intents"]
    intent_labels.append("uncertain")
    return {
        "overall": evaluate_predictions(records),
        "per_language": evaluate_by_language(records),
        "intent": evaluate_predictions(
            records,
            gold_column="intent_gold_manual",
            prediction_column="intent_pred",
            labels=intent_labels,
            label_source="manual_gold_vs_model_prediction",
        ),
        "intent_per_language": evaluate_by_language(
            records,
            gold_column="intent_gold_manual",
            prediction_column="intent_pred",
            labels=intent_labels,
            label_source="manual_gold_vs_model_prediction",
        ),
        "baselines": evaluate_sentiment_baselines(records),
    }


@app.get("/api/v1/annotation/sample/{dataset_id}")
def annotation_sample(dataset_id: str, lang: str | None = None, n: int = 200) -> StreamingResponse:
    records = _records(dataset_id)
    if lang:
        records = records.loc[records["lang"].eq(lang)]
    try:
        sheet = make_annotation_sheet(records, n=n)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={"code": "VALIDATION_ERROR", "message": str(exc)}) from exc
    content = sheet.to_csv(index=False).encode("utf-8")
    return StreamingResponse(
        io.BytesIO(content),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{dataset_id}_annotation.csv"'},
    )


@app.post("/api/v1/annotation/import/{dataset_id}")
async def annotation_import(dataset_id: str, file: UploadFile = File(...)) -> dict:
    record = dataset_record(dataset_id)
    if record is None:
        raise HTTPException(status_code=404, detail={"code": "NOT_FOUND", "message": "Dataset not found."})
    try:
        content = (await file.read(10 * 1024 * 1024 + 1)).decode("utf-8-sig")
        if len(content.encode("utf-8")) > 10 * 1024 * 1024:
            raise ValueError("Annotation file exceeds the 10 MB limit.")
        sheet = pd.read_csv(io.StringIO(content))
        records = load_dataset(dataset_id)
        merged = import_annotations(records, sheet)
        card_path = Path(record["processed_path"]).with_name(f"{dataset_id}_data_card.json")
        card = json.loads(card_path.read_text(encoding="utf-8")) if card_path.exists() else {}
        card["annotation_rows_imported"] = len(sheet)
        save_processed(dataset_id, merged, card)
    except (UnicodeDecodeError, ValueError, pd.errors.ParserError) as exc:
        raise HTTPException(status_code=422, detail={"code": "VALIDATION_ERROR", "message": str(exc)}) from exc
    return {
        "n_imported": int(
            merged[["intent_gold_manual", "sent_gold_manual"]].notna().any(axis=1).sum()
        )
    }


@app.get("/api/v1/export/{run_id}")
def export(run_id: str, format: Literal["csv", "json", "md"] = "csv") -> StreamingResponse:
    records = _records(run_id)
    if format == "csv":
        content, media_type = records.to_csv(index=False).encode("utf-8"), "text/csv"
    elif format == "json":
        content, media_type = records.to_json(orient="records", force_ascii=False, indent=2).encode("utf-8"), "application/json"
    else:
        content = (
            f"# EmoLingua export: {run_id}\n\nRows: {len(records)}\n\n"
            "Predictions are model estimates; gold and manual annotation columns remain separate.\n"
        ).encode("utf-8")
        media_type = "text/markdown"
    return StreamingResponse(
        io.BytesIO(content),
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{run_id}.{format}"'},
    )
