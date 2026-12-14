from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from emolingua.config import DATA_DIR, PROCESSED_DIR, RAW_DIR

DB_PATH = DATA_DIR / "metadata.sqlite3"


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS datasets (
                id TEXT PRIMARY KEY, name TEXT NOT NULL, source TEXT NOT NULL,
                languages TEXT NOT NULL, n_rows INTEGER NOT NULL,
                licence TEXT, raw_path TEXT NOT NULL, processed_path TEXT,
                processed INTEGER NOT NULL DEFAULT 0
            )"""
        )
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def register_dataset(
    frame: pd.DataFrame,
    name: str,
    *,
    source: str = "upload",
    licence: str = "User-provided",
    dataset_id: str | None = None,
) -> dict[str, Any]:
    if frame.empty:
        raise ValueError("Dataset must contain at least one row.")
    dataset_id = dataset_id or uuid.uuid4().hex[:12]
    raw_path = RAW_DIR / f"{dataset_id}.parquet"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(raw_path, index=False)
    languages = sorted(
        set(frame.get("lang", frame.get("language", pd.Series(dtype=str))).dropna().astype(str))
    )
    with _connect() as connection:
        connection.execute(
            "INSERT INTO datasets (id,name,source,languages,n_rows,licence,raw_path) "
            "VALUES (?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET "
            "name=excluded.name, source=excluded.source, languages=excluded.languages, "
            "n_rows=excluded.n_rows, licence=excluded.licence, raw_path=excluded.raw_path, "
            "processed_path=NULL, processed=0",
            (
                dataset_id,
                name,
                source,
                json.dumps(languages),
                len(frame),
                licence,
                str(raw_path),
            ),
        )
    return {
        "id": dataset_id,
        "name": name,
        "source": source,
        "languages": languages,
        "n_rows": len(frame),
        "licence": licence,
        "processed": False,
    }


def list_datasets() -> list[dict[str, Any]]:
    with _connect() as connection:
        rows = connection.execute("SELECT * FROM datasets ORDER BY rowid DESC").fetchall()
    return [
        {
            "id": row["id"],
            "name": row["name"],
            "source": row["source"],
            "languages": json.loads(row["languages"]),
            "n_rows": row["n_rows"],
            "licence": row["licence"],
            "processed": bool(row["processed"]),
        }
        for row in rows
    ]


def dataset_record(dataset_id: str) -> dict[str, Any] | None:
    with _connect() as connection:
        row = connection.execute("SELECT * FROM datasets WHERE id=?", (dataset_id,)).fetchone()
    if row is None:
        return None
    return dict(row)


def load_dataset(dataset_id: str, *, processed: bool = True) -> pd.DataFrame:
    record = dataset_record(dataset_id)
    if record is None:
        raise FileNotFoundError(f"Dataset '{dataset_id}' does not exist.")
    path = record["processed_path"] if processed and record["processed_path"] else record["raw_path"]
    return pd.read_parquet(path)


def save_processed(dataset_id: str, frame: pd.DataFrame, data_card: dict[str, Any]) -> Path:
    path = PROCESSED_DIR / f"{dataset_id}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    card_path = PROCESSED_DIR / f"{dataset_id}_data_card.json"
    card_path.write_text(json.dumps(data_card, indent=2, default=str), encoding="utf-8")
    languages = sorted(set(frame["lang"].dropna().astype(str))) if "lang" in frame else []
    with _connect() as connection:
        cursor = connection.execute(
            "UPDATE datasets SET processed_path=?, processed=1, n_rows=?, languages=? WHERE id=?",
            (str(path), len(frame), json.dumps(languages), dataset_id),
        )
        if cursor.rowcount == 0:
            raise FileNotFoundError(f"Dataset '{dataset_id}' does not exist.")
    return path
