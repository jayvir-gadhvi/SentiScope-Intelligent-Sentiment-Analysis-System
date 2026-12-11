"""SQLite storage for SentiScope analyses.

The database file is created on first use and is ignored by git.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

DB_PATH = Path(__file__).resolve().parent / "sentiscope.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    text TEXT NOT NULL,
    sentiment TEXT NOT NULL CHECK (sentiment IN ('positive', 'negative', 'neutral')),
    confidence REAL NOT NULL,
    created_at TEXT NOT NULL
)
"""

SENTIMENTS = ("positive", "negative", "neutral")


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        connection.commit()
    finally:
        connection.close()


def init_db() -> None:
    with connect() as connection:
        connection.execute(SCHEMA)


def add_analysis(text: str, sentiment: str, confidence: float) -> int:
    with connect() as connection:
        cursor = connection.execute(
            "INSERT INTO analyses (text, sentiment, confidence, created_at) "
            "VALUES (?, ?, ?, datetime('now', 'localtime'))",
            (text, sentiment, round(float(confidence), 4)),
        )
        return int(cursor.lastrowid)


def get_analyses(limit: int | None = None) -> pd.DataFrame:
    query = "SELECT id, text, sentiment, confidence, created_at FROM analyses ORDER BY id DESC"
    params: tuple[Any, ...] = ()
    if limit is not None:
        query += " LIMIT ?"
        params = (limit,)

    with connect() as connection:
        rows = connection.execute(query, params).fetchall()
    return pd.DataFrame([dict(row) for row in rows])


def get_analysis(analysis_id: int) -> dict | None:
    with connect() as connection:
        row = connection.execute(
            "SELECT id, text, sentiment, confidence, created_at FROM analyses WHERE id = ?",
            (analysis_id,),
        ).fetchone()
    return dict(row) if row else None


def delete_analysis(analysis_id: int) -> bool:
    with connect() as connection:
        cursor = connection.execute(
            "DELETE FROM analyses WHERE id = ?", (analysis_id,)
        )
        return cursor.rowcount > 0


def clear_analyses() -> int:
    with connect() as connection:
        cursor = connection.execute("DELETE FROM analyses")
        return cursor.rowcount


def get_stats() -> dict:
    """Total, per-class counts and percentages of saved analyses."""
    with connect() as connection:
        rows = connection.execute(
            "SELECT sentiment, COUNT(*) AS count FROM analyses GROUP BY sentiment"
        ).fetchall()

    counts = {sentiment: 0 for sentiment in SENTIMENTS}
    for row in rows:
        counts[row["sentiment"]] = int(row["count"])

    total = sum(counts.values())
    percentages = {
        sentiment: (count / total * 100) if total else 0.0
        for sentiment, count in counts.items()
    }
    dominant = max(counts, key=counts.get) if total else None

    return {
        "total": total,
        "counts": counts,
        "percentages": percentages,
        "dominant": dominant,
    }
