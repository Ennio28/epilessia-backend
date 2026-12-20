"""Storico locale di addestramenti e test (SQLite, solo libreria standard).

Ogni riga di ``runs`` e' un addestramento (``action='train'``) o un test di una rete
salvata (``action='test'``), con parametri, risultato e, per i training, la curva di loss.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at     TEXT    NOT NULL,
    action         TEXT    NOT NULL CHECK (action IN ('train', 'test')),
    dataset        TEXT    NOT NULL,
    network        TEXT    NOT NULL,
    balance        INTEGER NOT NULL,
    specification  TEXT    NOT NULL,
    classification TEXT    NOT NULL,
    epochs         INTEGER,
    enc1           INTEGER,
    enc2           INTEGER,
    duration_s     REAL,
    pre_sensitivity  REAL, pre_specificity  REAL,
    ict_sensitivity  REAL, ict_specificity  REAL,
    pre_auc REAL, ict_auc REAL,
    result         TEXT    NOT NULL,   -- JSON: metriche complete + timeline
    history        TEXT                -- JSON: curva di loss (solo training)
);
CREATE INDEX IF NOT EXISTS idx_runs_dataset ON runs (dataset, id DESC);
"""

# Colonne mostrate nell'elenco (senza i JSON pesanti)
_LIST_COLUMNS = (
    "id, created_at, action, dataset, network, balance, specification, classification, "
    "epochs, enc1, enc2, duration_s, pre_sensitivity, pre_specificity, "
    "ict_sensitivity, ict_specificity, pre_auc, ict_auc, model_version, model_dataset"
)

# colonne aggiunte dopo la prima versione: si aggiungono ai database gia' esistenti
# model_version: versione della rete usata (train: quella prodotta; test: quella testata); NULL nei run vecchi
# model_dataset: dataset su cui la rete era stata addestrata, solo per i test su un altro dataset (NULL = lo stesso)
_MIGRATIONS = {"pre_auc": "REAL", "ict_auc": "REAL", "model_version": "TEXT", "model_dataset": "TEXT"}

# creato dopo le migrazioni: sui database vecchi la colonna model_version esiste solo da allora
_POST_MIGRATION = "CREATE INDEX IF NOT EXISTS idx_runs_version ON runs (dataset, network, model_version, id DESC)"


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    """Una connessione per operazione: semplice e sicura tra thread diversi."""
    conn = sqlite3.connect(config.DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        conn.executescript(SCHEMA)
        have = {r["name"] for r in conn.execute("PRAGMA table_info(runs)")}
        for column, kind in _MIGRATIONS.items():
            if column not in have:
                conn.execute(f"ALTER TABLE runs ADD COLUMN {column} {kind}")
        conn.execute(_POST_MIGRATION)
        with conn:  # commit / rollback
            yield conn
    finally:
        conn.close()


def _row(r: sqlite3.Row) -> dict[str, Any]:
    d = dict(r)
    d["balance"] = bool(d["balance"])
    for key in ("result", "history"):
        if key in d:
            d[key] = json.loads(d[key]) if d[key] is not None else None
    return d


def save_run(*, action: str, dataset: str, network: str, balance: bool, specification: str,
             classification: str, result: dict, epochs: int | None = None,
             enc1: int | None = None, enc2: int | None = None,
             duration_s: float | None = None, history: list[dict] | None = None,
             model_version: str | None = None, model_dataset: str | None = None) -> int:
    with connect() as conn:
        cur = conn.execute(
            """INSERT INTO runs (created_at, action, dataset, network, balance, specification,
                   classification, epochs, enc1, enc2, duration_s, pre_sensitivity, pre_specificity,
                   ict_sensitivity, ict_specificity, pre_auc, ict_auc, result, history, model_version, model_dataset)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"), action, dataset, network,
             int(balance), specification, classification, epochs, enc1, enc2, duration_s,
             result["preictal"]["sensitivity"], result["preictal"]["specificity"],
             result["ictal"]["sensitivity"], result["ictal"]["specificity"],
             result["preictal"].get("auc"), result["ictal"].get("auc"),
             json.dumps(result), None if history is None else json.dumps(history), model_version, model_dataset),
        )
        return int(cur.lastrowid)


def list_runs(dataset: str | None = None, limit: int = 50) -> list[dict]:
    limit = max(1, min(limit, 500))
    sql = f"SELECT {_LIST_COLUMNS} FROM runs"
    args: list[Any] = []
    if dataset:
        sql += " WHERE dataset = ?"
        args.append(dataset)
    sql += " ORDER BY id DESC LIMIT ?"
    args.append(limit)
    with connect() as conn:
        return [_row(r) for r in conn.execute(sql, args)]


def latest_run(dataset: str, network: str, action: str) -> dict | None:
    """Ultima esecuzione completa (con JSON) di una rete su un dataset."""
    with connect() as conn:
        r = conn.execute("SELECT * FROM runs WHERE dataset = ? AND network = ? AND action = ? ORDER BY id DESC LIMIT 1",
                         (dataset, network, action)).fetchone()
    return _row(r) if r else None


def runs_for(dataset: str, network: str) -> list[dict]:
    """Esecuzioni di una rete su un dataset senza i JSON pesanti (id, created_at, action, model_version, ...),
    dalla piu' recente: una sola query per coppia, poi ``get_run`` solo per quelle che servono."""
    with connect() as conn:
        return [_row(r) for r in conn.execute(
            f"SELECT {_LIST_COLUMNS} FROM runs WHERE dataset = ? AND network = ? ORDER BY id DESC",
            (dataset, network))]


def all_runs() -> list[dict]:
    """Tutti i run completi (con JSON), dal piu' vecchio: usato per la copia su PostgreSQL."""
    with connect() as conn:
        return [_row(r) for r in conn.execute("SELECT * FROM runs ORDER BY id")]


def get_run(run_id: int) -> dict | None:
    with connect() as conn:
        r = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
    return _row(r) if r else None


def delete_run(run_id: int) -> bool:
    with connect() as conn:
        return conn.execute("DELETE FROM runs WHERE id = ?", (run_id,)).rowcount > 0


def clear_runs(dataset: str | None = None) -> int:
    with connect() as conn:
        if dataset:
            return conn.execute("DELETE FROM runs WHERE dataset = ?", (dataset,)).rowcount
        return conn.execute("DELETE FROM runs").rowcount
