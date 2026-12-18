"""Archivio PostgreSQL (opzionale) di storico run, reti addestrate (.pt) e dataset (.mat).

Affianca SQLite e i file locali: nulla viene scritto qui finche' non lo si chiede via
``/api/pg/...``. Reti e dataset sono salvati come ``bytea`` (limite PostgreSQL: 1 GB per valore).
Il driver ``psycopg`` e' importato solo all'uso, cosi' l'app parte anche senza.
"""
from __future__ import annotations

import hashlib
import math
import threading
from contextlib import contextmanager
from typing import Any, Iterator

from . import config


class PgUnavailable(RuntimeError):
    """Driver mancante o server PostgreSQL non raggiungibile."""


SCHEMA = """
CREATE TABLE IF NOT EXISTS pg_runs (
    id             BIGSERIAL PRIMARY KEY,
    source_run_id  INTEGER,                      -- id nello storico SQLite di origine
    created_at     TIMESTAMPTZ NOT NULL,
    saved_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    action         TEXT    NOT NULL CHECK (action IN ('train', 'test')),
    dataset        TEXT    NOT NULL,
    network        TEXT    NOT NULL,
    balance        BOOLEAN NOT NULL,
    specification  TEXT    NOT NULL,
    classification TEXT    NOT NULL,
    epochs         INTEGER,
    enc1           INTEGER,
    enc2           INTEGER,
    duration_s     DOUBLE PRECISION,
    pre_sensitivity DOUBLE PRECISION, pre_specificity DOUBLE PRECISION,
    ict_sensitivity DOUBLE PRECISION, ict_specificity DOUBLE PRECISION,
    pre_auc DOUBLE PRECISION, ict_auc DOUBLE PRECISION,
    result         JSONB   NOT NULL,
    history        JSONB,
    UNIQUE (source_run_id, created_at)           -- salvare due volte lo stesso run e' idempotente
);
CREATE INDEX IF NOT EXISTS idx_pg_runs_dataset ON pg_runs (dataset, id DESC);
-- versione della rete usata dal run (NULL nei run precedenti): aggiunta ai database gia' esistenti
ALTER TABLE pg_runs ADD COLUMN IF NOT EXISTS model_version TEXT;

CREATE TABLE IF NOT EXISTS pg_models (
    dataset    TEXT NOT NULL,
    kind       TEXT NOT NULL,
    meta       JSONB NOT NULL,
    size_bytes BIGINT NOT NULL,
    sha256     TEXT NOT NULL,
    content    BYTEA NOT NULL,
    saved_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (dataset, kind)
);

CREATE TABLE IF NOT EXISTS pg_datasets (
    id         TEXT PRIMARY KEY,
    size_bytes BIGINT NOT NULL,
    sha256     TEXT NOT NULL,
    content    BYTEA NOT NULL,
    saved_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""

_RUN_LIST_COLUMNS = (
    "id, source_run_id, created_at, saved_at, action, dataset, network, balance, specification, "
    "classification, epochs, enc1, enc2, duration_s, pre_sensitivity, pre_specificity, "
    "ict_sensitivity, ict_specificity, pre_auc, ict_auc, model_version"
)

_schema_ready: set[str] = set()
_schema_lock = threading.Lock()


def _ensure_schema(conn) -> None:
    with _schema_lock:
        if config.PG_URL not in _schema_ready:
            conn.execute(SCHEMA)
            _schema_ready.add(config.PG_URL)


@contextmanager
def connect() -> Iterator[Any]:
    """Una connessione per operazione; commit/rollback e chiusura alla fine del blocco."""
    try:
        import psycopg
        from psycopg.rows import dict_row
    except ImportError as e:
        raise PgUnavailable("Driver mancante: pip install 'psycopg[binary]'") from e
    try:
        conn = psycopg.connect(config.PG_URL, connect_timeout=5, row_factory=dict_row)
    except psycopg.OperationalError as e:
        raise PgUnavailable(f"PostgreSQL non raggiungibile: {e}".strip()) from e
    with conn:
        _ensure_schema(conn)
        yield conn


def _clean(value: Any) -> Any:
    """JSONB non accetta NaN/Infinity (es. una loss divergente): diventano null."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def _jsonb(value: Any):
    from psycopg.types.json import Jsonb
    return None if value is None else Jsonb(_clean(value))


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def server_version() -> str:
    with connect() as conn:
        return conn.execute("SHOW server_version").fetchone()["server_version"]


# --------------------------------------------------------------------------- #
# Run
# --------------------------------------------------------------------------- #
def save_run(run: dict) -> tuple[int, bool]:
    """Salva un run (dict come restituito da ``db.get_run``). Ritorna (id, nuovo?)."""
    res = run["result"]
    with connect() as conn:
        row = conn.execute(
            """INSERT INTO pg_runs (source_run_id, created_at, action, dataset, network, balance,
                   specification, classification, epochs, enc1, enc2, duration_s,
                   pre_sensitivity, pre_specificity, ict_sensitivity, ict_specificity,
                   pre_auc, ict_auc, result, history, model_version)
               VALUES (%s, %s::timestamptz, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                       %s, %s, %s, %s, %s, %s, %s, %s, %s)
               ON CONFLICT (source_run_id, created_at) DO UPDATE SET saved_at = now(),
                   model_version = COALESCE(pg_runs.model_version, EXCLUDED.model_version)
               RETURNING id, (xmax = 0) AS inserted""",
            (run.get("id"), run["created_at"], run["action"], run["dataset"], run["network"],
             bool(run["balance"]), run["specification"], run["classification"], run.get("epochs"),
             run.get("enc1"), run.get("enc2"), run.get("duration_s"),
             res["preictal"]["sensitivity"], res["preictal"]["specificity"],
             res["ictal"]["sensitivity"], res["ictal"]["specificity"],
             res["preictal"].get("auc"), res["ictal"].get("auc"),
             _jsonb(res), _jsonb(run.get("history")), run.get("model_version")),
        ).fetchone()
    return int(row["id"]), bool(row["inserted"])


def list_runs(dataset: str | None = None, limit: int = 50) -> list[dict]:
    limit = max(1, min(limit, 500))
    sql = f"SELECT {_RUN_LIST_COLUMNS} FROM pg_runs"
    args: list[Any] = []
    if dataset:
        sql += " WHERE dataset = %s"
        args.append(dataset)
    sql += " ORDER BY id DESC LIMIT %s"
    args.append(limit)
    with connect() as conn:
        return conn.execute(sql, args).fetchall()


def get_run(run_id: int) -> dict | None:
    with connect() as conn:
        return conn.execute("SELECT * FROM pg_runs WHERE id = %s", (run_id,)).fetchone()


def delete_run(run_id: int) -> bool:
    with connect() as conn:
        return conn.execute("DELETE FROM pg_runs WHERE id = %s", (run_id,)).rowcount > 0


# --------------------------------------------------------------------------- #
# Reti addestrate
# --------------------------------------------------------------------------- #
def save_model(dataset: str, kind: str, content: bytes, meta: dict) -> dict:
    with connect() as conn:
        return conn.execute(
            """INSERT INTO pg_models (dataset, kind, meta, size_bytes, sha256, content)
               VALUES (%s, %s, %s, %s, %s, %s)
               ON CONFLICT (dataset, kind) DO UPDATE SET meta = EXCLUDED.meta,
                   size_bytes = EXCLUDED.size_bytes, sha256 = EXCLUDED.sha256,
                   content = EXCLUDED.content, saved_at = now()
               RETURNING dataset, kind, size_bytes, sha256, saved_at""",
            (dataset, kind, _jsonb(meta), len(content), _sha256(content), content),
        ).fetchone()


def list_models(dataset: str | None = None) -> list[dict]:
    sql = "SELECT dataset, kind, meta, size_bytes, sha256, saved_at FROM pg_models"
    args: list[Any] = []
    if dataset:
        sql += " WHERE dataset = %s"
        args.append(dataset)
    with connect() as conn:
        return conn.execute(sql + " ORDER BY dataset, kind", args).fetchall()


def get_model_file(dataset: str, kind: str) -> bytes | None:
    with connect() as conn:
        row = conn.execute("SELECT content FROM pg_models WHERE dataset = %s AND kind = %s",
                           (dataset, kind)).fetchone()
    return bytes(row["content"]) if row else None


def delete_model(dataset: str, kind: str) -> bool:
    with connect() as conn:
        return conn.execute("DELETE FROM pg_models WHERE dataset = %s AND kind = %s",
                            (dataset, kind)).rowcount > 0


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
def save_dataset(dataset_id: str, content: bytes) -> dict:
    with connect() as conn:
        return conn.execute(
            """INSERT INTO pg_datasets (id, size_bytes, sha256, content) VALUES (%s, %s, %s, %s)
               ON CONFLICT (id) DO UPDATE SET size_bytes = EXCLUDED.size_bytes,
                   sha256 = EXCLUDED.sha256, content = EXCLUDED.content, saved_at = now()
               RETURNING id, size_bytes, sha256, saved_at""",
            (dataset_id, len(content), _sha256(content), content),
        ).fetchone()


def list_datasets() -> list[dict]:
    with connect() as conn:
        return conn.execute(
            "SELECT id, size_bytes, sha256, saved_at FROM pg_datasets ORDER BY id").fetchall()


def get_dataset_file(dataset_id: str) -> bytes | None:
    with connect() as conn:
        row = conn.execute("SELECT content FROM pg_datasets WHERE id = %s", (dataset_id,)).fetchone()
    return bytes(row["content"]) if row else None


def delete_dataset(dataset_id: str) -> bool:
    with connect() as conn:
        return conn.execute("DELETE FROM pg_datasets WHERE id = %s", (dataset_id,)).rowcount > 0
