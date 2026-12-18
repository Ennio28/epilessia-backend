"""runs.model_version: migrazione del db SQLite, scrittura, lettura; compatibilita' con PostgreSQL."""
import os
import sqlite3
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from app import config, db, pgdb, pg_api, pipeline, versions
from app.main import app
from app.models import build_model

from .test_db import fake_result, save

client = TestClient(app)

OLD_SCHEMA = """
CREATE TABLE runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, action TEXT NOT NULL,
    dataset TEXT NOT NULL, network TEXT NOT NULL, balance INTEGER NOT NULL, specification TEXT NOT NULL,
    classification TEXT NOT NULL, epochs INTEGER, enc1 INTEGER, enc2 INTEGER, duration_s REAL,
    pre_sensitivity REAL, pre_specificity REAL, ict_sensitivity REAL, ict_specificity REAL,
    result TEXT NOT NULL, history TEXT);
"""


def columns():
    with closing(sqlite3.connect(config.DB_PATH)) as conn:
        return {r[1] for r in conn.execute("PRAGMA table_info(runs)")}


def test_old_database_is_migrated_and_old_rows_keep_a_null_version():
    with closing(sqlite3.connect(config.DB_PATH)) as conn:  # db di una versione molto precedente (anche senza *_auc)
        conn.executescript(OLD_SCHEMA)
        conn.execute("INSERT INTO runs (created_at, action, dataset, network, balance, specification,"
                     " classification, result) VALUES ('2026-12-01T10:00:00+00:00', 'train', 'synthetic',"
                     " 'cnn', 0, 'none', 'point', '{\"preictal\": {}, \"ictal\": {}}')")
        conn.commit()
    assert "model_version" not in columns()

    runs = db.list_runs()  # la prima connessione migra (e crea l'indice dopo la colonna)
    assert {"model_version", "pre_auc", "ict_auc"} <= columns()
    assert runs[0]["model_version"] is None
    with closing(sqlite3.connect(config.DB_PATH)) as conn:
        assert "idx_runs_version" in {r[0] for r in conn.execute("SELECT name FROM sqlite_master")}

    new = save(model_version="20261218T110316Z")
    assert db.get_run(new)["model_version"] == "20261218T110316Z"
    assert db.get_run(runs[0]["id"])["model_version"] is None


def test_runs_for_is_per_pair_light_and_newest_first():
    a = save(dataset="A", network="cnn", model_version="v1")
    b = save(dataset="A", network="cnn", action="test")
    save(dataset="B", network="cnn")
    save(dataset="A", network="lstm")
    rows = db.runs_for("A", "cnn")
    assert [r["id"] for r in rows] == [b, a] and "result" not in rows[0]
    assert [r["model_version"] for r in rows] == [None, "v1"]
    assert db.runs_for("A", "multilayer") == []
    assert "model_version" in db.list_runs()[0]  # anche nell'elenco dello storico


def test_save_without_version_is_still_valid():
    assert db.get_run(save())["model_version"] is None


# ------------------------------------------------- PostgreSQL
def test_pg_sync_ignores_versions_folder_and_uploads_the_current_bytes(monkeypatch):
    model = build_model("multilayer", n_in=29)
    for hour in (10, 11):
        versions.write_current("99001", "multilayer", {
            "state": model.state_dict(), "bias": [0.0] * 3,
            "meta": {"dataset": "99001", "kind": "multilayer", "trained_at": f"2026-12-18T{hour}:00:00+00:00"}})
    assert (config.MODELS_DIR / "99001" / ".versions" / "multilayer").is_dir()
    sent = []
    monkeypatch.setattr(pgdb, "save_model", lambda ds, kind, content, meta: sent.append((ds, kind, content, meta)) or {})
    monkeypatch.setattr(pgdb, "save_run", lambda run: (1, True))
    r = client.post("/api/pg/sync")
    assert r.status_code == 200
    [(ds, kind, content, meta)] = sent  # una sola rete (la corrente), la cartella .versions e' ignorata
    assert (ds, kind) == ("99001", "multilayer")
    assert content == pipeline.model_path("99001", "multilayer").read_bytes()
    assert meta["version"] == "20261218T110000Z"


PG_TEST_URL = os.environ.get("EPILESSIA_PG_TEST_URL")
pg = pytest.mark.skipif(not PG_TEST_URL, reason="EPILESSIA_PG_TEST_URL non impostata")


@pytest.fixture
def pg_db(monkeypatch):
    monkeypatch.setattr(config, "PG_URL", PG_TEST_URL)
    with pgdb.connect() as conn:
        conn.execute("TRUNCATE pg_runs, pg_models, pg_datasets RESTART IDENTITY")
    yield


@pg
def test_pg_run_keeps_model_version_and_does_not_lose_it_on_resync(pg_db):
    run_id = save(model_version="20261218T110316Z")
    first = client.post(f"/api/pg/runs/{run_id}").json()
    assert first["inserted"] is True
    assert client.get(f"/api/pg/runs/{first['id']}").json()["model_version"] == "20261218T110316Z"
    assert client.get("/api/pg/runs").json()[0]["model_version"] == "20261218T110316Z"
    assert client.post(f"/api/pg/runs/{run_id}").json()["inserted"] is False
    assert client.get(f"/api/pg/runs/{first['id']}").json()["model_version"] == "20261218T110316Z"
    assert fake_result()  # stesso helper dei test db
