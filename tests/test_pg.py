"""API /api/pg.

I test che parlano con PostgreSQL girano solo se ``EPILESSIA_PG_TEST_URL`` punta a un database
USA E GETTA (le tabelle ``pg_*`` vengono svuotate a ogni test), p.es. quello di docker-compose.
"""
import os

import pytest
import scipy.io as sio
from fastapi.testclient import TestClient

from app import config, db, pgdb
from app.main import app

client = TestClient(app)
PG_TEST_URL = os.environ.get("EPILESSIA_PG_TEST_URL")


def fake_result():
    return {"preictal": {"sensitivity": 0.5, "specificity": 0.9, "auc": 0.7},
            "ictal": {"sensitivity": None, "specificity": 1.0},
            "timeline": {"bins": 2, "true": [0, 1], "pred": [0, 2]}}


def local_run(**kw):
    args = dict(action="train", dataset="synthetic", network="cnn", balance=True,
                specification="none", classification="point", result=fake_result(), epochs=5,
                history=[{"epoch": 1, "train_loss": float("nan"), "val_loss": None}])
    args.update(kw)
    return db.save_run(**args)


# ------------------------------------------------- senza PostgreSQL
def test_unreachable_postgres_gives_503(monkeypatch):
    monkeypatch.setattr(config, "PG_URL", "postgresql://x:x@127.0.0.1:1/none")
    r = client.get("/api/pg/runs")
    assert r.status_code == 503 and "PostgreSQL" in r.json()["detail"]


def test_unknown_local_items_are_404_or_400():
    assert client.post("/api/pg/runs/12345").status_code == 404
    assert client.post("/api/pg/models/99001/cnn").status_code == 404
    assert client.post("/api/pg/models/99001/nope").status_code == 400
    assert client.post("/api/pg/datasets/99001").status_code == 404
    assert client.post("/api/pg/datasets/synthetic").status_code == 400
    assert client.post("/api/pg/datasets/bad id").status_code == 400


# ------------------------------------------------- con PostgreSQL
pg = pytest.mark.skipif(not PG_TEST_URL, reason="EPILESSIA_PG_TEST_URL non impostata")


@pytest.fixture
def pg_db(monkeypatch):
    monkeypatch.setattr(config, "PG_URL", PG_TEST_URL)
    with pgdb.connect() as conn:
        conn.execute("TRUNCATE pg_runs, pg_models, pg_datasets RESTART IDENTITY")
    yield


@pg
def test_health(pg_db):
    r = client.get("/api/pg/health")
    assert r.status_code == 200 and r.json()["ok"] is True


@pg
def test_run_roundtrip_is_idempotent_and_cleans_nan(pg_db):
    local_id = local_run()
    first = client.post(f"/api/pg/runs/{local_id}").json()
    again = client.post(f"/api/pg/runs/{local_id}").json()
    assert first["inserted"] is True and again["inserted"] is False and first["id"] == again["id"]

    run = client.get(f"/api/pg/runs/{first['id']}").json()
    assert run["source_run_id"] == local_id and run["balance"] is True
    assert run["result"]["timeline"]["pred"] == [0, 2]
    assert run["history"][0]["train_loss"] is None  # NaN -> null
    assert run["pre_sensitivity"] == 0.5 and run["ict_sensitivity"] is None

    listed = client.get("/api/pg/runs", params={"dataset": "synthetic"}).json()
    assert [r["id"] for r in listed] == [first["id"]] and "result" not in listed[0]
    assert client.delete(f"/api/pg/runs/{first['id']}").status_code == 200
    assert client.get(f"/api/pg/runs/{first['id']}").status_code == 404
    assert client.delete(f"/api/pg/runs/{first['id']}").status_code == 404


@pg
def test_dataset_is_stored_and_downloaded_byte_identical(pg_db, mat_file):
    config.DATA_DIR.joinpath("99001.mat").write_bytes(mat_file.read_bytes())
    saved = client.post("/api/pg/datasets/99001").json()
    assert saved["size_bytes"] == mat_file.stat().st_size
    assert client.get("/api/pg/datasets").json()[0]["id"] == "99001"
    assert client.get("/api/pg/datasets/99001").content == mat_file.read_bytes()
    assert client.delete("/api/pg/datasets/99001").status_code == 200
    assert client.get("/api/pg/datasets/99001").status_code == 404


@pg
def test_model_is_stored_and_downloaded_byte_identical(pg_db):
    r = client.post("/api/train", json={"dataset": "synthetic", "network": "multilayer", "epochs": 1})
    assert r.status_code == 200
    import time
    while client.get(f"/api/jobs/{r.json()['id']}").json()["state"] not in ("done", "error"):
        time.sleep(0.2)
    # il dataset sintetico non si salva su PostgreSQL via API: copiamo la rete su un id numerico
    src = config.MODELS_DIR / "synthetic" / "multilayer.pt"
    dst = config.MODELS_DIR / "99001" / "multilayer.pt"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(src.read_bytes())

    saved = client.post("/api/pg/models/99001/multilayer").json()
    assert saved["size_bytes"] == dst.stat().st_size
    listed = client.get("/api/pg/models", params={"dataset": "99001"}).json()
    assert listed[0]["meta"]["kind"] == "multilayer"
    assert client.get("/api/pg/models/99001/multilayer").content == dst.read_bytes()
    assert client.delete("/api/pg/models/99001/multilayer").status_code == 200


@pg
def test_sync_copies_everything_and_is_repeatable(pg_db, mat_file):
    local_run()
    local_run(action="test", history=None)
    config.DATA_DIR.joinpath("99001.mat").write_bytes(mat_file.read_bytes())
    folder = config.MODELS_DIR / "99001"
    folder.mkdir()

    r = client.post("/api/pg/sync").json()
    assert r["runs"] == {"inserted": 2, "existing": 0}
    assert [d["id"] for d in r["datasets"]] == ["99001"] and r["models"] == []

    r = client.post("/api/pg/sync").json()
    assert r["runs"] == {"inserted": 0, "existing": 2}
    assert len(client.get("/api/pg/runs").json()) == 2
