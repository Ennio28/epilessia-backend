import io
import time

import pytest
import scipy.io as sio
from fastapi.testclient import TestClient

from app import config, db, pipeline
from app.main import app

client = TestClient(app)


def wait_for(job_id, timeout=120):
    end = time.time() + timeout
    while time.time() < end:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["state"] in ("done", "error", "cancelled"):
            return job
        time.sleep(0.2)
    raise AssertionError("training non terminato")


def train(**over):
    body = {"dataset": "synthetic", "network": "multilayer", "epochs": 1, "balance": True, **over}
    r = client.post("/api/train", json=body)
    assert r.status_code == 200, r.text
    return wait_for(r.json()["id"])


# ---------------------------------------------------------------- dataset
def test_health():
    r = client.get("/api/health")
    assert r.status_code == 200 and "cnn" in r.json()["networks"]


def test_lists_synthetic_dataset_with_stats():
    ds = {d["id"]: d for d in client.get("/api/datasets").json()}
    assert ds["synthetic"]["seizures"] == 14
    assert ds["synthetic"]["class_counts"]["preictal"] == 14 * 900


def test_upload_valid_mat_then_list_it(mat_file):
    with open(mat_file, "rb") as f:
        r = client.post("/api/datasets", files={"file": ("99001.mat", f, "application/octet-stream")})
    assert r.status_code == 200, r.text
    assert r.json()["id"] == "99001" and r.json()["seizures"] == 4
    assert "99001" in {d["id"] for d in client.get("/api/datasets").json()}


@pytest.mark.parametrize("filename", ["../evil.mat", "notes.txt", "synthetic.mat", "a b.mat"])
def test_upload_rejects_bad_filenames(filename):
    r = client.post("/api/datasets", files={"file": (filename, io.BytesIO(b"x"), "application/octet-stream")})
    assert r.status_code in (400, 422)  # 422 se e' il parser multipart a scartare il nome
    assert list(config.DATA_DIR.iterdir()) == []  # in ogni caso non viene scritto nulla


def test_upload_rejects_invalid_content_and_leaves_no_files():
    buf = io.BytesIO()
    sio.savemat(buf, {"Foo": [1, 2, 3]})
    r = client.post("/api/datasets", files={"file": ("12345.mat", buf.getvalue(), "application/octet-stream")})
    assert r.status_code == 422 and "FeatVectSel" in r.json()["detail"]
    assert list(config.DATA_DIR.iterdir()) == []


def test_unknown_or_malformed_dataset_ids():
    assert client.get("/api/models", params={"dataset": "nope"}).status_code == 404
    assert client.get("/api/models", params={"dataset": "../x"}).status_code == 400


# --------------------------------------------------------- train / test / db
def test_train_job_completes_and_is_saved_in_database():
    job = train()
    assert job["state"] == "done" and job["progress"] == 1.0
    run_id = job["result"]["run_id"]
    assert run_id is not None

    run = client.get(f"/api/runs/{run_id}").json()
    assert run["action"] == "train" and run["network"] == "multilayer" and run["dataset"] == "synthetic"
    assert run["result"]["timeline"]["bins"] > 0
    assert len(run["history"]) == 1 and run["duration_s"] > 0


def test_test_endpoint_requires_a_saved_network_then_works_and_is_recorded():
    body = {"dataset": "synthetic", "network": "multilayer"}
    assert client.post("/api/test", json=body).status_code == 404

    train()
    r = client.post("/api/test", json={**body, "classification": "group"})
    assert r.status_code == 200
    assert r.json()["group"] is True and "alarms" in r.json()

    runs = client.get("/api/runs").json()
    assert [x["action"] for x in runs] == ["test", "train"]
    assert runs[0]["classification"] == "group"


def test_test_run_records_how_the_network_was_trained_not_the_request_flag():
    train(balance=True)
    assert client.post("/api/test", json={"dataset": "synthetic", "network": "multilayer", "balance": False}).status_code == 200
    assert client.get("/api/runs").json()[0]["balance"] is True


def test_models_endpoint_reports_saved_networks():
    assert client.get("/api/models", params={"dataset": "synthetic"}).json()["multilayer"] is None
    train()
    assert client.get("/api/models", params={"dataset": "synthetic"}).json()["multilayer"]["epochs"] == 1


def test_train_validation_errors():
    base = {"dataset": "synthetic", "network": "multilayer"}
    assert client.post("/api/train", json={**base, "network": "resnet"}).status_code == 422
    assert client.post("/api/train", json={**base, "epochs": 0}).status_code == 422
    assert client.post("/api/train", json={**base, "epochs": 100000}).status_code == 422
    assert client.post("/api/train", json={**base, "specification": "x"}).status_code == 422
    assert client.post("/api/train", json={**base, "dataset": "nope"}).status_code == 404
    r = client.post("/api/train", json={**base, "network": "autoencoder", "enc1": 15, "enc2": 25})
    assert r.status_code == 422 and "cannot be lower" in r.json()["detail"]


def test_failed_job_reports_error_instead_of_crashing_the_server(monkeypatch):
    def boom(job, opts):
        raise RuntimeError("esplosa")

    monkeypatch.setattr(pipeline, "train", boom)
    job = train()
    assert job["state"] == "error" and "esplosa" in job["error"]
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/runs").json() == []  # un training fallito non entra nello storico


def test_database_failure_does_not_lose_the_result(monkeypatch):
    def broken(**kw):
        raise OSError("disco pieno")

    monkeypatch.setattr(db, "save_run", broken)
    job = train()
    assert job["state"] == "done" and job["result"]["run_id"] is None


def test_unknown_job():
    assert client.get("/api/jobs/doesnotexist").status_code == 404
    assert client.post("/api/jobs/doesnotexist/cancel").status_code == 404


# -------------------------------------------------------------------- runs
def test_runs_filter_get_delete_and_clear():
    train()
    train(network="lstm")
    runs = client.get("/api/runs").json()
    assert len(runs) == 2 and "result" not in runs[0]
    assert client.get("/api/runs", params={"dataset": "other"}).json() == []
    assert client.get("/api/runs", params={"limit": 1}).json()[0]["id"] == runs[0]["id"]

    rid = runs[1]["id"]
    assert client.delete(f"/api/runs/{rid}").json() == {"deleted": rid}
    assert client.delete(f"/api/runs/{rid}").status_code == 404
    assert client.get(f"/api/runs/{rid}").status_code == 404
    assert client.delete("/api/runs").json() == {"deleted": 1}
    assert client.get("/api/runs").json() == []


def test_run_id_must_be_an_integer():
    assert client.get("/api/runs/abc").status_code == 422


def test_train_options_for_context_and_calibration_are_accepted_and_recorded():
    job = train(context=False, calibrate=False)
    assert job["state"] == "done"
    meta = job["result"]["meta"]
    assert meta["context"] == [] and meta["calibrated"] is False
    run = client.get(f"/api/runs/{job['result']['run_id']}").json()
    assert run["pre_auc"] is not None  # l'AUC e' una colonna dell'elenco storico


def test_old_database_without_auc_columns_is_migrated(tmp_path, monkeypatch):
    import sqlite3

    old = tmp_path / "old.db"
    conn = sqlite3.connect(old)
    conn.executescript(
        """CREATE TABLE runs (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL,
           action TEXT NOT NULL, dataset TEXT NOT NULL, network TEXT NOT NULL, balance INTEGER NOT NULL,
           specification TEXT NOT NULL, classification TEXT NOT NULL, epochs INTEGER, enc1 INTEGER,
           enc2 INTEGER, duration_s REAL, pre_sensitivity REAL, pre_specificity REAL,
           ict_sensitivity REAL, ict_specificity REAL, result TEXT NOT NULL, history TEXT);
           INSERT INTO runs (created_at, action, dataset, network, balance, specification,
           classification, result) VALUES ('2026-01-01', 'train', 'x', 'cnn', 0, 'none', 'point', '{}');""")
    conn.commit()
    conn.close()
    monkeypatch.setattr(config, "DB_PATH", old)
    runs = client.get("/api/runs").json()
    assert runs[0]["pre_auc"] is None and runs[0]["network"] == "cnn"
    train()  # e si possono salvare nuove esecuzioni
    assert len(client.get("/api/runs").json()) == 2
