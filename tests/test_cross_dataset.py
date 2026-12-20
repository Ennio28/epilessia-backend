"""Rete addestrata su un dataset e provata su un altro (``model_dataset`` in ``POST /api/test``)."""
import numpy as np
import pytest
import scipy.io as sio
from fastapi.testclient import TestClient

from app import config, data, db, pipeline
from app.jobs import Job
from app.main import app
from app.pipeline import TrainOptions

client = TestClient(app)


def write_patient(pid: str, feats: np.ndarray, trg: np.ndarray) -> None:
    sio.savemat(config.DATA_DIR / f"{pid}.mat",
                {"FeatVectSel": feats.astype(np.float64), "Trg": trg.reshape(-1, 1).astype(np.float64)})


@pytest.fixture
def two(small):
    feats, trg = small
    other_feats, other_trg = data.make_synthetic(seed=11, n_seizures=5)
    write_patient("10001", feats, trg)
    write_patient("10002", other_feats * 100.0, other_trg)  # scala molto diversa
    return "10001", "10002"


@pytest.fixture
def trained(two):
    a, _ = two
    pipeline.train(Job("t"), TrainOptions(dataset=a, kind="multilayer", epochs=1, balance=True))
    return a


def test_foreign_split_uses_the_whole_recording():
    s = data.foreign_split("synthetic", "other")
    assert s.test == slice(0, len(s.y)) and len(s.fit_idx) == 0 and s.val == slice(0, 0)
    assert len(s.y) == len(data.load_dataset("synthetic")[1])  # niente scartato in coda


def test_cross_dataset_test_runs_on_the_full_other_recording_and_says_so(two, trained):
    _, b = two
    r = client.post("/api/test", json={"dataset": b, "network": "multilayer", "model_dataset": trained})
    assert r.status_code == 200, r.text
    res = r.json()
    assert res["cross_dataset"] == {"model_dataset": trained, "test_dataset": b, "scope": "full_recording"}
    assert res["n_test"] == len(data.load_dataset(b)[1])
    assert res["meta"]["dataset"] == trained  # le impostazioni sono quelle della rete originale


def test_cross_run_is_recorded_under_the_tested_dataset_with_its_origin(two, trained):
    _, b = two
    run_id = client.post("/api/test", json={"dataset": b, "network": "multilayer", "model_dataset": trained}).json()["run_id"]
    run = client.get(f"/api/runs/{run_id}").json()
    assert run["dataset"] == b and run["model_dataset"] == trained and run["action"] == "test"
    listed = {r["id"]: r for r in client.get("/api/runs", params={"dataset": b}).json()}
    assert listed[run_id]["model_dataset"] == trained
    # un test normale non ha model_dataset
    own = client.post("/api/test", json={"dataset": trained, "network": "multilayer"}).json()["run_id"]
    assert client.get(f"/api/runs/{own}").json()["model_dataset"] is None


def test_cross_test_does_not_replace_the_last_test_of_the_original_network(two, trained):
    _, b = two
    client.post("/api/test", json={"dataset": b, "network": "multilayer", "model_dataset": trained})
    saved = client.get("/api/saved", params={"dataset": trained}).json()
    net = next(n for n in saved if n["network"] == "multilayer")
    assert net["test_run"] is None  # il run e' del dataset di destinazione


def test_same_dataset_as_model_is_the_normal_test(two, trained):
    res = client.post("/api/test", json={"dataset": trained, "network": "multilayer", "model_dataset": trained}).json()
    assert "cross_dataset" not in res


def test_cross_test_errors_are_plain(two, trained):
    _, b = two
    nothing = client.post("/api/test", json={"dataset": b, "network": "multilayer", "model_dataset": "10002"})
    assert nothing.status_code == 404  # 10002 == b: e' un test normale e su b non c'e' nessuna rete
    assert client.post("/api/test", json={"dataset": b, "network": "multilayer", "model_dataset": "nope"}).status_code == 404
    assert client.post("/api/test", json={"dataset": b, "network": "multilayer", "model_dataset": "../x"}).status_code == 400
    assert client.post("/api/test", json={"dataset": b, "network": "cnn", "model_dataset": trained}).status_code == 404


def test_single_patient_network_cannot_be_tested_on_the_combined_dataset(two, trained):
    r = client.post("/api/test", json={"dataset": data.COMBINED_ID, "network": "multilayer", "model_dataset": trained})
    assert r.status_code == 422 and "combinato" in r.json()["detail"]


def test_network_trained_on_the_combined_dataset_can_be_tested_on_a_patient(two):
    pipeline.train(Job("t"), TrainOptions(dataset=data.COMBINED_ID, kind="multilayer", epochs=1, balance=True))
    a, _ = two
    r = client.post("/api/test", json={"dataset": a, "network": "multilayer", "model_dataset": data.COMBINED_ID})
    assert r.status_code == 200, r.text
    assert r.json()["cross_dataset"]["model_dataset"] == data.COMBINED_ID


def test_old_databases_get_the_new_column():
    import sqlite3
    config.DB_PATH.unlink(missing_ok=True)
    con = sqlite3.connect(config.DB_PATH)
    con.execute("CREATE TABLE runs (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, action TEXT NOT NULL, "
                "dataset TEXT NOT NULL, network TEXT NOT NULL, balance INTEGER NOT NULL, specification TEXT NOT NULL, "
                "classification TEXT NOT NULL, epochs INTEGER, enc1 INTEGER, enc2 INTEGER, duration_s REAL, "
                "pre_sensitivity REAL, pre_specificity REAL, ict_sensitivity REAL, ict_specificity REAL, "
                "result TEXT NOT NULL, history TEXT)")
    con.commit()
    con.close()
    assert db.list_runs() == []  # la migrazione aggiunge pre_auc, ict_auc, model_version e model_dataset
    with db.connect() as conn:
        assert "model_dataset" in {r["name"] for r in conn.execute("PRAGMA table_info(runs)")}
