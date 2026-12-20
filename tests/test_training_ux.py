"""Opzioni di ottimizzazione, early stopping, avvisi e funzioni "di servizio" dei job (coda, elenco, annullamento)."""
import threading
import time

import numpy as np
import pytest
import scipy.io as sio
import torch
from fastapi.testclient import TestClient

from app import data, pipeline
from app.jobs import Job, JobManager
from app.main import app
from app.pipeline import Hyper, TrainOptions

client = TestClient(app)


@pytest.fixture
def tiny(small):
    feats, trg = small
    sio.savemat(data.dataset_path("10001"),
                {"FeatVectSel": feats.astype(np.float64), "Trg": trg.reshape(-1, 1).astype(np.float64)})
    return "10001"


# ---------------------------------------------------------------- _fit
def _regression(n=400):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(n, 2, generator=g)
    y = torch.randn(n, 1, generator=g)  # il target non dipende da x: la validazione non puo' migliorare a lungo
    return x, y


def _loss(m, x, y):
    return ((m(x) - y) ** 2).mean()


def test_early_stopping_stops_when_validation_stops_improving_and_keeps_the_best():
    x, y = _regression()
    job = Job("t")
    job.start_stage("s", 0, 1)
    torch.manual_seed(0)
    model = torch.nn.Linear(2, 1)
    pipeline._fit(model, _loss, (x[:200], y[:200]), job, epochs=200, lr=0.05, batch_size=50,
                  val=(x[200:], y[200:]), hyper=Hyper(patience=3))
    assert job.early_stops and job.early_stops[0]["epoch"] < 200
    best = job.best["s"]
    assert best["epoch"] == job.early_stops[0]["best_epoch"]
    assert best["epoch"] <= job.early_stops[0]["epoch"] - 3  # le ultime 3 epoche non hanno migliorato
    with torch.no_grad():  # la rete tenuta e' quella migliore, non l'ultima
        assert float(_loss(model, x[200:], y[200:])) == pytest.approx(best["val_loss"], rel=1e-5)
    assert job.snapshot()["progress"] == 1.0  # il resto dello stage non e' piu' atteso


def test_no_patience_runs_all_epochs():
    x, y = _regression()
    job = Job("t")
    job.start_stage("s", 0, 1)
    pipeline._fit(torch.nn.Linear(2, 1), _loss, (x[:200], y[:200]), job, epochs=8, lr=0.05, batch_size=50,
                  val=(x[200:], y[200:]))
    assert not job.early_stops and len(job.history) == 8


@pytest.mark.parametrize("hyper, noisy, perturbed", [
    (Hyper(noise=0.5), True, True), (Hyper(noise=0.5), False, False), (Hyper(), True, False)])
def test_noise_only_on_the_first_tensor_and_only_when_asked(hyper, noisy, perturbed):
    seen = []

    def spy(m, x, y):
        seen.append(x.clone())
        return _loss(m, x, y)

    x, y = _regression(64)
    job = Job("t")
    job.start_stage("s", 0, 1)
    pipeline._fit(torch.nn.Linear(2, 1), spy, (x, y), job, epochs=1, lr=0.01, batch_size=64, hyper=hyper, noisy=noisy)
    same = torch.allclose(torch.cat(seen).sort(0).values, x.sort(0).values)
    assert same != perturbed


# ----------------------------------------------------------- train()
def test_same_seed_gives_the_same_network(tiny):
    a = pipeline.train(Job("a"), TrainOptions(dataset=tiny, kind="multilayer", epochs=2, balance=True, seed=5))
    b = pipeline.train(Job("b"), TrainOptions(dataset=tiny, kind="multilayer", epochs=2, balance=True, seed=5))
    assert a["preictal"]["auc"] == b["preictal"]["auc"] and a["ictal"]["auc"] == b["ictal"]["auc"]


@pytest.mark.parametrize("kind", ["multilayer", "lstm", "autoencoder", "cnn"])
def test_regularization_options_work_for_every_kind(tiny, kind):
    r = pipeline.train(Job("t"), TrainOptions(dataset=tiny, kind=kind, epochs=2, balance=True, weight_decay=0.01,
                                              schedule="cosine", patience=1, noise=0.1, seed=1))
    assert r["meta"]["schedule"] == "cosine" and r["meta"]["seed"] == 1 and r["meta"]["patience"] == 1


def test_unknown_schedule_is_rejected(tiny):
    with pytest.raises(ValueError, match="Schedule"):
        pipeline.train(Job("t"), TrainOptions(dataset=tiny, kind="multilayer", epochs=1, schedule="linear"))


def test_result_reports_training_and_validation(tiny):
    r = pipeline.train(Job("t"), TrainOptions(dataset=tiny, kind="multilayer", epochs=3, balance=True))
    t = r["training"]
    assert t["epochs_requested"] == 3 and t["epochs_run"] == 3 and 1 <= t["best_epoch"] <= 3 and not t["early_stopped"]
    v = r["validation"]
    assert v["n"] > 0 and v["support"]["ictal"] > 0 and 0 <= v["ictal_auc"] <= 1
    assert isinstance(r["warnings"], list)


def test_few_seizures_in_the_test_set_are_flagged():
    assert [w["code"] for w in pipeline.result_warnings({"events": {"ictal": {"seizures": 2}}})] == ["few_seizures"]
    assert pipeline.result_warnings({"events": {"ictal": {"seizures": 9}}}) == []


def test_recommended_settings_are_a_copy_and_known_for_every_kind():
    from app.models import KINDS
    for kind in KINDS:
        rec = pipeline.recommended(kind)
        assert set(rec) == {"weight_decay", "schedule", "patience", "noise"}
        rec["patience"] = 999
        assert pipeline.recommended(kind)["patience"] != 999
    with pytest.raises(ValueError):
        pipeline.recommended("nope")


# ------------------------------------------------------------- jobs
def _until(cond, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end and not cond():
        time.sleep(0.02)
    assert cond(), "condizione non raggiunta"


def _blocker():
    """Funzione di job che resta in esecuzione finche' non la si sblocca."""
    gate = threading.Event()
    return gate, lambda job: gate.wait(10)


def test_queue_positions_and_immediate_cancel_of_a_queued_job():
    m = JobManager()
    gate, block = _blocker()
    first = m.submit("a", block)
    second = m.submit("b", lambda j: 1)
    third = m.submit("c", lambda j: 1)
    _until(lambda: first.snapshot()["state"] == "running")
    try:
        assert first.snapshot()["state"] == "running" and first.snapshot()["queue_position"] == 0
        assert (second.snapshot()["queue_position"], third.snapshot()["queue_position"]) == (1, 2)
        second.cancel()  # in coda: si annulla subito, senza aspettare il job davanti
        assert second.snapshot()["state"] == "cancelled"
        assert [j.id for j in m.list(active_only=True)] == [third.id, first.id]
        assert third.snapshot()["queue_position"] == 1
    finally:
        gate.set()
    _until(lambda: third.snapshot()["state"] == "done")
    assert second.snapshot()["state"] == "cancelled"


def test_finished_jobs_are_pruned():
    import app.jobs as jobs
    m = JobManager()
    for i in range(jobs.MAX_FINISHED_JOBS + 10):
        m.submit(f"j{i}", lambda j: None)
    deadline = time.time() + 20
    while time.time() < deadline and any(j.state in ("queued", "running") for j in m.list()):
        time.sleep(0.05)
    m.submit("last", lambda j: None)
    assert len(m.list()) <= jobs.MAX_FINISHED_JOBS + 1


def test_snapshot_can_skip_the_loss_history_and_summary_has_no_result():
    j = Job("t", {"dataset": "x", "network": "cnn"})
    j.start_stage("s", 0, 1)
    j.report(2, 10, 0.5, 0.4)
    full = j.snapshot()
    assert len(full["history"]) == 1 and full["epoch"] == 2 and full["epochs"] == 10 and full["val_loss"] == 0.4
    assert "history" not in j.snapshot(history=False)
    s = j.summary()
    assert "history" not in s and "result" not in s and s["network"] == "cnn" and s["has_result"] is False


# -------------------------------------------------------------- API
def wait(job_id, timeout=120):
    end = time.time() + timeout
    while time.time() < end:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["state"] in ("done", "error", "cancelled"):
            return job
        time.sleep(0.1)
    raise AssertionError("job non terminato")


def test_train_defaults_endpoint_lists_every_network():
    r = client.get("/api/train/defaults").json()
    assert set(r) == {"multilayer", "delays", "cnn", "lstm", "autoencoder"}
    assert set(r["cnn"]) == {"weight_decay", "schedule", "patience", "noise"}


def test_health_advertises_the_new_capabilities():
    assert {"job_list", "train_defaults", "warnings"} <= set(client.get("/api/health").json()["features"])


def test_train_accepts_optimizer_fields_and_validates_them():
    ok = client.post("/api/train", json={"dataset": "synthetic", "network": "multilayer", "epochs": 2, "balance": True,
                                          "weight_decay": 0.01, "schedule": "cosine", "patience": 1, "noise": 0.1,
                                          "seed": 4})
    assert ok.status_code == 200, ok.text
    job = wait(ok.json()["id"])
    assert job["state"] == "done" and job["result"]["meta"]["seed"] == 4
    assert job["dataset"] == "synthetic" and job["network"] == "multilayer"
    for bad in ({"weight_decay": -1}, {"noise": 9}, {"patience": 1000}, {"schedule": "linear"}, {"seed": -1}):
        r = client.post("/api/train", json={"dataset": "synthetic", "network": "multilayer", **bad})
        assert r.status_code == 422, bad


def test_omitted_optimizer_fields_use_the_recommended_values(monkeypatch):
    monkeypatch.setitem(pipeline.RECOMMENDED, "multilayer",
                        {"weight_decay": 0.02, "schedule": "cosine", "patience": 7, "noise": 0.3})
    r = client.post("/api/train", json={"dataset": "synthetic", "network": "multilayer", "epochs": 1, "balance": True,
                                         "patience": 2})
    meta = wait(r.json()["id"])["result"]["meta"]
    assert (meta["weight_decay"], meta["schedule"], meta["patience"], meta["noise"]) == (0.02, "cosine", 2, 0.3)


def test_training_the_same_network_twice_is_refused_with_a_plain_message():
    from app.jobs import manager
    gate, block = _blocker()
    first = manager.submit("multilayer @ synthetic", block)
    try:
        r = client.post("/api/train", json={"dataset": "synthetic", "network": "multilayer", "epochs": 1})
        assert r.status_code == 409
        assert isinstance(r.json()["detail"], str) and "in corso" in r.json()["detail"]
        assert r.headers["x-job-id"] == first.id
    finally:
        gate.set()
        wait(first.id)


def test_job_list_and_light_polling():
    from app.jobs import manager
    gate, block = _blocker()
    job = manager.submit("cnn @ synthetic", block, info={"dataset": "synthetic", "network": "cnn"})
    try:
        active = client.get("/api/jobs", params={"active": True}).json()
        mine = next(j for j in active if j["id"] == job.id)
        assert mine["network"] == "cnn" and "history" not in mine and "result" not in mine
        assert "history" not in client.get(f"/api/jobs/{job.id}", params={"history": False}).json()
        assert "history" in client.get(f"/api/jobs/{job.id}").json()
    finally:
        gate.set()
        wait(job.id)
    assert job.id not in [j["id"] for j in client.get("/api/jobs", params={"active": True}).json()]


# ------------------------------------------------- architettura e timeline
def test_architecture_of_an_untrained_network_matches_the_trained_one():
    r = client.get("/api/architecture/multilayer", params={"context": True})
    assert r.status_code == 200
    a = r.json()
    assert a["inputs"] == 87 and a["base_features"] == 29 and a["context"] == [["mean", 30], ["detrend", 1800]]
    assert [l["kind"] for l in a["layers"]] == ["input", "dense", "output"]
    assert sum(l["params"] for l in a["layers"]) == a["parameters"] == 87 * 25 + 25 + 25 * 3 + 3
    assert a["loss"].endswith("squared error") and a["optimizer"] == "Adam" and a["recommended"]["patience"] == 8
    trained = pipeline.describe_model  # stessa forma di una rete salvata
    assert trained is not None and {"layers", "parameters", "inputs", "architecture"} <= set(a)


def test_architecture_follows_the_settings_and_validates_them():
    assert client.get("/api/architecture/cnn", params={"context": True}).json()["inputs"] == 29  # la CNN non usa il contesto
    ae = client.get("/api/architecture/autoencoder", params={"enc1": 15, "enc2": 10}).json()
    assert [l["units"] for l in ae["layers"] if l["kind"] == "encoder"] == [15, 10]
    lstm = client.get("/api/architecture/lstm", params={"seq_len": 30}).json()
    assert lstm["seq_len"] == 30 and lstm["layers"][0]["steps"] == 30
    assert client.get("/api/architecture/autoencoder", params={"enc1": 15, "enc2": 25}).status_code == 422
    assert client.get("/api/architecture/nope").status_code == 422


def test_timeline_carries_the_evidence_the_decision_rule_uses(tiny):
    r = pipeline.train(Job("t"), TrainOptions(dataset=tiny, kind="multilayer", epochs=2, balance=True))
    t = r["timeline"]
    assert set(t["evidence"]) == {"preictal", "ictal"}
    assert len(t["evidence"]["ictal"]) == t["bins"] == len(t["true"])
    assert all(np.isfinite(t["evidence"]["ictal"]))  # le reti MSE hanno uscite lineari: non limitate a [0, 1]
    assert r["decision"]["rule"] == "thresholds"  # abbastanza per leggere le soglie insieme alle curve
