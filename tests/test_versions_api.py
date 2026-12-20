"""API delle versioni delle reti salvate: /api/saved, PATCH/DELETE per versione, /api/test con version."""
import shutil
import time

import torch

from app import config, db, pipeline, versions
from app.jobs import manager
from app.models import KINDS, build_model

from .test_saved import client, train


def saved(**params):
    return client.get("/api/saved", params=params).json()


def two_trainings():
    first, second = train(), train(epochs=2)
    assert first["state"] == second["state"] == "done"
    return first["result"], second["result"]


def test_health_advertises_features():
    h = client.get("/api/health").json()
    assert h["ok"] is True and {"model_versions", "layers"} <= set(h["features"])


def test_retraining_archives_the_previous_version_and_lists_both():
    first, second = two_trainings()
    old, new = first["meta"]["version"], second["meta"]["version"]
    assert old != new and versions.valid_version(old) and versions.valid_version(new)

    # senza `versions`: una sola voce, la corrente, come prima
    [cur] = saved()
    assert (cur["version"], cur["current"]) == (new, True) and cur["label"] is None and cur["notes"] is None
    assert cur["train_run"]["id"] == second["run_id"] and cur["meta"]["version"] == new
    assert saved(versions="current") == [cur] and saved(dataset="synthetic") == [cur]

    both = saved(versions="all")
    assert [(s["version"], s["current"]) for s in both] == [(new, True), (old, False)]
    assert both[0] == cur
    assert both[1]["train_run"]["id"] == first["run_id"] and both[1]["meta"]["epochs"] == 1
    assert both[0]["parameters"] == both[1]["parameters"] == 87 * 25 + 25 + 25 * 3 + 3
    assert (config.MODELS_DIR / "synthetic" / ".versions" / "multilayer" / f"{old}.pt").is_file()
    assert saved(dataset="synthetic", versions="all") == both
    assert client.get("/api/saved", params={"versions": "tutte"}).status_code == 422


def test_runs_record_the_version_used_and_tests_on_archived_versions_stay_with_them():
    first, second = two_trainings()
    old, new = first["meta"]["version"], second["meta"]["version"]
    runs = {r["id"]: r for r in client.get("/api/runs").json()}
    assert runs[first["run_id"]]["model_version"] == old and runs[second["run_id"]]["model_version"] == new

    r = client.post("/api/test", json={"dataset": "synthetic", "network": "multilayer", "version": old})
    assert r.status_code == 200 and r.json()["meta"]["version"] == old
    assert client.get(f"/api/runs/{r.json()['run_id']}").json()["model_version"] == old
    cur, arch = saved(versions="all")
    assert cur["test_run"] is None and arch["test_run"]["id"] == r.json()["run_id"]
    assert saved()[0]["test_run"] is None  # il test della versione vecchia non e' della corrente

    r2 = client.post("/api/test", json={"dataset": "synthetic", "network": "multilayer"}).json()
    assert r2["meta"]["version"] == new
    assert saved()[0]["test_run"]["id"] == r2["run_id"]
    assert saved(versions="all")[1]["test_run"]["id"] == r.json()["run_id"]


def test_test_with_invalid_or_unknown_version():
    train()
    body = {"dataset": "synthetic", "network": "multilayer"}
    assert client.post("/api/test", json={**body, "version": "../x"}).status_code == 400
    assert client.post("/api/test", json={**body, "version": "latest"}).status_code == 400
    r = client.post("/api/test", json={**body, "version": "20200101T000000Z"})
    assert r.status_code == 404
    assert r.json()["detail"] == "Nessuna versione '20200101T000000Z' della rete 'multilayer' per il dataset 'synthetic'"
    assert client.post("/api/test", json={**body, "network": "cnn", "version": "20200101T000000Z"}).status_code == 404
    assert client.post("/api/test", json={**body, "version": None}).status_code == 200


def test_patch_label_and_notes():
    first, second = two_trainings()
    old = first["meta"]["version"]
    url = f"/api/models/synthetic/multilayer/{old}"
    r = client.patch(url, json={"label": "  baseline  ", "notes": "1 epoca"})
    assert r.status_code == 200
    body = r.json()
    assert (body["version"], body["current"], body["label"], body["notes"]) == (old, False, "baseline", "1 epoca")
    assert body["train_run"]["id"] == first["run_id"] and body["layers"]
    assert saved(versions="all")[1]["label"] == "baseline"
    assert saved()[0]["label"] is None

    # solo i campi presenti cambiano; "" e null cancellano
    assert client.patch(url, json={"notes": ""}).json()["label"] == "baseline"
    assert client.patch(url, json={"notes": ""}).json()["notes"] is None
    assert client.patch(url, json={"label": None}).json()["label"] is None
    assert client.patch(url, json={}).status_code == 200

    # l'etichetta sopravvive all'archiviazione
    cur = second["meta"]["version"]
    client.patch(f"/api/models/synthetic/multilayer/{cur}", json={"label": "buona"})
    train(epochs=1)
    labels = {s["version"]: s["label"] for s in saved(versions="all")}
    assert labels[cur] == "buona" and len(labels) == 3

    assert client.patch(url, json={"label": "x" * 81}).status_code == 422
    assert client.patch(url, json={"notes": "x" * 2001}).status_code == 422
    assert client.patch(url, json={"colore": "rosso"}).status_code == 422
    assert client.patch("/api/models/synthetic/multilayer/20200101T000000Z", json={"label": "a"}).status_code == 404
    assert client.patch("/api/models/synthetic/cnn/" + old, json={"label": "a"}).status_code == 404
    assert client.patch("/api/models/synthetic/multilayer/nope", json={"label": "a"}).status_code == 400
    assert client.patch(f"/api/models/a.b/multilayer/{old}", json={"label": "a"}).status_code == 400
    assert client.patch(f"/api/models/synthetic/resnet/{old}", json={"label": "a"}).status_code == 422


def test_delete_version_and_promotion_of_the_current():
    found = [train(epochs=1)["result"]["meta"]["version"] for _ in range(3)]
    v1, v2, v3 = sorted(found, key=versions.version_key)
    base = "/api/models/synthetic/multilayer"
    assert saved(versions="all")[0]["version"] == v3

    r = client.delete(f"{base}/{v1}")  # archiviata
    assert r.json() == {"deleted": f"synthetic/multilayer/{v1}", "promoted": None}
    assert [s["version"] for s in saved(versions="all")] == [v3, v2]

    r = client.delete(f"{base}/{v3}")  # la corrente: v2 prende il suo posto
    assert r.json() == {"deleted": f"synthetic/multilayer/{v3}", "promoted": v2}
    [cur] = saved()
    assert (cur["version"], cur["current"]) == (v2, True) and cur["train_run"] is not None
    assert (config.MODELS_DIR / "synthetic" / "multilayer.pt").is_file()
    assert not (config.MODELS_DIR / "synthetic" / ".versions").exists()

    assert client.delete(f"{base}/{v3}").status_code == 404
    assert client.delete(f"{base}/nope").status_code == 400
    assert client.delete(f"/api/models/x.y/multilayer/{v2}").status_code == 400
    assert client.delete(f"{base}/{v2}").json()["promoted"] is None  # l'ultima: la rete sparisce
    assert saved() == [] and saved(versions="all") == []


def test_delete_whole_route_promotes_the_latest_archived():
    first, second = two_trainings()
    assert client.delete("/api/models/synthetic/multilayer").json() == {"deleted": "synthetic/multilayer"}
    assert [(s["version"], s["current"]) for s in saved(versions="all")] == [(first["meta"]["version"], True)]
    assert client.delete("/api/models/synthetic/multilayer").json() == {"deleted": "synthetic/multilayer"}
    assert saved(versions="all") == []
    assert client.delete("/api/models/synthetic/multilayer").status_code == 404


def test_deleting_the_current_while_training_is_a_conflict(monkeypatch):
    first, second = two_trainings()
    monkeypatch.setattr(manager, "is_active", lambda label: label == "multilayer @ synthetic")
    assert client.delete(f"/api/models/synthetic/multilayer/{second['meta']['version']}").status_code == 409
    assert client.delete("/api/models/synthetic/multilayer").status_code == 409
    assert client.delete(f"/api/models/synthetic/multilayer/{first['meta']['version']}").status_code == 200
    assert len(saved(versions="all")) == 1


def test_failed_evaluation_saves_and_archives_nothing(monkeypatch):
    first = train()["result"]

    def broken(*a, **k):
        raise RuntimeError("valutazione fallita")
    monkeypatch.setattr(pipeline, "evaluate", broken)
    job = train()
    assert job["state"] == "error" and "valutazione fallita" in job["error"]
    assert [s["version"] for s in saved(versions="all")] == [first["meta"]["version"]]
    assert not (config.MODELS_DIR / "synthetic" / ".versions").exists()


def test_version_without_recorded_results_is_listed_with_null_runs(monkeypatch):
    first = train()["result"]

    def broken(**k):
        raise RuntimeError("db rotto")
    monkeypatch.setattr(db, "save_run", broken)
    job = train(epochs=2)
    assert job["state"] == "done" and job["result"]["run_id"] is None
    cur, old = saved(versions="all")
    assert cur["version"] == job["result"]["meta"]["version"] and cur["train_run"] is None and cur["test_run"] is None
    assert old["train_run"]["id"] == first["run_id"]
    assert saved()[0]["train_run"] is None  # nemmeno il training della versione precedente


def test_history_failure_does_not_break_saved(monkeypatch):
    train()

    def broken(*a):
        raise RuntimeError("db non disponibile")
    monkeypatch.setattr(db, "runs_for", broken)
    [s] = saved()
    assert s["train_run"] is None and s["test_run"] is None and s["layers"]


def test_estimated_attribution_for_runs_without_model_version():
    first = train()["result"]
    time.sleep(1.1)  # la stima per intervallo ha la risoluzione di trained_at (1 s)
    second = train(epochs=2)["result"]
    with db.connect() as conn:  # come uno storico precedente alle versioni
        conn.execute("UPDATE runs SET model_version = NULL")
    cur, old = saved(versions="all")
    assert cur["train_run"]["id"] == second["run_id"] and old["train_run"]["id"] == first["run_id"]


def test_dataset_with_models_but_without_mat_is_accepted():
    train()
    shutil.copytree(config.MODELS_DIR / "synthetic", config.MODELS_DIR / "77001")
    assert [s["dataset"] for s in saved(dataset="77001")] == ["77001"]
    assert client.get("/api/saved", params={"dataset": "77002"}).status_code == 404
    assert client.get("/api/saved", params={"dataset": "a.b"}).status_code == 400


def test_layers_for_every_network_match_the_parameter_count():
    for i, kind in enumerate(KINDS):
        model = build_model(kind, 20, 10, 29)
        versions.write_current("synthetic", kind, {
            "state": model.state_dict(), "bias": [0.0] * 3,
            "meta": {"dataset": "synthetic", "kind": kind, "enc1": 20, "enc2": 10, "context": [],
                     "trained_at": f"2026-12-18T11:00:0{i}+00:00"}})
    out = saved()
    assert [s["network"] for s in out] == list(KINDS)
    expected = {"multilayer": 828, "delays": 533, "cnn": 9163, "lstm": 32028, "autoencoder": 1672}
    for s in out:
        assert s["parameters"] == expected[s["network"]]
        assert sum(layer["params"] for layer in s["layers"]) == s["parameters"]
        assert s["layers"][0]["kind"] == "input" and s["layers"][-1]["kind"] == "output"
    ae = next(s for s in out if s["network"] == "autoencoder")
    assert [layer.get("decoderParams") for layer in ae["layers"]] == [None, 29 * 20 + 29, 20 * 10 + 20, None]
    assert next(s for s in out if s["network"] == "cnn")["layers"][1]["shape"] == [20, 25, 25]


def test_layers_are_null_when_they_cannot_be_derived():
    versions.write_current("synthetic", "multilayer", {
        "state": {"mystery.weight": torch.zeros(3, 3)}, "bias": [0.0] * 3,
        "meta": {"dataset": "synthetic", "kind": "multilayer", "trained_at": "2026-12-18T11:00:00+00:00"}})
    [s] = saved()
    assert s["layers"] is None and s["parameters"] == 9


def test_unreadable_archived_file_is_skipped():
    two_trainings()
    old = next((config.MODELS_DIR / "synthetic" / ".versions" / "multilayer").glob("*.pt"))
    old.write_bytes(b"non una rete")
    assert [s["current"] for s in saved(versions="all")] == [True]
