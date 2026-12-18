"""Elenco delle reti salvate con le loro caratteristiche, eliminazione, tempi del job."""
import time

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def train(**over):
    body = {"dataset": "synthetic", "network": "multilayer", "epochs": 1, **over}
    job = client.post("/api/train", json=body).json()
    for _ in range(600):
        job = client.get(f"/api/jobs/{job['id']}").json()
        if job["state"] in ("done", "error", "cancelled"):
            return job
        time.sleep(0.1)
    raise AssertionError("training non terminato")


def test_saved_lists_networks_with_characteristics_and_latest_runs():
    assert client.get("/api/saved").json() == []
    job = train()
    assert job["state"] == "done" and job["elapsed_s"] > 0 and job["remaining_s"] is None
    assert client.post("/api/test", json={"dataset": "synthetic", "network": "multilayer"}).status_code == 200

    saved = client.get("/api/saved").json()
    assert len(saved) == 1
    s = saved[0]
    assert (s["dataset"], s["network"]) == ("synthetic", "multilayer")
    assert s["inputs"] == 87 and s["parameters"] == 87 * 25 + 25 + 25 * 3 + 3
    assert "25 sigmoid" in s["architecture"] and s["file_kb"] > 0 and s["legacy"] is False
    assert s["meta"]["split"] == "seizures" and s["meta"]["epochs"] == 1
    assert s["train_run"]["id"] == job["result"]["run_id"] and "events" in s["train_run"]
    assert s["test_run"]["id"] > s["train_run"]["id"]
    assert client.get("/api/saved", params={"dataset": "synthetic"}).json() == saved


def test_older_training_run_is_not_attributed_to_the_new_network():
    first = train()
    second = train(epochs=2)
    s = client.get("/api/saved").json()[0]
    assert s["train_run"]["id"] == second["result"]["run_id"] != first["result"]["run_id"]


def test_delete_saved_network():
    train(network="cnn")
    assert client.delete("/api/models/synthetic/cnn").json() == {"deleted": "synthetic/cnn"}
    assert client.get("/api/saved").json() == []
    assert client.delete("/api/models/synthetic/cnn").status_code == 404
    assert client.delete("/api/models/synthetic/nope").status_code == 422
    assert client.get("/api/saved", params={"dataset": "../x"}).status_code == 400
