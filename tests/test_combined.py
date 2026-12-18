"""Dataset combinato ``all``: tutti i pazienti di DATA_DIR in un'unica serie fit | validazione | test."""
import io

import numpy as np
import pytest
import scipy.io as sio
from fastapi.testclient import TestClient

from app import config, data, pipeline
from app.jobs import Job
from app.main import app

client = TestClient(app)


def write_patient(pid: str, feats: np.ndarray, trg: np.ndarray) -> None:
    sio.savemat(config.DATA_DIR / f"{pid}.mat",
                {"FeatVectSel": feats.astype(np.float64), "Trg": trg.reshape(-1, 1).astype(np.float64)})


@pytest.fixture
def two_patients(small):
    feats, trg = small
    other_feats, other_trg = data.make_synthetic(seed=11, n_seizures=5)
    write_patient("10001", feats, trg)
    write_patient("10002", other_feats * 100.0, other_trg)  # scala molto diversa
    return {"10001": (feats, trg), "10002": (other_feats * 100.0, other_trg)}


def test_combined_dataset_is_listed_only_with_two_patients(small):
    assert data.COMBINED_ID not in {d["id"] for d in data.list_datasets()}
    write_patient("10001", *small)
    assert data.COMBINED_ID not in {d["id"] for d in data.list_datasets()}
    assert not data.dataset_exists(data.COMBINED_ID)
    write_patient("10002", *small)
    combined = {d["id"]: d for d in data.list_datasets()}[data.COMBINED_ID]
    assert combined["source"] == "combined" and combined["patients"] == ["10001", "10002"]
    assert data.dataset_exists(data.COMBINED_ID)


def test_combined_split_concatenates_each_patients_blocks(two_patients):
    parts = {pid: data.make_split(f, t, False) for pid, (f, t) in two_patients.items()}
    s = data.split_dataset(data.COMBINED_ID, balance=False)

    assert s.n_fit_block == sum(p.n_fit_block for p in parts.values())
    assert s.n_train - s.n_fit_block == sum(len(p.y_val) for p in parts.values())
    assert len(s.y) - s.n_train == sum(len(p.y_test) for p in parts.values())
    # le etichette sono quelle originali di ciascun paziente, blocco per blocco
    np.testing.assert_array_equal(s.y_test, np.concatenate([p.y_test for p in parts.values()]))
    np.testing.assert_array_equal(s.y[:s.n_fit_block], np.concatenate([p.y[:p.n_fit_block] for p in parts.values()]))
    np.testing.assert_array_equal(s.fit_idx, np.arange(s.n_fit_block))


def test_combined_split_normalizes_each_patient_on_its_own_fit_block(small):
    feats, trg = small
    write_patient("10001", feats, trg)
    write_patient("10002", feats * 100.0, trg)  # stesso paziente, unita' di misura diverse
    s = data.split_dataset(data.COMBINED_ID, balance=False)
    half = s.n_fit_block // 2
    np.testing.assert_allclose(s.x[:half], s.x[half:s.n_fit_block], rtol=1e-3, atol=1e-3)
    # normalizzazione robusta: mediana ~0 sul blocco di fit di ciascun paziente
    assert np.abs(np.median(s.x[:half], axis=0)).max() < 1e-3


def test_combined_balanced_split_keeps_indices_inside_the_fit_block(two_patients):
    s = data.split_dataset(data.COMBINED_ID, balance=True)
    assert len(s.fit_idx) < s.n_fit_block
    assert s.fit_idx.min() >= 0 and s.fit_idx.max() < s.n_fit_block
    assert len(np.unique(s.fit_idx)) == len(s.fit_idx)


def test_combined_info_sums_the_patients(two_patients):
    info = data.dataset_info(data.COMBINED_ID)
    parts = [data.dataset_info(pid) for pid in two_patients]
    assert info["seizures"] == 4 + 5 == sum(p["seizures"] for p in parts)
    assert info["samples"] == sum(p["samples"] for p in parts)
    assert info["class_counts"]["ictal"] == sum(p["class_counts"]["ictal"] for p in parts)


def test_combined_dataset_is_not_a_single_series():
    with pytest.raises(ValueError):
        data.load_dataset(data.COMBINED_ID)


def test_dataset_info_is_cached_until_the_file_changes(small, monkeypatch):
    write_patient("10001", *small)
    data.dataset_info("10001")
    calls = []
    monkeypatch.setattr(data, "read_mat", lambda p: calls.append(p) or small)
    data._load_cached.cache_clear()
    data.dataset_info("10001")
    assert calls == []  # nessuna rilettura del .mat


def test_train_and_test_on_combined_dataset(two_patients):
    r = pipeline.train(Job("t"), pipeline.TrainOptions(dataset=data.COMBINED_ID, kind="multilayer", epochs=1))
    parts = [data.make_split(f, t, False, "seizures") for f, t in two_patients.values()]
    assert r["meta"]["split"] == "seizures"
    assert r["n_test"] == sum(len(p.y_test) for p in parts)
    tested = pipeline.test_saved(data.COMBINED_ID, "multilayer", balance=False, group=False)
    assert tested["n_test"] == r["n_test"]


def test_api_lists_combined_dataset_and_rejects_uploading_it(two_patients):
    ds = {d["id"]: d for d in client.get("/api/datasets").json()}
    assert ds[data.COMBINED_ID]["seizures"] == 9
    r = client.post("/api/datasets", files={"file": ("all.mat", io.BytesIO(b"x"), "application/octet-stream")})
    assert r.status_code == 400
    assert client.get("/api/models", params={"dataset": data.COMBINED_ID}).status_code == 200
