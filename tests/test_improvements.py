"""Split per crisi, regola di decisione con soglie e smoothing, metriche per evento, finestre causali."""
import numpy as np
import pytest
import scipy.io as sio
import torch
from fastapi.testclient import TestClient

from app import config, data, pipeline
from app.data import ICTAL, INTERICTAL, POST_LEN, PRE_LEN, PREICTAL
from app.jobs import Job
from app.main import app
from app.pipeline import Decision, TrainOptions

client = TestClient(app)


def write_patient(pid, feats, trg):
    sio.savemat(config.DATA_DIR / f"{pid}.mat",
                {"FeatVectSel": feats.astype(np.float64), "Trg": trg.reshape(-1, 1).astype(np.float64)})


def trg_with(n, seizures):
    trg = np.zeros(n, dtype=np.int8)
    for s, e in seizures:
        trg[s:e] = 1
    return trg


# ------------------------------------------------------------ split per crisi
def test_seizure_split_puts_seizures_in_every_block_and_keeps_the_tail():
    # 8 crisi tutte nella prima meta': lo split a tempo lascerebbe validazione e test quasi senza crisi
    seizures = [(3000 + i * 3000, 3060 + i * 3000) for i in range(8)]
    trg = trg_with(60000, seizures)
    feats = np.random.default_rng(0).random((60000, 29)).astype(np.float32)
    s = data.make_split(feats, trg, False, "seizures")
    count = lambda y: int((np.diff(np.concatenate([[0], (y == ICTAL).astype(np.int8)])) == 1).sum())  # noqa: E731
    assert (count(s.y[:s.n_fit_block]), count(s.y_val), count(s.y_test)) == (5, 1, 2)
    assert len(s.y) == 60000  # il test arriva fino alla fine della registrazione
    # i confini cadono fuori dalle zone pre-ictali / ictali / post-ictali
    for cut in (s.n_fit_block, s.n_train):
        assert s.y[cut - 1] == INTERICTAL and s.y[cut] == INTERICTAL
        assert all(not (st - PRE_LEN <= cut < en + POST_LEN) for st, en in seizures)

    t = data.make_split(feats, trg, False, "time")
    assert len(t.y) < 30000  # lo split a tempo scarta le ore dopo l'ultima crisi


def test_seizure_split_falls_back_to_time_with_few_seizures():
    trg = trg_with(4000, [(1200, 1260), (2800, 2830)])
    feats = np.zeros((4000, 29), np.float32)
    a, b = data.make_split(feats, trg, False, "seizures"), data.make_split(feats, trg, False, "time")
    assert (a.n_fit_block, a.n_train, len(a.y)) == (b.n_fit_block, b.n_train, len(b.y))


def test_unknown_split_mode():
    with pytest.raises(ValueError):
        data.make_split(np.zeros((10, 29), np.float32), np.ones(10, np.int8), False, "random")


# --------------------------------------------------- pezzi contigui (dataset combinato)
def test_context_does_not_cross_pieces(small):
    write_patient("10001", *small)
    write_patient("10002", *small)
    s = data.split_dataset(data.COMBINED_ID, False, "seizures")
    assert s.starts is not None and len(s.starts) == 6  # fit, val e test di 2 pazienti
    seg = s.piece_start()
    prep = pipeline.Preprocessor.fit(s.x[:s.n_fit_block], pipeline.DEFAULT_CONTEXT)
    a = prep(s.x, seg_start=seg)
    x2 = s.x.copy()
    x2[:s.starts[1]] *= 50  # altera solo il primo pezzo
    b = prep(x2, seg_start=seg)
    np.testing.assert_allclose(a[s.starts[1]:], b[s.starts[1]:], rtol=1e-5, atol=1e-5)


def test_causal_windows_end_at_t_and_stay_in_their_piece():
    z = torch.arange(10, dtype=torch.float32)[:, None]
    seg = torch.tensor([0] * 5 + [5] * 5)
    w = pipeline.causal_windows(z, torch.tensor([4, 6]), 3, seg)[..., 0]
    assert w.tolist() == [[2, 3, 4], [5, 5, 6]]


# ---------------------------------------------------------- regola di decisione
def test_decision_smooths_noisy_scores_and_sets_thresholds():
    rng = np.random.default_rng(1)
    truth = np.zeros(6000, dtype=np.int64)
    truth[2000:2900] = PREICTAL
    truth[2900:3000] = ICTAL
    prob = np.full((6000, 3), 0.1)
    prob[:, PREICTAL] = 0.3 + 0.2 * (truth == PREICTAL) + rng.normal(0, 0.25, 6000)  # rumoroso ma persistente
    prob[:, ICTAL] = 0.1 + 0.8 * (truth == ICTAL)
    d = pipeline.fit_decision("multilayer", prob, truth)
    assert d.smooth[PREICTAL] > 1 and d.smooth[ICTAL] == 1
    pred = d.predict(d.evidence("multilayer", prob))
    assert (pred[truth == ICTAL] == ICTAL).mean() > 0.95
    assert (pred[truth == PREICTAL] == PREICTAL).mean() > 0.8
    assert (pred[truth == INTERICTAL] == INTERICTAL).mean() > 0.8


def test_decision_ictal_wins_over_preictal_and_round_trips():
    d = Decision({PREICTAL: 0.3, ICTAL: 0.5}, {PREICTAL: 30, ICTAL: 1})
    ev = np.array([[0.9, 0.1, 0.1], [0.1, 0.4, 0.1], [0.1, 0.9, 0.6]])
    assert d.predict(ev).tolist() == [INTERICTAL, PREICTAL, ICTAL]
    again = Decision.from_dict(d.to_dict())
    assert again.thresholds == d.thresholds and again.smooth == d.smooth
    legacy = Decision.from_dict({"rule": "argmax", "bias": [0, 1, 0]})
    assert legacy.predict(np.array([[0.5, 0.0, 0.2]])).tolist() == [PREICTAL]


def test_class_missing_from_validation_keeps_default_threshold():
    d = pipeline.fit_decision("multilayer", np.random.default_rng(0).random((100, 3)), np.zeros(100, dtype=int))
    assert d.thresholds == {PREICTAL: 0.5, ICTAL: 0.5}


# ------------------------------------------------------------ metriche per evento
def test_event_metrics_counts_predictions_detections_and_false_alarms():
    true = np.zeros(20000, dtype=np.int64)
    for s in (5000, 15000):
        true[s - PRE_LEN:s] = PREICTAL
        true[s:s + 100] = ICTAL
    pred = np.zeros_like(true)
    pred[5000 - 600] = PREICTAL           # crisi 1 prevista con 10 min di anticipo
    pred[5030:5100] = ICTAL               # rilevata dopo 30 s
    pred[1000:1010] = PREICTAL            # falso allarme...
    pred[1030:1040] = PREICTAL            # ...che si fonde col precedente (< 60 s)
    pred[9000] = ICTAL                    # falsa detection
    ev = pipeline.event_metrics(pred, true)
    assert ev["preictal"]["seizures"] == 2 and ev["preictal"]["predicted"] == 1
    assert ev["preictal"]["mean_anticipation_s"] == 600
    assert ev["preictal"]["false_alarms"] == 1
    assert ev["ictal"]["detected"] == 1 and ev["ictal"]["mean_latency_s"] == 30
    assert ev["ictal"]["false_alarms"] == 1
    assert ev["ictal"]["fa_per_hour"] == pytest.approx(1 / ev["interictal_hours"], rel=1e-3)


# --------------------------------------------------------------- training
def test_training_uses_seizure_split_and_test_reuses_it(small):
    write_patient("10001", *small)
    r = pipeline.train(Job("t"), TrainOptions(dataset="10001", kind="multilayer", epochs=1))
    assert r["meta"]["split"] == "seizures" and r["meta"]["decision"]["rule"] == "thresholds"
    assert r["events"]["ictal"]["seizures"] >= 1
    again = pipeline.test_saved("10001", "multilayer", balance=False, group=False)
    assert again["n_test"] == r["n_test"] and again["ictal"] == r["ictal"]


def test_lstm_with_real_sequences(small):
    write_patient("10001", *small)
    r = pipeline.train(Job("t"), TrainOptions(dataset="10001", kind="lstm", epochs=1, seq_len=20, balance=True))
    assert r["meta"]["seq_len"] == 20 and r["n_test"] > 0
    assert pipeline.test_saved("10001", "lstm", False, False)["ictal"] == r["ictal"]


@pytest.mark.parametrize("kind", ["delays", "cnn"])
def test_delays_with_balance_and_cnn_give_one_prediction_per_second(small, kind):
    write_patient("10001", *small)
    r = pipeline.train(Job("t"), TrainOptions(dataset="10001", kind=kind, epochs=1, balance=True))
    split = data.make_split(*small, True, "seizures")
    assert r["n_test"] == len(split.y_test)


def test_api_accepts_split_and_seq_len(small):
    write_patient("10001", *small)
    body = {"dataset": "10001", "network": "lstm", "epochs": 1, "split": "time", "seq_len": 5}
    assert client.post("/api/train", json={**body, "seq_len": 0}).status_code == 422
    assert client.post("/api/train", json={**body, "split": "random"}).status_code == 422
    job = client.post("/api/train", json=body).json()
    import time
    for _ in range(300):
        job = client.get(f"/api/jobs/{job['id']}").json()
        if job["state"] in ("done", "error"):
            break
        time.sleep(0.2)
    assert job["state"] == "done", job["error"]
    assert job["result"]["meta"]["split"] == "time" and job["result"]["meta"]["seq_len"] == 5
