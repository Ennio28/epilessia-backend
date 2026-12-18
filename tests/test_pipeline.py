import numpy as np
import pytest
import torch

from app import data, pipeline
from app.data import ICTAL, INTERICTAL, PREICTAL
from app.jobs import Job, JobCancelled
from app.models import KINDS, WINDOW, build_model
from app.pipeline import TrainOptions


# ---------------------------------------------------------------- metriche
def test_class_metrics_counts_and_rates():
    true = np.array([0, 0, 1, 1, 2, 2, 0, 1])
    pred = np.array([0, 1, 1, 0, 2, 0, 0, 1])
    m = pipeline.class_metrics(pred, true, PREICTAL)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 4)
    assert m["sensitivity"] == pytest.approx(2 / 3)
    assert m["specificity"] == pytest.approx(4 / 5)


def test_class_metrics_totals_match_and_empty_class_gives_none():
    true = np.zeros(10, dtype=int)
    m = pipeline.class_metrics(np.zeros(10, dtype=int), true, ICTAL)
    assert m["tp"] + m["tn"] + m["fp"] + m["fn"] == 10
    assert m["sensitivity"] is None  # nessun positivo reale: sensibilita' indefinita
    assert m["specificity"] == 1.0


# -------------------------------------------------------------- modo Group
def test_group_filter_removes_isolated_detections():
    pred = np.zeros(100, dtype=int)
    pred[40] = ICTAL  # un solo punto isolato
    out = pipeline.group_filter(pred)
    assert (out == INTERICTAL).all()


def test_group_filter_keeps_sustained_detections():
    pred = np.zeros(100, dtype=int)
    pred[30:60] = ICTAL
    out = pipeline.group_filter(pred)
    assert (out[31:50] == ICTAL).all()


def test_group_filter_does_not_mutate_input_and_handles_short_series():
    pred = np.array([2, 1, 2])
    out = pipeline.group_filter(pred)
    np.testing.assert_array_equal(out, pred)
    long = np.ones(50, dtype=int)
    before = long.copy()
    pipeline.group_filter(long)
    np.testing.assert_array_equal(long, before)


def test_rising_edges_counts_alarms():
    mask = np.array([0, 1, 1, 0, 0, 1, 0, 1, 1], dtype=bool)
    assert pipeline._rising_edges(mask) == 3


# ----------------------------------------------------------------- timeline
def test_timeline_keeps_most_severe_class_per_bin():
    true = np.zeros(1000, dtype=int)
    pred = np.zeros(1000, dtype=int)
    pred[500] = ICTAL  # un solo punto: deve restare visibile
    t = pipeline.build_timeline(pred, true, "multilayer", max_bins=100)
    assert t["bins"] == 100 and t["points_per_bin"] == 10
    assert max(t["pred"]) == ICTAL and max(t["true"]) == INTERICTAL
    assert t["unit"] == "second"
    assert pipeline.build_timeline(pred, true, "cnn")["unit"] == "second"  # anche la CNN: 1 predizione al secondo


def test_timeline_short_series_is_not_padded_into_extra_classes():
    t = pipeline.build_timeline(np.array([1, 0, 2]), np.array([0, 0, 0]), "lstm")
    assert t["bins"] == 3 and t["pred"] == [1, 0, 2]


# ------------------------------------------------------------- preprocessing
def test_sample_weights_follow_specification():
    y = np.array([0] * 80 + [1] * 10 + [2] * 10)
    assert (pipeline.sample_weights(y, "none") == 1).all()
    pre = pipeline.sample_weights(y, "prediction")
    assert pre[y == PREICTAL][0] == pytest.approx(80 / 10 * 2)
    assert (pre[y != PREICTAL] == 1).all()
    det = pipeline.sample_weights(y, "detection")
    assert det[y == ICTAL][0] == pytest.approx(80 / 10 * 18)


def test_sample_weights_without_positive_class_does_not_divide_by_zero():
    w = pipeline.sample_weights(np.zeros(10, dtype=int), "prediction")
    assert (w == 1).all()


def test_build_windows_only_homogeneous_non_overlapping():
    x = np.random.default_rng(0).random((200, 29)).astype(np.float32)
    y = np.zeros(200, dtype=int)
    y[100:] = 1
    imgs, labels = pipeline.build_windows(x, y)
    assert imgs.shape[1:] == (1, WINDOW, WINDOW)
    assert len(imgs) == len(labels) and set(labels) <= {0, 1}
    # righe = feature, colonne = tempo
    np.testing.assert_array_equal(imgs[0, 0], x[:WINDOW].T)


def test_build_windows_raises_when_too_short():
    with pytest.raises(ValueError):
        pipeline.build_windows(np.zeros((10, 29), np.float32), np.zeros(10, dtype=int))


def test_chunk_series_padding_mask():
    x = np.ones((10, 29), np.float32)
    xc, yc, wc, mask = pipeline.chunk_series(x, np.zeros(10, dtype=int), length=4)
    assert xc.shape == (3, 4, 29) and mask.sum() == 10 and mask.reshape(-1)[-1] == 0


# ------------------------------------------------------------------- modelli
@pytest.mark.parametrize("kind", KINDS)
def test_models_produce_three_class_outputs(kind):
    m = build_model(kind)
    x = {"multilayer": torch.rand(5, 29), "delays": torch.rand(2, 7, 29),
         "cnn": torch.rand(3, 1, 29, 29), "lstm": torch.rand(5, 1, 29),
         "autoencoder": torch.rand(5, 29)}[kind]
    out = m(x)
    assert out.shape[-1] == 3 and torch.isfinite(out).all()


def test_layer_recurrent_depends_on_previous_steps():
    m = build_model("delays").eval()
    a = torch.rand(1, 6, 29)
    b = a.clone()
    b[0, 0] += 5.0  # cambio solo il primo istante
    out_a, out_b = m(a), m(b)
    assert not torch.allclose(out_a[0, 2], out_b[0, 2])  # l'effetto si propaga con i ritardi 1:2


# ----------------------------------------------------- training end-to-end
@pytest.fixture
def tiny(monkeypatch, small):
    """Fa risolvere l'id 'tiny' al dataset sintetico piccolo, senza file su disco."""
    monkeypatch.setattr(data, "load_dataset", lambda _id: small)
    return "tiny"


@pytest.mark.parametrize("kind", KINDS)
def test_train_save_and_test_roundtrip(tiny, kind):
    job = Job("t")
    opts = TrainOptions(dataset=tiny, kind=kind, balance=True, epochs=1, enc1=15, enc2=10)
    result = pipeline.train(job, opts)

    for key in ("preictal", "ictal", "interictal"):
        m = result[key]
        assert m["tp"] + m["tn"] + m["fp"] + m["fn"] == result["n_test"] or kind == "cnn"
    assert job.history, "ogni epoca deve riportare la loss"
    assert pipeline.model_path(tiny, kind).exists()

    # ricaricando la rete salvata si ottengono le stesse metriche
    again = pipeline.test_saved(tiny, kind, balance=True, group=False)
    assert again["preictal"] == result["preictal"] and again["ictal"] == result["ictal"]


def test_group_mode_reports_alarms(tiny):
    pipeline.train(Job("t"), TrainOptions(dataset=tiny, kind="multilayer", epochs=1))
    r = pipeline.test_saved(tiny, "multilayer", balance=False, group=True)
    assert r["group"] and set(r["alarms"]) == {"preictal", "ictal"}
    assert "alarms" not in pipeline.test_saved(tiny, "multilayer", balance=False, group=False)


def test_progress_reaches_the_end_for_multistage_training(tiny):
    job = Job("t")
    pipeline.train(job, TrainOptions(dataset=tiny, kind="autoencoder", epochs=1, enc1=15, enc2=10))
    assert {h["stage"] for h in job.history} == {
        "Autoencoder 1", "Autoencoder 2", "Softmax layer", "Fine tuning"}
    assert job.progress == pytest.approx(1.0)


def test_autoencoder_rejects_second_layer_larger_than_first(tiny):
    with pytest.raises(ValueError, match="cannot be lower"):
        pipeline.train(Job("t"), TrainOptions(dataset=tiny, kind="autoencoder", enc1=15, enc2=25))


def test_cancelled_training_saves_nothing(tiny):
    job = Job("t")
    job.cancel()
    with pytest.raises(JobCancelled):
        pipeline.train(job, TrainOptions(dataset=tiny, kind="multilayer", epochs=5))
    assert not pipeline.model_path(tiny, "multilayer").exists()


def test_testing_without_a_saved_network_is_an_error(tiny):
    with pytest.raises(FileNotFoundError, match="addestrala prima"):
        pipeline.test_saved(tiny, "lstm", balance=False, group=False)


def test_unknown_network_or_dataset_id_is_rejected():
    with pytest.raises(ValueError):
        pipeline.model_path("../x", "cnn")
    with pytest.raises(ValueError):
        pipeline.model_path("ok", "resnet")


def test_saved_models_lists_metadata(tiny):
    assert all(v is None for v in pipeline.saved_models(tiny).values())
    pipeline.train(Job("t"), TrainOptions(dataset=tiny, kind="multilayer", epochs=1, balance=True))
    meta = pipeline.saved_models(tiny)["multilayer"]
    assert meta["balance"] is True and meta["epochs"] == 1


# ------------------------------------------------- preprocessing, AUC, compatibilita'
def test_results_include_auc_and_preprocessing_metadata(tiny):
    r = pipeline.train(Job("t"), TrainOptions(dataset=tiny, kind="multilayer", epochs=2, balance=True))
    for key in ("preictal", "ictal", "interictal"):
        assert r[key]["auc"] is None or 0.0 <= r[key]["auc"] <= 1.0
    assert r["preictal"]["auc"] is not None
    meta = r["meta"]
    assert meta["context"] == [list(op) for op in pipeline.DEFAULT_CONTEXT]
    assert meta["calibrated"] is True and len(meta["bias"]) == 3 and meta["bias"][0] == 0


def test_context_and_calibration_can_be_disabled(tiny):
    r = pipeline.train(Job("t"), TrainOptions(dataset=tiny, kind="lstm", epochs=1, context=False, calibrate=False))
    assert r["meta"]["context"] == [] and r["meta"]["calibrated"] is False
    assert r["meta"]["bias"] == [0.0, 0.0, 0.0]
    model, prep, decision, _ = pipeline.load_model(tiny, "lstm")
    assert prep.n_features == 29 and decision.thresholds is None and not decision.bias.any()


def test_cnn_never_uses_context(tiny):
    r = pipeline.train(Job("t"), TrainOptions(dataset=tiny, kind="cnn", epochs=1, context=True))
    assert r["meta"]["context"] == []
    assert pipeline.test_saved(tiny, "cnn", False, False)["n_test"] > 0


def test_network_with_context_has_wider_input(tiny):
    pipeline.train(Job("t"), TrainOptions(dataset=tiny, kind="multilayer", epochs=1))
    model, prep, _, _ = pipeline.load_model(tiny, "multilayer")
    assert prep.n_features == 29 * (1 + len(pipeline.DEFAULT_CONTEXT))
    assert model.hidden.in_features == prep.n_features


def test_training_context_does_not_leak_the_future(tiny, small):
    """Il contesto e' calcolato sulla serie intera ma e' causale: le feature del test set
    non dipendono dai valori dei campioni successivi."""
    feats, trg = small
    split = data.make_split(feats, trg, balance=False)
    prep = pipeline.Preprocessor.fit(split.x[:split.n_fit_block], pipeline.DEFAULT_CONTEXT)
    a = prep(split.x)
    x2 = split.x.copy()
    x2[split.n_train + 100:] *= 1000
    b = prep(x2)
    np.testing.assert_allclose(a[:split.n_train + 100], b[:split.n_train + 100], rtol=1e-4, atol=1e-4)


def test_legacy_checkpoint_with_minmax_scaler_still_loads(tiny, small):
    """Reti salvate dalla versione precedente (chiave 'scaler', nessuna calibrazione)."""
    feats, trg = small
    split = data.make_split(feats, trg, balance=True)
    lo, hi = split.x_train.min(0), split.x_train.max(0)
    model = build_model("multilayer")
    path = pipeline.model_path(tiny, "multilayer")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "scaler": {"lo": lo.tolist(), "hi": hi.tolist()},
                "meta": {"dataset": tiny, "kind": "multilayer", "balance": True, "specification": "none",
                         "epochs": 1, "enc1": 25, "enc2": 25, "trained_at": "2026-01-01T00:00:00+00:00"}}, path)
    result = pipeline.test_saved(tiny, "multilayer", balance=False, group=False)
    assert result["n_test"] > 0 and "auc" in result["ictal"]
    assert pipeline.saved_models(tiny)["multilayer"]["epochs"] == 1


def test_validation_block_drives_early_stopping(tiny):
    job = Job("t")
    pipeline.train(job, TrainOptions(dataset=tiny, kind="multilayer", epochs=3))
    assert all(h["val_loss"] is not None for h in job.history)
