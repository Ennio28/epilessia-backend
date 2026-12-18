import numpy as np
import pytest
import scipy.io as sio

from app import data
from app.data import ICTAL, INTERICTAL, POST_LEN, PRE_LEN, PREICTAL, Scaler


def make_trg(n=3500, seizures=((1200, 1260), (2800, 2830))):
    trg = np.zeros(n, dtype=np.int8)
    for s, e in seizures:
        trg[s:e] = 1
    return trg


def test_index_target_marks_preictal_ictal_and_postictal_as_interictal():
    trg = make_trg()
    labels = data.index_target(trg)
    assert (labels[1200:1260] == ICTAL).all()
    assert (labels[1200 - PRE_LEN:1200] == PREICTAL).all()
    assert labels[1200 - PRE_LEN - 1] == INTERICTAL
    # i 300 punti dopo la crisi sono interictali (come da report)
    assert (labels[1260:1260 + POST_LEN] == INTERICTAL).all()


def test_index_target_ictal_wins_over_overlapping_preictal():
    # seconda crisi 100 punti dopo la prima: la sua finestra pre-ictale sovrappone la prima
    trg = make_trg(seizures=((1000, 1050), (1150, 1200)))
    labels = data.index_target(trg)
    assert (labels[1000:1050] == ICTAL).all()
    assert (labels[1050:1150] == PREICTAL).all()


def test_index_target_seizure_near_start_does_not_wrap_around():
    trg = make_trg(n=500, seizures=((100, 120),))
    labels = data.index_target(trg)
    assert (labels[:100] == PREICTAL).all()  # solo 100 punti disponibili, niente indici negativi


def test_seizure_bounds():
    starts, ends = data.seizure_bounds(make_trg())
    assert starts.tolist() == [1200, 2800]
    assert ends.tolist() == [1260, 2830]


def test_split_blocks_are_chronological_and_disjoint(small):
    feats, trg = small
    s = data.make_split(feats, trg, balance=False)
    assert s.n_train / len(s.x) == pytest.approx(0.75, abs=0.01)
    assert s.n_fit_block / s.n_train == pytest.approx(0.8, abs=0.01)
    # fit < validazione < test, senza sovrapposizioni
    assert s.fit_idx.max() < s.val.start == s.n_fit_block
    assert s.val.stop == s.test.start == s.n_train
    assert len(s.y_val) > 0 and len(s.y_test) > 0
    # il test set e' la parte finale della serie
    np.testing.assert_array_equal(s.x_test[0], feats[s.n_train])


def test_split_stops_after_last_postictal(small):
    feats, trg = small
    last_ictal = np.flatnonzero(trg)[-1]
    s = data.make_split(feats, trg, balance=False)
    assert len(s.x) == last_ictal + POST_LEN + 1


def test_balanced_split_equalises_classes_only_in_fit_block(small):
    feats, trg = small
    plain = data.make_split(feats, trg, balance=False)
    bal = data.make_split(feats, trg, balance=True)
    seizure = (bal.y_train != INTERICTAL).sum()
    interictal = (bal.y_train == INTERICTAL).sum()
    assert interictal >= seizure
    assert interictal <= 2 * seizure + POST_LEN * 4
    assert len(bal.y_train) < len(plain.y_train)
    assert bal.fit_idx.max() < bal.n_fit_block
    # validazione e test non vengono mai bilanciati
    np.testing.assert_array_equal(bal.y_val, plain.y_val)
    np.testing.assert_array_equal(bal.y_test, plain.y_test)
    np.testing.assert_array_equal(bal.x_test, plain.x_test)


def test_balanced_fit_indices_stay_in_chronological_order(small):
    feats, trg = small
    bal = data.make_split(feats, trg, balance=True)
    assert (np.diff(bal.fit_idx) > 0).all()


def test_legacy_scaler_still_loads_and_normalises():
    sc = Scaler(np.zeros(29, np.float32), np.full(29, 10.0, np.float32))
    restored = Scaler.from_dict({"lo": sc.lo.tolist(), "hi": sc.hi.tolist()})
    out = restored(np.full((3, 29), 5.0, np.float32), context=True)
    assert out.shape == (3, 29) and restored.n_base == restored.n_features == 29
    np.testing.assert_allclose(out, 0.5, atol=1e-6)


def test_synthetic_dataset_is_deterministic_and_valid():
    f1, t1 = data.make_synthetic(seed=1, n_seizures=3)
    f2, t2 = data.make_synthetic(seed=1, n_seizures=3)
    np.testing.assert_array_equal(f1, f2)
    assert f1.shape[1] == data.N_FEATURES
    assert len(data.seizure_bounds(t1)[0]) == 3
    assert np.isfinite(f1).all()


def test_read_mat_roundtrip(mat_file, small):
    feats, trg = data.read_mat(mat_file)
    assert feats.shape == small[0].shape and feats.dtype == np.float32
    np.testing.assert_array_equal(trg, small[1])


def test_read_mat_accepts_transposed_features(tmp_path, small):
    path = tmp_path / "t.mat"
    sio.savemat(path, {"FeatVectSel": small[0].T, "Trg": small[1]})
    feats, _ = data.read_mat(path)
    assert feats.shape == small[0].shape


@pytest.mark.parametrize("content, message", [
    ({"Foo": np.zeros(3)}, "FeatVectSel e Trg"),
    ({"FeatVectSel": np.zeros((10, 5)), "Trg": np.zeros(10)}, "29 feature"),
    ({"FeatVectSel": np.zeros((10, 29)), "Trg": np.zeros(9)}, "lunghezze diverse"),
    ({"FeatVectSel": np.zeros((10, 29)), "Trg": np.full(10, 2)}, "solo 0 e 1"),
    ({"FeatVectSel": np.zeros((10, 29)), "Trg": np.zeros(10)}, "non contiene crisi"),
    ({"FeatVectSel": np.full((10, 29), np.nan), "Trg": np.ones(10)}, "NaN"),
])
def test_read_mat_rejects_invalid_files(tmp_path, content, message):
    path = tmp_path / "bad.mat"
    sio.savemat(path, content)
    with pytest.raises(ValueError, match=message):
        data.read_mat(path)


@pytest.mark.parametrize("bad", ["../etc", "a/b", "a b", "", "x" * 41, "a.mat"])
def test_dataset_ids_are_validated(bad):
    assert not data.valid_id(bad)
    with pytest.raises(ValueError):
        data.dataset_path(bad)


def test_valid_ids():
    assert data.valid_id("54802") and data.valid_id("patient_1-b")


def test_load_dataset_missing_file():
    with pytest.raises(FileNotFoundError):
        data.load_dataset("123456")
