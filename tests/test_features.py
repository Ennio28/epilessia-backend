import numpy as np
import pytest

from app import pipeline
from app.features import Preprocessor, apply_context, causal_mean


def heavy_tailed(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.lognormal(mean=0.0, sigma=2.0, size=(n, 29))).astype(np.float32)


def test_causal_mean_matches_naive_and_never_looks_ahead():
    x = np.random.default_rng(0).normal(size=(50, 3)).astype(np.float32)
    out = causal_mean(x, 5)
    for i in (0, 3, 20, 49):
        np.testing.assert_allclose(out[i], x[max(0, i - 4):i + 1].mean(axis=0), rtol=1e-4, atol=1e-5)
    # cambiare il futuro non modifica il passato
    y = x.copy()
    y[30:] += 100
    np.testing.assert_allclose(causal_mean(y, 5)[:30], out[:30], rtol=1e-5, atol=1e-5)


def test_context_ops_shapes_and_unknown_op():
    x = np.ones((100, 29), np.float32)
    assert apply_context(x, ()).shape == (100, 29)
    out = apply_context(x, (("mean", 10), ("detrend", 50)))
    assert out.shape == (100, 87)
    np.testing.assert_allclose(out[:, 58:], 0, atol=1e-6)  # costante: nessuna deriva
    with pytest.raises(ValueError):
        apply_context(x, (("median", 10),))


def test_preprocessor_tames_heavy_tails_better_than_minmax():
    x = heavy_tailed()
    z = Preprocessor.fit(x)(x)
    assert np.abs(z).max() < 12  # le code sono compresse (arcsinh)
    np.testing.assert_allclose(z.mean(axis=0), 0, atol=0.05)
    np.testing.assert_allclose(z.std(axis=0), 1, atol=0.05)
    minmax = (x - x.min(0)) / (x.max(0) - x.min(0))
    assert np.median(minmax) < 0.05  # min-max schiaccia quasi tutto vicino a 0


def test_preprocessor_roundtrip_and_dimensions():
    x = heavy_tailed(500)
    p = Preprocessor.fit(x, (("mean", 30), ("detrend", 1800)))
    assert p.n_base == 29 and p.n_features == 87
    q = Preprocessor.from_dict(p.to_dict())
    assert q.context == p.context
    np.testing.assert_allclose(q(x), p(x), rtol=1e-5, atol=1e-5)
    assert p(x, context=False).shape == (500, 29)


def test_preprocessor_is_causal_for_the_whole_pipeline():
    """Modificare il futuro non cambia le feature gia' calcolate (niente fughe di dati)."""
    x = heavy_tailed(600)
    p = Preprocessor.fit(x[:300], (("mean", 30), ("detrend", 100)))
    a = p(x)
    y = x.copy()
    y[400:] *= 50
    np.testing.assert_allclose(p(y)[:400], a[:400], rtol=1e-4, atol=1e-4)


# ------------------------------------------------------------- AUC / calibrazione
def test_auc_known_values():
    pos = np.array([1, 1, 0, 0], dtype=bool)
    assert pipeline.auc_score(np.array([0.9, 0.8, 0.2, 0.1]), pos) == 1.0
    assert pipeline.auc_score(np.array([0.1, 0.2, 0.8, 0.9]), pos) == 0.0
    assert pipeline.auc_score(np.array([0.5, 0.5, 0.5, 0.5]), pos) == 0.5
    assert pipeline.auc_score(np.zeros(4), np.zeros(4, dtype=bool)) is None  # manca la classe positiva


def test_calibration_fixes_a_biased_classifier():
    rng = np.random.default_rng(0)
    truth = np.array([0] * 900 + [1] * 100)
    # punteggi separabili ma con la classe pre-ictale sistematicamente sottostimata
    scores = np.zeros((1000, 3))
    scores[:, 0] = rng.normal(0.0, 1, 1000) + np.where(truth == 0, 2.5, -0.5)
    scores[:, 1] = rng.normal(0.0, 1, 1000) + np.where(truth == 1, 2.5, -0.5) - 6.0
    scores[:, 2] = -10
    before = (scores.argmax(1) == 1)[truth == 1].mean()
    bias = pipeline.calibrate(scores, truth, "prediction")
    after = ((scores + bias).argmax(1) == 1)[truth == 1].mean()
    assert before < 0.1 and after > 0.7
    assert bias[0] == 0  # l'interictale e' il riferimento


def test_calibration_without_positives_is_neutral():
    scores = np.random.default_rng(0).normal(size=(200, 3))
    bias = pipeline.calibrate(scores, np.zeros(200, dtype=int), "none")
    np.testing.assert_array_equal(bias, 0)
