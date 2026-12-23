import numpy as np
import pytest

from heatmort import metrics as M


def test_crps_nb_matches_sample_crps():
    rng = np.random.default_rng(0)
    mu, size = np.array([30.0, 8.0]), np.array([40.0, np.inf])
    y = np.array([35.0, 6.0])
    exact = M.crps_nb(y, mu, size)
    samp = M.nb_sample(rng, mu, size, 20000).T
    approx = M.crps_ensemble(y, samp)
    assert np.allclose(exact, approx, rtol=0.03)


def test_auc_and_delong():
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(1)
    y = rng.uniform(size=400) < 0.25
    s = y * 1.0 + rng.normal(0, 1, 400)
    assert M.auc(y, s) == pytest.approx(roc_auc_score(y, s))
    d = M.auc_delong(y, s)
    assert d["lo"] < d["auc"] < d["hi"]
    p = M.auc_delong_paired(y, s, rng.normal(size=400))
    assert p["diff"] > 0 and p["p"] < 0.01


def test_dm_and_pit():
    rng = np.random.default_rng(2)
    a = rng.normal(1.0, 1, 500)
    b = a + 0.3 + rng.normal(0, 0.2, 500)
    r = M.diebold_mariano(a, b, lag=5)
    assert r["mean_diff"] < 0 and r["p"] < 0.001
    mu = np.full(5000, 20.0)
    y = rng.poisson(mu)
    pit = M.pit_nb(y, mu, np.full(5000, np.inf))
    assert np.abs(M.pit_hist(pit) - 0.1).max() < 0.02
    assert M.interval_coverage(y, mu, np.full(5000, np.inf), 0.9) == pytest.approx(0.9, abs=0.03)


def test_oe_ratio_and_holm():
    r = M.oe_ratio([10, 12, 8], [10, 10, 10])
    assert r["OE"] == pytest.approx(1.0) and r["lo"] < 1 < r["hi"]
    assert np.allclose(M.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
