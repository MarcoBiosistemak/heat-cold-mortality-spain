"""The Wu pooling crashed on Hyperion ("Matrix is not positive definite") when a near-singular province
fit returned a non-positive variance for a stratum. Such provinces are now left out of the pooling."""
from __future__ import annotations

import numpy as np

from heatmort.wu import design as W


def _fit(prov, b, v, red, red_v):
    return {"prov": prov, "strata_names": ["CH_2d+"], "strata": np.array([b]), "strata_v": np.array([v]),
            "red": np.asarray(red, float), "red_v": np.asarray(red_v, float)}


def test_pool_strata_skips_nonpositive_and_placeholder_variances():
    rng = np.random.default_rng(1)
    fits = [_fit(p, 0.10 + 0.02 * rng.standard_normal(), 0.01, [0.1, 0.0], np.eye(2) * 0.01) for p in range(1, 9)]
    fits.append(_fit(9, 0.0, -3.0e7, [0.1, 0.0], np.eye(2) * 0.01))        # numerically singular fit
    fits.append(_fit(10, 0.0, 1e6, [0.1, 0.0], np.eye(2) * 0.01))          # stratum absent (placeholder)
    fits.append(_fit(11, np.nan, 0.01, [0.1, 0.0], np.eye(2) * 0.01))
    st = W.pool_strata(fits).set_index("term")
    assert st.loc["CH_2d+", "n_prov"] == 8 and 0.05 < st.loc["CH_2d+", "est"] < 0.15
    assert np.isfinite(st.loc["CH_2d+", "se"]) and st.loc["CH_2d+", "se"] > 0
    single = W.pool_strata([fits[8]])                                       # only a bad province: NaN, no crash
    assert single["n_prov"].iloc[0] == 0 and np.isnan(single["est"].iloc[0])


def test_pool_curve_leaves_out_non_pd_covariances():
    rng = np.random.default_rng(2)
    fits = [_fit(p, 0.1, 0.01, 0.2 + 0.05 * rng.standard_normal(2), np.diag([0.01, 0.02])) for p in range(1, 9)]
    fits.append(_fit(9, 0.1, 0.01, [5.0, -5.0], np.array([[0.01, 0.5], [0.5, 0.01]])))   # not positive definite
    beta, blups = W.pool_curve(fits)
    assert len(blups) == len(fits) and np.all(np.isfinite(beta))
    assert np.allclose(blups[-1], beta)                                     # left out: gets the pooled curve
    assert np.all(np.abs(beta) < 1.0)                                       # the bad province did not pull the pool
