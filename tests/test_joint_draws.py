"""Joint coefficient draws across provinces and MMT uncertainty in the attributable-number CIs."""
from __future__ import annotations

import numpy as np
import pandas as pd

from heatmort import panel
from heatmort.models import dlnm, meta


def test_joint_draws_keep_marginals_and_share_beta():
    rng = np.random.default_rng(3)
    m, k = 30, 3
    S = np.array([np.diag(rng.uniform(0.01, 0.05, k)) for _ in range(m)])
    xm = rng.normal(size=(m, 1))
    y = np.array([np.array([1.0, -0.5, 0.3]) + 0.3 * xm[i, 0] + rng.multivariate_normal(np.zeros(k), np.diag([.1, .05, .02]) + S[i])
                  for i in range(m)])
    f = meta.mvmeta(y, S, xm)
    assert f.loading is not None and f.loading.shape == (m, k, len(f.beta))
    n = 40000
    Z = rng.multivariate_normal(np.zeros(len(f.beta)), f.vcov_beta, size=n)
    d0, d1 = dlnm.joint_draws(f, 0, Z, rng), dlnm.joint_draws(f, 1, Z, rng)
    # each province keeps its own BLUP covariance ...
    assert np.allclose(np.cov(d0.T), f.vcov_blup[0], rtol=0.08, atol=2e-4)
    # ... and two provinces covary through the pooled coefficients: A_0 V_beta A_1'
    cross = (d0 - d0.mean(0)).T @ (d1 - d1.mean(0)) / (n - 1)
    assert np.allclose(cross, f.loading[0] @ f.vcov_beta @ f.loading[1].T, rtol=0.15, atol=3e-4)
    assert np.abs(cross).max() > 1e-4


def _es(res, comp):
    t = res["totals"]
    return t[(t["prov"] == "ES") & (t["period"] == "all") & (t["component"] == comp)].iloc[0]


def test_national_intervals_widen_with_joint_draws(quick_cfg):
    df = panel.load(quick_cfg, "all")
    base = dlnm.Spec.from_cfg(quick_cfg)
    assert base.joint_draws and not base.mmt_uncertainty
    mp = ["tmean_avg", "tmean_iqr"]
    w = {}
    pos = {}
    for name, kw in {"indep": dict(joint_draws=False), "joint": {}, "joint_mmt": dict(mmt_uncertainty=True)}.items():
        spec = dlnm.Spec(**{**base.__dict__, **kw})
        res = dlnm.two_stage(df, spec, mp, np.random.default_rng(1), n_sim=400, with_periods=False)
        h = _es(res, "heat")
        assert h["an_lo"] < h["an"] < h["an_hi"]
        w[name] = (h["an_hi"] - h["an_lo"]) / h["an"]
        pos[name] = (h["an"] - h["an_lo"]) / (h["an_hi"] - h["an_lo"])
    # the point estimate does not change, the national interval widens
    assert w["joint"] > w["indep"] * 1.05
    assert w["joint_mmt"] > w["indep"] * 1.05
    # the default (fixed MMT) keeps the estimate near the middle of its interval; the per-draw MMT does not
    assert 0.35 < pos["joint"] < 0.65 and pos["joint_mmt"] < pos["joint"]


def test_blup_table_carries_what_downstream_joint_draws_need(quick_cfg):
    from heatmort.epi import risk

    df = panel.load(quick_cfg, "all")
    spec = dlnm.Spec.from_cfg(quick_cfg)
    res = dlnm.two_stage(df, spec, ["tmean_avg", "tmean_iqr"], np.random.default_rng(1), n_sim=50, with_periods=False)
    b = res["blup"].copy()
    for c in ("blup", "blup_vcov", "blup_loading", "vcov_beta", "knots", "boundary", "pcts"):
        b[c] = b[c].map(lambda v: np.asarray(v, float))
    Z = risk.common_z(b, 20000, 5)
    assert Z is not None
    rng = np.random.default_rng(2)
    d = [risk.joint_row_draws(r, len(Z), rng, Z) for _, r in b.iterrows()]
    k = len(b.iloc[0]["blup"])
    assert np.allclose(np.cov(d[0].T), np.asarray(b.iloc[0]["blup_vcov"]).reshape(k, k), rtol=0.1, atol=1e-4)
    # sums over provinces: positively correlated provinces -> variance of the sum above the independent one
    tot = sum(x[:, 0] for x in d)
    ind = sum(np.asarray(r["blup_vcov"]).reshape(k, k)[0, 0] for _, r in b.iterrows())
    assert tot.var() > ind
    mj, cj = risk.draw_mmt(b.iloc[0], d[0][:500])
    pc = b.iloc[0]["pcts"]
    assert ((mj >= pc[1] - 1e-9) & (mj <= pc[99] + 1e-9)).all() and mj.std() > 0
    # tables (no loading) fall back to independent draws
    assert risk.common_z(b.drop(columns=["blup_loading"]), 10, 1) is None
