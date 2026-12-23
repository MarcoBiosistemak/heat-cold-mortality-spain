import numpy as np
import pandas as pd
import pytest

from heatmort import panel
from heatmort.models import dlnm, meta, splines


def test_ns_linear_beyond_boundary_and_crossbasis_reduction():
    b = splines.NS([5, 20, 27], (-2, 32))
    x = np.array([32, 33, 34, 35.0])
    d = np.diff(b(x), axis=0)
    assert np.allclose(d[0], d[1]) and np.allclose(d[1], d[2])
    rng = np.random.default_rng(0)
    t = 15 + 8 * np.sin(np.linspace(0, 20, 500)) + rng.normal(0, 1, 500)
    cb = splines.dlnm_temperature_basis(t)
    CB = cb(t)
    assert CB.shape == (500, 4 * 5) and np.isnan(CB[:21]).all() and np.isfinite(CB[21:]).all()
    theta = rng.normal(size=cb.ncol)
    red = cb.reduce_overall() @ theta
    # cumulative effect of a constant exposure x over all lags equals var(x) @ reduced coef
    xconst = np.full(60, 25.0)
    assert (cb(xconst)[-1] @ theta) == pytest.approx(cb.var(np.array([25.0]))[0] @ red)


def test_mvmeta_recovers_mean():
    rng = np.random.default_rng(2)
    m, k = 40, 3
    psi = np.diag([0.2, 0.1, 0.05])
    S = np.array([np.diag(rng.uniform(0.01, 0.05, k)) for _ in range(m)])
    y = np.array([np.array([1.0, -0.5, 0.3]) + rng.multivariate_normal(np.zeros(k), psi + S[i]) for i in range(m)])
    f = meta.mvmeta(y, S)
    assert np.allclose(f.beta, [1.0, -0.5, 0.3], atol=0.25)
    assert f.blup.shape == (m, k) and np.all(np.linalg.eigvalsh(f.vcov_blup[0]) > 0)
    ff = meta.mvmeta(y[:2], S[:2], method="fixed")
    assert ff.psi.sum() == 0


def test_two_stage_close_to_truth(quick_cfg):
    df = panel.load(quick_cfg, "all")
    spec = dlnm.Spec.from_cfg(quick_cfg)
    res = dlnm.two_stage(df, spec, ["tmean_avg", "tmean_iqr"], np.random.default_rng(1), n_sim=100, with_periods=False)
    truth = pd.read_parquet(quick_cfg.path("interim") / "synthetic_truth.parquet").groupby("prov")["mmt_true"].first()
    b = res["blup"].set_index("prov")
    assert (np.abs(b["mmt"] - truth.loc[b.index]) < 4.0).all()
    tot = res["totals"]
    es = tot[(tot["prov"] == "ES") & (tot["period"] == "all")].set_index("component")
    assert es.loc["heat", "an"] > 0 and es.loc["cold", "an"] > 0
    assert es.loc["heat", "an_lo"] < es.loc["heat", "an"] < es.loc["heat", "an_hi"]
    assert (res["curves"]["rr"] > 0).all()


@pytest.mark.skipif(not dlnm.r_available(), reason="R with dlnm + mixmeta not installed")
def test_r_reference_equals_python_mirror(quick_cfg):
    out = quick_cfg.path("outputs") / "dlnm_rtest"
    rr = dlnm.run_r(quick_cfg, "all", out)
    py = dlnm.run_python(quick_cfg, "all", out)
    br, bp = rr["blup"].set_index("prov"), py["blup"].set_index("prov")
    assert np.allclose(br["mmt"], bp.loc[br.index, "mmt"], atol=0.15)
    assert np.allclose(br["phi"], bp.loc[br.index, "phi"], rtol=1e-4)
    tr = rr["totals"].query("period == 'all' and component in ['heat', 'cold']").set_index(["prov", "component"])["an"]
    tp = py["totals"].query("period == 'all' and component in ['heat', 'cold']").set_index(["prov", "component"])["an"]
    assert np.allclose(tr.sort_index(), tp.loc[tr.sort_index().index], rtol=0.01)
    # the R engine draws jointly too: Spain's interval has the width of the Python mirror's (MC noise allowed)
    def width(t):
        e = t.query("prov == 'ES' and period == 'all' and component == 'heat'").iloc[0]
        return (e["an_hi"] - e["an_lo"]) / e["an"]
    assert width(rr["totals"]) == pytest.approx(width(py["totals"]), rel=0.35)


def test_cv_predictions(quick_cfg):
    from heatmort import folds

    pred = dlnm.cv_predictions(panel.load(quick_cfg, "all"), folds.load(quick_cfg), dlnm.Spec.from_cfg(quick_cfg))
    assert set(pred["model"]) == {"dlnm_prov", "dlnm_blup"}
    assert set(pred["test_year"]) == {2018, 2019}
    r = pred.groupby("model").apply(lambda g: g["y"].sum() / g["mu"].sum())
    assert ((r > 0.85) & (r < 1.15)).all()


@pytest.mark.skipif(not dlnm.r_available(), reason="R with dlnm + mixmeta not installed")
def test_r_joint_draws_with_meta_predictors(tmp_path):
    """with >= 8 provinces the meta-regression has predictors (the real-data case; the 6-province quick
    panel never reaches it). mixmeta orders coefficients predictor-major; earlier code assumed outcome-major and the R
    intervals came out 20-50x too wide. R and the Python mirror must give intervals of the same width."""
    from heatmort import config, folds, synthetic

    provs = [1, 20, 48, 41, 28, 46, 8, 3, 30]
    cfg = config.load(overrides=["provinces=" + str(provs), "years.start=2015", "years.end=2017", "dlnm.n_sim=300"],
                      synthetic=True, data_root=str(tmp_path))
    synthetic.make_quick(cfg)
    folds.write(cfg)
    out = cfg.path("outputs") / "rt"
    rr = dlnm.run_r(cfg, "all", out)
    py = dlnm.run_python(cfg, "all", out)
    assert rr["meta"]["predictors"]                                       # the predictor path is exercised
    for comp in ("heat", "cold"):
        w = {}
        for k, t in (("r", rr["totals"]), ("py", py["totals"])):
            e = t[(t["prov"].astype(str) == "ES") & (t["period"] == "all") & (t["component"] == comp)].iloc[0]
            assert e["an_lo"] < e["an"] < e["an_hi"]
            w[k] = (e["an_hi"] - e["an_lo"]) / e["an"]
        assert w["r"] == pytest.approx(w["py"], rel=0.35), (comp, w)
