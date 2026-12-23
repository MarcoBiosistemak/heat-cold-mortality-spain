"""Same cases for every model, invisible test year (canary tests with a positive control), AutoML /
cross-basis / hybrid challengers, DLNM sensitivity (Janoš specification), period comparison, published benchmark,
leak-free deep-model inputs, inverse-CDF sampling."""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from heatmort import folds as FO


@pytest.fixture(scope="module")
def cfg_small(quick_cfg):
    c = copy.deepcopy(quick_cfg)
    c["models"]["automl"] = dict(c["models"].get("automl", {}), max_iter=4, estimators=["lgbm", "rf"])
    c["dlnm"]["sensitivity_n_sim"] = 60
    return c


def test_canonical_masks_exclude_incomplete_lag_history(cfg_small):
    from heatmort import panel

    df = panel.load(cfg_small, "all")
    f = FO.load(cfg_small)[0]
    tr, te = FO.masks(df, f, 21)
    assert tr.any() and te.any() and not (tr & te).any()
    assert set(df.loc[tr, "year"]) <= set(f["train_years"]) and set(df.loc[te, "year"]) == {f["test_year"]}
    d2 = df.copy()
    first = d2[(d2["prov"] == d2["prov"].iloc[0]) & (d2["year"] == f["test_year"])].index[40]
    d2.loc[first - 3, "tmean"] = np.nan                    # a missing exposure day removes the next 21 days
    _, te2 = FO.masks(d2, f, 21)
    assert te.sum() - te2.sum() >= 18


def test_same_cases_and_invisible_test_year(cfg_small):
    """Every model trains/predicts the canonical cases; scrambling test-year and future data changes no fit; a
    model deliberately trained on the test year is caught."""
    from heatmort.models import dlnm, ml_runner
    from heatmort.validation import leakage

    models = ["dlnm_prov", "dlnm_blup", "baseline", "gbm_cb", "hybrid", "automl"]
    dlnm.run(cfg_small, stage="cv", engine="python")
    for m in models[2:]:
        ml_runner.run_cv(cfg_small, m, 0)
    ca = leakage.cases_audit(cfg_small)
    f0 = ca[ca["fold"] == 0]
    assert set(models) <= set(f0["model"]) and (f0["verdict"] == "PASS").all()
    cfg_small["validation"]["leakage"] = dict(cfg_small["validation"].get("leakage", {}), deep=False)
    out = leakage.canary(cfg_small, fold_id=0, models=models)
    assert out["pass"].all(), out[~out["pass"]].to_string()
    hc = out[out["track"] == "hindcast"]
    real = hc[hc["model"] != leakage.CONTROL]
    assert (real.loc[real["variant"] == "outcomes_scrambled", "max_rel_diff_pred"] == 0).all()
    assert real.loc[real["variant"] == "exposures_scrambled", "same_fit"].all()
    ctl = hc[(hc["model"] == leakage.CONTROL) & (hc["variant"] == "outcomes_scrambled")].iloc[0]
    assert not ctl["same_fit"] and ctl["max_rel_diff_pred"] > 1e-3      # the leak is visible
    fc = out[out["track"] == "forecast"]
    assert set(fc["model"]) >= {"clim", "dlnm_fc", "gbm_direct"} and (fc["max_rel_diff_pred"] <= 1e-7).all()


def test_nb_sample_rows_independent():
    from heatmort import metrics as M

    mu = np.array([5.0, 20.0, 80.0])
    a = M.nb_sample(np.random.default_rng(3), mu, np.array([4.0, np.inf, 9.0]), 50)
    mu2 = mu.copy()
    mu2[2] = 500.0                                          # another row changes ...
    b = M.nb_sample(np.random.default_rng(3), mu2, np.array([4.0, np.inf, 9.0]), 50)
    assert np.array_equal(a[:, :2], b[:, :2])               # ... the draws of the others do not


def test_deep_inputs_have_no_look_ahead(cfg_small, monkeypatch):
    from heatmort import panel
    from heatmort.models import deep

    df = panel.load(cfg_small, "all")
    cut = pd.Timestamp("2017-06-30")
    lf1, st1 = deep.long_frame(cfg_small, [2015, 2016])
    d2 = df.copy()
    late = d2["date"] > cut
    d2.loc[late, "deaths"] = d2.loc[late, "deaths"] * 3 + 50
    d2.loc[d2["year"] >= 2017, "tmean"] = d2.loc[d2["year"] >= 2017, "tmean"] + 5
    monkeypatch.setattr(panel, "load", lambda cfg, sg="all", columns=None: d2)
    lf2, st2 = deep.long_frame(cfg_small, [2015, 2016])
    early = pd.to_datetime(lf1["ds"]) <= cut
    assert np.array_equal(lf1.loc[early, "y"].to_numpy(), lf2.loc[early, "y"].to_numpy())
    pd.testing.assert_frame_equal(st1, st2)                 # static descriptors from the training years only


def test_sensitivity_temporal_benchmark(cfg_small):
    from heatmort.epi import benchmark, temporal
    from heatmort.models import dlnm

    if not (cfg_small.path("outputs") / "dlnm" / "blup_python.parquet").exists():
        dlnm.run(cfg_small, stage="subgroups", engine="python")
    s = dlnm.sensitivity(cfg_small)
    assert {"main", "lag28", "janos_spec", "df_time_6", "df_time_10"} <= set(s["variant"])
    assert (s["af_heat"] > 0).all() and (s.loc[s["variant"] == "lag28", "lag_max"] == 28).all()
    cfg_small["epi"]["periods"] = [[2015, 2016], [2017, 2019]]
    t = temporal.run(cfg_small)
    es = t["temporal_summary"].query("level == 'spain'").set_index("component")
    assert np.isfinite(es["rr_ratio_late_vs_early"]).all() and (es["lo"] <= es["rr_ratio_late_vs_early"]).all()
    b = benchmark.run(cfg_small)["benchmark_published"]
    assert {"main", "main_weekly7", "janos_spec"} <= set(b["estimate"])
    assert b["published"].any() and (b.loc[b["estimate"] == "main", "an"] > 0).all()
    m = b[b["estimate"] == "main"]
    assert (m["lo"] <= m["an"]).all() and (m["an"] <= m["hi"]).all()
