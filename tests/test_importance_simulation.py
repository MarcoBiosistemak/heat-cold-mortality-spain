"""Grouped permutation importance on the test years, Boudreault-style deviation model, R² three ways, and a
simulation whose truth is the fitted curves (realistic burden)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from heatmort.validation import importance as I


def test_strata_permutation_stays_within_blocks():
    rng = np.random.default_rng(0)
    prov = np.repeat([1, 2], 60)
    month = np.tile(np.repeat([6, 7], 30), 2)
    perm = I.strata_permutation(prov, month, rng)
    assert sorted(perm) == list(range(120)) and not np.array_equal(perm, np.arange(120))
    assert (prov[perm] == prov).all() and (month[perm] == month).all()


def test_grouped_importance_finds_the_signal():
    rng = np.random.default_rng(1)
    n = 3000
    X = pd.DataFrame({"tmean_l0": rng.normal(20, 4, n), "tmean_l1": rng.normal(20, 4, n), "ws_mean_l0": rng.normal(3, 1, n)})
    mu_true = np.exp(2.5 + 0.08 * (X["tmean_l0"] - 20))
    y = rng.poisson(mu_true).astype(float)
    pred = lambda Z: np.exp(2.5 + 0.08 * (Z["tmean_l0"].to_numpy() - 20))           # noqa: E731
    res = I.grouped_importance(X, y, pred, I.column_groups(X.columns), np.ones(n, int), rng.integers(6, 10, n), 1.0, 3, 7)
    r = res.set_index("group")
    assert r.loc["temperature", "dev_increase_pct"] > 5 and abs(r.loc["wind", "dev_increase_pct"]) < 1e-9


def test_deviation_model_importance_and_r2(quick_cfg):
    from heatmort.models import dlnm, ml_runner
    from heatmort.validation import compare, leakage

    dlnm.run(quick_cfg, stage="cv", engine="python")
    for m in ("baseline", "gbm", "gbm_dev"):
        ml_runner.run_cv(quick_cfg, m, 0)
    ca = leakage.cases_audit(quick_cfg)
    assert (ca[(ca["model"] == "gbm_dev") & (ca["fold"] == 0)]["verdict"] == "PASS").all()      # same cases
    tl = I.tasks(quick_cfg)
    assert {"dlnm", "gbm", "gbm_dev"} <= {t["model"] for t in tl}
    for i, t in enumerate(tl):
        if t["fold"] == 0 and t["model"] in ("dlnm", "gbm_dev"):
            I.run_task(quick_cfg, i)
    s = I.summarise(quick_cfg)
    assert {"dlnm_prov", "dlnm_blup", "gbm_dev"} <= set(s["model"])
    t = s.set_index(["model", "group"])
    assert t.loc[("dlnm_blup", "temperature"), "rank"] == 1 and t.loc[("dlnm_blup", "temperature"), "dev_increase_pct"] > 1
    assert ("gbm_dev", "season / calendar") not in t.index or t.loc[("gbm_dev", "season / calendar"), "dev_increase_pct"] == 0
    p = compare.cv_tables(quick_cfg)["pooled"].set_index("model")
    assert {"r2", "r2_pooled", "r2_dev"} <= set(p.columns)
    assert (p["r2_pooled"] > p["r2"]).all() and (p["r2_dev"] < p["r2"]).all()                    # pooled R² is inflated
    assert p.loc["dlnm_blup", "r2_dev"] > p.loc["baseline", "r2_dev"]


def test_simulation_truth_is_the_fitted_curve(quick_cfg):
    from heatmort.models import dlnm
    from heatmort.validation import simulate as S

    if not (quick_cfg.path("outputs") / "dlnm" / "curves_python.parquet").exists():
        dlnm.run(quick_cfg, stage="subgroups", engine="python")
    df0, pop, mmt, lvl, curves = S._base_panel(quick_cfg)
    assert set(df0["prov"].unique()) <= set(curves)
    df, tot = S.simulate_panel(quick_cfg, df0, pop, mmt, lvl, "dlnm_truth", 11, curves=curves)
    ud = df.loc[df["use"], ["prov", "date"]]
    tr = S.truth_totals(tot, ud, "forw")
    deaths = df.loc[df["use"], "deaths"].sum()
    tot_fit = pd.read_parquet(quick_cfg.path("outputs") / "dlnm" / "totals_python.parquet")
    fit = tot_fit[(tot_fit["prov"].astype(str) == "ES") & (tot_fit["period"] == "all") & (tot_fit["subgroup"] == "all")].set_index("component")
    # the simulated heat burden has the size of the fitted one
    assert tr[("ES", "all", "heat")] / deaths == pytest.approx(float(fit.loc["heat", "af"]), rel=0.35)
