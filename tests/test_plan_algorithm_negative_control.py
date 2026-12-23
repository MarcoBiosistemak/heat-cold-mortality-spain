"""Further checks."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd


class C(dict):
    def get_path(self, k, d=None):
        return d


def test_burden_higher_optimum_and_negative_control(quick_cfg):
    from heatmort.epi import burden_split as BS
    from heatmort.validation import review as RV

    cfg = copy.deepcopy(quick_cfg)
    base = BS.run(cfg, n_sim=40)["burden_split"]
    t75 = BS.run(cfg, n_sim=40, tag="_mmt75", mmt_pct=75)["burden_split"]
    assert (t75["mmt"] == "P75").all() and (Path(cfg.path("outputs")) / "epi" / "burden_split_mmt75.parquet").exists()
    h = lambda t: t[(t["unit"] == "ES") & (t["window"] == "all")].set_index("component")["an"]
    assert np.isfinite(h(t75)).all() and np.isfinite(h(base)).all()
    neg = BS.run(cfg, n_sim=40, adjust=("tfut",), tag="_negctl")["burden_split"]
    assert (neg["adjust"] == "tfut").all() and np.isfinite(h(neg)).all()
    pl = RV.negative_control_burden(cfg, n_draw=50)
    es = pl[pl["prov"] == "ES"].iloc[0]
    assert np.isfinite(es["placebo_heat"]) and es["placebo_heat_lo"] <= es["placebo_heat_hi"]


def test_plan_score_algorithm():
    from heatmort.zones import review as ZR

    dates = pd.date_range("2024-07-01", periods=6)
    zd = pd.DataFrame({"zone_code": 1, "prov": 48, "date": dates, "tmax": [30, 33, 34, 30, 30, 30.0]})
    s = ZR.plan_score(zd, pd.Series({1: 32.0})).set_index("date")["S"]
    # day 1: max(30-32,0)+max(33-32,0)+max(34-32,0) = 3; day 2: 1+2+0 = 3; day 3: 2; day 4: 0
    assert np.allclose(s.iloc[:4].to_numpy(), [3, 3, 2, 0]) and np.isnan(s.iloc[-1])


def test_zones_review_block_bootstrap():
    from heatmort.zones import review as ZR

    rng = np.random.default_rng(0)
    dates = pd.date_range("2023-05-01", "2025-09-30")
    dates = dates[dates.month.isin([5, 6, 7, 8, 9])]
    tz = pd.DataFrame({"zone_code": [1, 2, 3], "prov": [48, 48, 20], "pop": [700, 300, 500], "official": [30.0, 26.0, 28.0],
                       "prealert": [28.0, 27.0, 27.0], "alert": [32.0, 30.0, 31.0], "p95": [29.0, 26.5, 27.5]})
    zd = pd.concat([pd.DataFrame({"zone_code": z, "prov": p, "date": dates, "tmax": 25 + 4 * rng.standard_normal(len(dates))})
                    for z, p in zip(tz["zone_code"], tz["prov"])])
    pdays = ZR.province_days(zd, tz)
    assert {"score_official", "score_plan1", "score_plan2"} <= set(pdays.columns)
    pan = pdays[["prov", "date"]].assign(deaths=rng.poisson(30, len(pdays)).astype(float), base=30.0, use=True)
    dan = pdays[["prov", "date"]].assign(an_heat=rng.gamma(1.0, 1.0, len(pdays)))
    j = ZR.day_table(C(), pdays, pan, dan)
    # equal days: every rule gets the official number of days in each province-season (where it has scores)
    ko = j.groupby(["prov", "season"])["half_official"].sum()
    ke = j.groupby(["prov", "season"])["equal_days_prealert"].sum()
    assert (ke == ko).all()
    # the plan at level >= 1 fires at least as often as the single-day official rule
    assert j["half_plan1"].sum() >= j["half_official"].sum()
    flags = [c for c in j.columns if c.startswith("half_") or c.startswith("equal_days_")]
    b, pt, bs = ZR.block_boot(j, flags, 200, rng)
    ok = b.dropna()
    assert ((ok["lo"] <= ok["value"] + 1e-9) & (ok["value"] <= ok["hi"] + 1e-9)).mean() > 0.95
    d = ZR._diffs(flags, pt, bs, [("prealert", "official", "equal_days"), ("plan1", "official", "half")])
    assert len(d) == 8


def test_decision_review_selection_and_block_bootstrap():
    from heatmort.forecast import review as FR

    rng = np.random.default_rng(2)
    dates = pd.date_range("2023-06-01", "2025-09-30")
    dates = dates[dates.month.isin([6, 7, 8, 9]) & dates.dayofweek.isin([3, 6])]
    rows = []
    for p in (1, 20, 48, 28):
        heat = rng.random(len(dates)) < 0.15
        y = 30 + 8 * heat + rng.normal(0, 3, len(dates))
        level = 1 + 0.1 * rng.standard_normal(len(dates))
        for m in ("dlnm_fc", "gbm_direct", "clim", "rule_official"):
            if m == "rule_official":
                p_ = np.where(heat & (rng.random(len(dates)) < 0.7), 0.8, 0.1)
            elif m == "clim":
                p_ = np.full(len(dates), 0.25)
            else:
                p_ = np.clip(0.2 + 0.5 * heat + 0.1 * rng.standard_normal(len(dates)), 0, 1)
            rows.append(pd.DataFrame({"model": m, "prov": p, "date": dates, "lead": 3, "y": y, "base": 30.0,
                                      "mu": 30.0 * level, "p_e2op": p_, "an_heat_obs": 4.0 * heat}))
    allr = pd.concat(rows, ignore_index=True)
    sel = FR.selected_days(allr)
    k = sel.groupby(["model", "prov", "season"]).size().unstack("model")
    assert (k["dlnm_fc"] == k["rule_official"]).all() and "rule_official_level" in k
    r = FR.block_boot(sel, 200, rng).set_index(["model", "stat"])
    assert r.loc[("best", "excess_per_day"), "value"] >= r.loc[("dlnm_fc", "excess_per_day"), "value"] - 1e-9
    assert ("rule_official_level", "excess_ratio_to_official") in r.index


def test_v044_parts_registered():
    from heatmort import cli

    src = Path(cli.__file__).read_text()
    for part in ("burden-mmt", "negctl-burden", "negctl-placebo", "sim-missingness", "zones-review", "decision-review"):
        assert f'"{part}"' in src
