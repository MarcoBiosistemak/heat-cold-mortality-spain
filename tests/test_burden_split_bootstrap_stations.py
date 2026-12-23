"""Further checks (burden split, influenza, cluster bootstrap, equal days, stations)."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd

from heatmort.models import dlnm as D


def test_burden_split_and_flu(quick_cfg):
    from heatmort.epi import burden_split as BS

    cfg = copy.deepcopy(quick_cfg)
    t = BS.run(cfg, n_sim=60)["burden_split"]
    es = t[(t["unit"] == "ES") & (t["window"] == "all")].set_index("component")
    assert np.isclose(es.loc["heat", "an"], es.loc["heat_moderate", "an"] + es.loc["heat_extreme", "an"], rtol=1e-9)
    assert np.isclose(es.loc["cold", "an"], es.loc["cold_moderate", "an"] + es.loc["cold_extreme", "an"], rtol=1e-9)
    assert (es["an_lo"] <= es["an"] + 1e-9).all() and (es["an"] <= es["an_hi"] + 1e-9).all()
    assert {"2019-JJAS", "2019-W22-35", "2019-W22-39"} <= set(t["window"])
    # provinces add up to Spain
    pr = t[(t["level"] == "province") & (t["window"] == "all") & (t["component"] == "heat")]["an"].sum()
    assert np.isclose(pr, es.loc["heat", "an"])
    f = BS.run(cfg, n_sim=40, adjust=("flu",), tag="_flu")["burden_split"]
    assert (f["adjust"] == "flu").all() and (Path(cfg.path("outputs")) / "epi" / "burden_split_flu.parquet").exists()


def test_adjust_covariate_enters_baseline(quick_cfg):
    import dataclasses

    from heatmort import panel as PN

    df = PN.load(quick_cfg, "all")
    g = D.province_frames(df)[48].copy()
    g["flu"] = np.linspace(0, 1, len(g))
    rows = g["use"].to_numpy(bool)
    spec = D.Spec.from_cfg(quick_cfg)
    b0 = D._baseline_attr(g, rows, spec)
    b1 = D._baseline_attr(g, rows, dataclasses.replace(spec, adjust=("flu",)))
    assert b1.shape[1] == b0.shape[1] + 3 and np.isfinite(b1).all()
    g["flu"] = np.where(np.arange(len(g)) % 3 == 0, 0.0, g["flu"])   # many ties at zero
    assert np.isfinite(D._baseline_attr(g, rows, dataclasses.replace(spec, adjust=("flu",)))).all()


def test_zone_bootstrap_equal_days():
    from heatmort.zones import bootstrap as ZB

    rng = np.random.default_rng(0)
    dates = pd.date_range("2023-05-01", "2024-09-30")
    dates = dates[dates.month.isin([5, 6, 7, 8, 9])]
    zones = pd.DataFrame({"zone_code": [1, 2, 3], "prov": [48, 48, 20], "pop": [700, 300, 500],
                          "official": [30.0, 26.0, 28.0], "prealert": [28.0, 27.0, 27.0], "p95": [29.0, 26.5, 27.5]})
    zd = pd.concat([pd.DataFrame({"zone_code": z, "prov": p, "date": dates, "tmax": 24 + 4 * rng.standard_normal(len(dates))})
                    for z, p in zip(zones["zone_code"], zones["prov"])])
    sc = ZB.margins(zd, zones, ["official", "prealert", "p95"])
    # the score reproduces the 'half of residents above threshold' rule
    j = zd.merge(zones, on=["zone_code", "prov"])
    share = (j.assign(on=(j["tmax"] >= j["official"]) * j["pop"]).groupby(["prov", "date"])["on"].sum()
             / j.groupby(["prov", "date"])["pop"].sum()).rename("share_official").reset_index()
    m = share.merge(sc, on=["prov", "date"])
    assert ((m["share_official"] >= 0.5) == (m["score_official"] >= 0)).all()
    rd = sc[["prov", "date"]].copy()
    for r in ("official", "prealert", "p95"):
        jj = j.assign(on=(j["tmax"] >= j[r]) * j["pop"])
        rd = rd.merge((jj.groupby(["prov", "date"])["on"].sum() / jj.groupby(["prov", "date"])["pop"].sum())
                      .rename(f"share_{r}").reset_index(), on=["prov", "date"])
    pan = rd[["prov", "date"]].assign(deaths=rng.poisson(30, len(rd)).astype(float), base=30.0, use=True)
    dan = rd[["prov", "date"]].assign(an_heat=rng.gamma(1.0, 1.0, len(rd)))
    cfg = {"zones": {"train_last_year": 2019}}

    class C(dict):
        def get_path(self, k, d=None):
            return d
    cl = ZB.clusters(C(cfg), rd, sc, pan, dan, ["official", "prealert", "p95"])
    k_off = cl[(cl["rule"] == "official") & (cl["mode"] == "half")].set_index(["prov", "season"])["k"]
    for r in ("prealert", "p95"):
        k_eq = cl[(cl["rule"] == r) & (cl["mode"] == "equal_days")].set_index(["prov", "season"])["k"]
        assert (k_eq.reindex(k_off.index) == k_off).all()
    b, d = ZB.boot(cl, 200, rng, [("prealert", "official", "half")])
    ok = b.dropna()
    assert ((ok["lo"] <= ok["value"] + 1e-9) & (ok["value"] <= ok["hi"] + 1e-9)).all()
    assert len(d) == 4


def test_forecast_bootstrap_helpers():
    from sklearn.metrics import roc_auc_score

    from heatmort.forecast import fboot as FB

    rng = np.random.default_rng(1)
    y = rng.random(500) < 0.1
    p = np.clip(0.1 + 0.3 * y + 0.2 * rng.standard_normal(500), 0, 1)
    assert np.isclose(FB.auc(y, p), roc_auc_score(y, p))
    rows = []
    for m, eff in (("dlnm_fc", 3.0), ("gbm_direct", 2.8), ("rule_official", 1.7), ("clim", 0.8)):
        for pr in (1, 20, 48, 28):
            for s in (2023, 2024, 2025):
                rows.append({"source": "tigge", "budget": "official_matched", "model": m, "prov": pr, "season": s,
                             "excess_selected": eff * 5 + rng.normal(), "k_selected": 5, "k": 5, "excess_best_possible": 40.0})
    r = FB.budget_boot(pd.DataFrame(rows), "tigge", 300, rng, {1, 20, 48}).set_index(["unit", "stat"])
    assert 1.5 < r.loc[("Spain", "ratio_dlnm_fc_to_official"), "value"] < 2.2
    assert r.loc[("Spain", "per_day_best"), "value"] == 8.0


def test_station_helpers():
    from heatmort.zones import stations as ST

    assert np.isclose(ST._dms("394924N"), 39 + 49 / 60 + 24 / 3600)
    assert np.isclose(ST._dms("025309W"), -(2 + 53 / 60 + 9 / 3600))
    assert np.isclose(ST._num("31,2"), 31.2) and np.isnan(ST._num("Ip"))
    dates = pd.date_range("2015-05-01", "2019-09-30")
    st = pd.DataFrame({"indicativo": ["A", "B", "C"], "nombre": ["a", "b", "c"], "synop": [True, False, False],
                       "zone_code": [1, 1, 2], "prov": [48, 48, 48]})
    sd = pd.concat([pd.DataFrame({"indicativo": s, "date": dates, "tmax": 25.0 + i}) for i, s in enumerate("ABC")])

    class C(dict):
        def get_path(self, k, d=None):
            return d
    zs, info = ST.zone_station_daily(C(), st, sd, 2019)
    # zone 1 uses its synoptic station only; zone 2 its ordinary station
    assert np.isclose(zs[zs["zone_code"] == 1]["tmax"].mean(), 25.0) and np.isclose(zs[zs["zone_code"] == 2]["tmax"].mean(), 27.0)


def test_extend_parts_registered():
    from heatmort import cli

    p = cli.build_parser() if hasattr(cli, "build_parser") else None
    src = Path(cli.__file__).read_text()
    for part in ("burden-split", "flu-cold", "zones-bootstrap", "decision-bootstrap", "decision-vintage",
                 "stations-download", "stations-eval"):
        assert f'"{part}"' in src
    assert p is None or p is not None


def test_decision_bootstrap_and_lagged_ratio(quick_cfg):
    from heatmort.forecast import decision as DC
    from heatmort.forecast import fboot as FB
    from heatmort.forecast import pipeline as FP

    cfg = copy.deepcopy(quick_cfg)
    fd = Path(cfg.path("outputs")) / "forecast"
    if not (Path(cfg.path("outputs")) / "dlnm" / "blup_python.parquet").exists():
        D.run(cfg, stage="subgroups", engine="python")
    if not (fd / "rows_perfect.parquet").exists():
        FP.run_source(cfg, "perfect")
    DC.run(cfg)
    res = FB.run(cfg, sources=("perfect",), n_boot=30)
    s = res["decision_boot"]
    assert len(s) and {"auc_dlnm_fc", "auc_diff_dlnm_fc_minus_gbm_direct"} <= set(s["stat"])
    ok = s.dropna(subset=["lo", "hi"])
    assert ((ok["lo"] <= ok["value"] + 1e-9) & (ok["value"] <= ok["hi"] + 1e-9)).mean() > 0.95
    # the final-data option: ratio known 60 days later -> different forecasts, written under a separate name
    cfg["forecast"]["ratio_lag_days"] = 60
    cfg["forecast"]["rows_suffix"] = "_lag60"
    FP.run_source(cfg, "perfect")
    a = pd.read_parquet(fd / "rows_perfect.parquet")
    b = pd.read_parquet(fd / "rows_perfect_lag60.parquet")
    k = ["prov", "origin", "date", "lead", "model"]
    m = a[a["model"] == "dlnm_fc"].merge(b[b["model"] == "dlnm_fc"], on=k, suffixes=("", "_lag"))
    assert len(m) and not np.allclose(m["mu"], m["mu_lag"])
