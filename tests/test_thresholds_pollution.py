"""Pollutant associations stay finite when pollutants stop before the deaths do (CAMS ends in 2025), and the
official heat-alert thresholds are evaluated against the local Tmax distribution, the daily relative risk and the
heat-attributable deaths, with data-driven proposals chosen on early years and checked on later ones."""
from __future__ import annotations

import numpy as np
import pandas as pd

from heatmort import panel as PN
from heatmort.models import dlnm as D


def test_pollutant_associations_survive_missing_last_year(quick_cfg):
    from heatmort.epi import associations as A

    df = PN.load(quick_cfg, "all")
    g = D.province_frames(df)[sorted(df["prov"].unique())[0]].copy()
    last = g["date"].dt.year.max()
    for f in ("o3_mda8", "pm25", "pm10", "no2"):
        if f in g:
            g.loc[g["date"].dt.year == last, f] = np.nan
    est, _ = A.province_associations(g, D.Spec.from_cfg(quick_cfg))
    e = pd.DataFrame(est)
    lin = e[e["metric"].str.startswith("rr_iqr") & e["feature"].isin(["o3_mda8", "pm25", "pm10", "no2"])]
    assert len(lin) >= 4
    assert np.isfinite(lin["log_est"]).all() and (lin["log_est"].abs() < 1).all() and np.isfinite(lin["se"]).all()


def test_threshold_evaluation(quick_cfg, tmp_path):
    from heatmort.epi import health_system as HS

    D.run(quick_cfg, stage="subgroups", engine="python")
    provs = sorted(int(p) for p in PN.load(quick_cfg, "all")["prov"].unique())
    pan = PN.load(quick_cfg, "all")
    rows = []
    for p in provs:
        t = pan.loc[(pan["prov"] == p) & pan["date"].dt.month.isin([6, 7, 8]), "tmax"]
        rows += [{"prov": p, "province": "x", "zone": "a", "threshold_tmax_c": round(float(t.quantile(0.95)), 1)},
                 {"prov": p, "province": "x", "zone": "b", "threshold_tmax_c": round(float(t.quantile(0.80)), 1)}]
    f = tmp_path / "thr.csv"
    pd.DataFrame(rows).to_csv(f, index=False)
    quick_cfg["inputs"] = dict(quick_cfg.get("inputs", {}) or {}, heat_alert_thresholds=str(f))
    out = HS.threshold_evaluation(quick_cfg)
    ev, cur, bins = out["thresholds_eval"], out["thresholds_curve"], out["thresholds_rrbins"]
    assert set(ev["prov"]) == set(provs) and (ev["n_zones"] == 2).all()
    assert ev["pct_season_mean"].between(0, 100).all() and (ev["thr_min"] <= ev["thr_mean"]).all()
    for p, c in cur.groupby("prov"):                      # higher threshold: fewer alert days, smaller share captured
        c = c.sort_values("threshold")
        assert (np.diff(c["days_per_year_all"]) <= 1e-9).all()
        assert (np.diff(c["share_heat_an_all"].fillna(0)) <= 1e-9).all()
    # the risk-based proposal really carries RR >= 1.10 on alert days (in the years it was chosen on)
    for _, r in ev.dropna(subset=["proposed_risk"]).iterrows():
        c = cur[(cur["prov"] == r["prov"]) & (cur["threshold"] == r["proposed_risk"])].iloc[0]
        assert c["mean_rr_alert_days_train"] >= 1.10
    assert (bins.groupby("prov")["n_days"].sum() > 300).all()
