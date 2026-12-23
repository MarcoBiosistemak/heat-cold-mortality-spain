"""Analyses: ``heatmort extend --part <part>`` (array parts take $SLURM_ARRAY_TASK_ID).

  zones-static          Meteoalerta zones: municipalities, census cells, populations, Anexo II matching
  zones-exposure        zone daily temperatures from the kept ERA5-Land files (array: one year per task)
  zones-consolidate     all years + zone/province downscaling regressions
  zones-thresholds      two-tier zone thresholds (2015-2019) and their test on 2023-2026
  decision              reliability, value and budget analysis of the mortality forecasts
  episodes              heat-wave episodes day by day, with what the forecasts said before them
  bulletin              daily bulletin (retro from TIGGE or live from ECMWF open data)
  mechanisms            learned vs true curves of tree models (array: replicate chunks)
  weekly                weekly-aggregation experiment (array: lag profile x replicate chunk)
  precision             precision vs years of data (array: number of years)
  multiverse            specification curve (array: chunks of specifications)
  consolidate           merge the array parts of mechanisms, weekly, precision, multiverse
  summary               outputs/summary_of_analyses.json (key numbers, for checking a run)
Further checks:
  burden-split          heat/cold deaths on extreme vs moderate days, summer windows of published studies
  flu-cold              the same, adjusted for national influenza activity (WHO FluNet)
  zones-bootstrap       cluster-bootstrap intervals for the alert rules; rules compared at equal alert days
  decision-bootstrap    cluster-bootstrap intervals for forecast AUC, Brier and the equal-budget selection
  decision-vintage      ECMWF forecasts re-levelled only with deaths >= 60 days old, then decision + bootstrap
  stations-download     AEMET daily station maxima 2015-2026 (needs AEMET_API_KEY or ~/.aemet_api_key)
  stations-eval         zone analysis repeated on station temperature
Further checks:
  burden-mmt            heat/cold burden with the optimum fixed at the province's P75 and P90 (higher optimum)
  negctl-burden         burden adjusted for future temperature (negative-control exposure)
  negctl-placebo        deaths 'attributable' to future temperature (what the negative control implies)
  sim-missingness       true burden of unfinished vs finished simulation replicates
  zones-review          plan algorithm, week-block bootstrap, test without 2023, tiers at several risk levels, both series
  decision-review       fixed budget with a threshold-plus-level baseline, heat deaths per day, week-block bootstrap
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import get_logger, write_json

log = get_logger("extend")
PROFILES = ["acute", "short", "spread", "displacement"]


def _m(cfg, k, d):
    return cfg.get_path(f"methods.{k}", d)


def tasks(cfg, part: str) -> list:
    if part == "zones-exposure":
        return list(range(int(cfg["years"]["start"]), int(cfg["years"]["end"]) + 1))
    if part == "mechanisms":
        n, k = int(_m(cfg, "mechanisms.reps", 30)), int(_m(cfg, "mechanisms.reps_per_task", 3))
        return [list(range(i, min(i + k, n))) for i in range(0, n, k)]
    if part == "weekly":
        n, k = int(_m(cfg, "weekly.reps", 20)), int(_m(cfg, "weekly.reps_per_task", 5))
        return [(pr, list(range(i, min(i + k, n)))) for pr in PROFILES for i in range(0, n, k)]
    if part == "precision":
        return list(_m(cfg, "precision.k", [1, 2, 3, 4, 5, 6, 8]))
    if part == "multiverse":
        return list(range(int(_m(cfg, "multiverse.n_chunks", 48))))
    return [None]


def run(cfg, part: str, array_index: int | None = None) -> None:
    T = tasks(cfg, part)
    items = T if array_index is None else [T[array_index]]
    if part == "zones-static":
        from .zones import meteoalerta as MA

        print(json.dumps({k: v for k, v in MA.run_static(cfg).items() if k != "zones"}, indent=1, default=str)[:4000])
    elif part == "zones-exposure":
        from .zones import exposure as ZE

        for y in items:
            ZE.daily_year(cfg, int(y))
    elif part == "zones-consolidate":
        from .zones import exposure as ZE

        ZE.consolidate(cfg)
    elif part == "zones-thresholds":
        from .zones import thresholds as ZT

        ZT.run(cfg)
    elif part == "decision":
        from .forecast import decision

        decision.run(cfg)
    elif part == "episodes":
        from .epi import episodes

        episodes.run(cfg)
    elif part == "bulletin":
        from .forecast import bulletin

        bulletin.run(cfg)
    elif part == "mechanisms":
        from .methods import mechanisms

        for reps in items:
            mechanisms.run_task(cfg, reps)
    elif part == "weekly":
        from .methods import weekly

        for prof, reps in items:
            weekly.run_task(cfg, prof, reps)
    elif part == "precision":
        from .methods import precision

        for k in items:
            precision.run_task(cfg, int(k))
    elif part == "multiverse":
        from .methods import multiverse

        n = len(T)
        for c in items:
            multiverse.run_task(cfg, int(c), n)
    elif part == "consolidate":
        from .methods import mechanisms, multiverse, precision, weekly

        mechanisms.consolidate(cfg)
        weekly.consolidate(cfg)
        precision.consolidate(cfg)
        multiverse.consolidate(cfg)
    elif part == "burden-split":
        from .epi import burden_split

        burden_split.run(cfg)
    elif part == "flu-cold":
        from .epi import burden_split

        burden_split.run(cfg, adjust=("flu",), tag="_flu")
    elif part == "zones-bootstrap":
        from .zones import bootstrap

        bootstrap.run(cfg)
    elif part == "decision-bootstrap":
        from .forecast import fboot

        fboot.run(cfg)
    elif part == "decision-vintage":
        from .forecast import fboot

        fboot.run_vintage(cfg, int(cfg.get_path("decision.vintage_lag_days", 60)))
    elif part == "stations-download":
        from .zones import stations

        stations.download(cfg)
    elif part == "stations-eval":
        from .zones import stations

        stations.evaluate(cfg)
    elif part == "burden-mmt":
        from .epi import burden_split

        for q in (75, 90):
            burden_split.run(cfg, tag=f"_mmt{q}", mmt_pct=q)
    elif part == "negctl-burden":
        from .epi import burden_split

        burden_split.run(cfg, adjust=("tfut",), tag="_negctl")
    elif part == "negctl-placebo":
        from .validation import review

        review.negative_control_burden(cfg)
    elif part == "sim-missingness":
        from .validation import review

        review.sim_missingness(cfg)
    elif part == "zones-review":
        from .zones import review

        review.run(cfg)
    elif part == "decision-review":
        from .forecast import review

        review.run(cfg)
    elif part == "summary":
        print(json.dumps(summary(cfg), indent=1, default=str))
    else:
        raise ValueError(part)


def _read(cfg, rel):
    f = Path(cfg.path("outputs")) / rel
    return pd.read_parquet(f) if f.exists() else None


def summary(cfg) -> dict:
    """Key numbers of output that exists (missing ones are reported as missing)."""
    s: dict = {"missing": []}

    def need(name, df):
        if df is None or not len(df):
            s["missing"].append(name)
            return False
        return True

    zt = _read(cfg, "zones/zone_tiers.parquet")
    if need("zones/zone_tiers", zt):
        s["zones"] = {"n": int(len(zt)), "official_matched": int(zt["official"].notna().sum()),
                      "prealert_reached": int(zt.get("prealert_reached", pd.Series(dtype=bool)).fillna(False).sum()),
                      "alert_reached": int(zt.get("alert_reached", pd.Series(dtype=bool)).fillna(False).sum()),
                      "median_pct_official": float(zt["pct_official"].median()) if "pct_official" in zt else None,
                      "median_pct_prealert": float(zt["pct_prealert"].median()) if "pct_prealert" in zt else None}
    sm = _read(cfg, "zones/rule_summary.parquet")
    if need("zones/rule_summary", sm):
        s["zone_rules_test"] = sm[(sm["period"] == "test") & (sm["mode"] == "half")].round(3).to_dict("records")
    ds = _read(cfg, "forecast/decision_scores.parquet")
    if need("forecast/decision_scores", ds):
        s["decision"] = ds[(ds["lead_group"] == "1-3")][["source", "model", "event", "unit", "n", "brier", "rel", "res", "bss_clim", "auc"]].round(4).to_dict("records")
    db = _read(cfg, "forecast/decision_budget.parquet")
    if need("forecast/decision_budget", db):
        g = db.groupby(["source", "model", "budget"])[["excess_selected", "excess_best_possible"]].sum()
        s["budget"] = (g["excess_selected"] / g["excess_best_possible"]).round(3).reset_index(name="share_of_best").to_dict("records")
    ep = _read(cfg, "epi/episodes.parquet")
    if need("epi/episodes", ep):
        b = ep[ep["prov"].isin(cfg["basque"]["provinces"])]
        s["episodes"] = {"n": int(len(ep)), "n_basque": int(len(b)), "basque": b[["episode", "start", "end", "days", "tmax_peak", "excess", "oe",
                                                                                   "heat_an", "heat_an_lo", "heat_an_hi"]].round(2).astype(str).to_dict("records")}
    for name in ("methods/tree_decomposition", "methods/weekly", "methods/precision_fit", "methods/multiverse"):
        d = _read(cfg, name + ".parquet")
        if need(name, d):
            if name.endswith("tree_decomposition"):
                es = d.groupby("rep")[[c for c in d.columns if c not in ("rep", "prov") and not c.startswith("mmt")]].sum()
                s["tree_decomposition"] = (es.div(es["truth_fwd"], axis=0) - 1).mean().round(3).to_dict()
            elif name.endswith("weekly"):
                d = d.assign(rb_daily=d["daily"] / d["truth"] - 1, rb_weekly=d["weekly"] / d["truth"] - 1,
                             rb_daily_tc=d.get("daily_truecen", np.nan) / d["truth"] - 1,
                             rb_weekly_tc=d.get("weekly_truecen", np.nan) / d["truth"] - 1,
                             rb_ideal=d["ideal_weekly"] / d["truth"] - 1, rb_jensen=-d["jensen_approx"] / d["truth"])
                s["weekly"] = d.groupby("profile")[["rb_daily", "rb_weekly", "rb_daily_tc", "rb_weekly_tc", "rb_ideal", "rb_jensen"]].median().round(3).to_dict()
            elif name.endswith("precision_fit"):
                s["precision_fit"] = d.round(4).to_dict("records")
            else:
                s["multiverse"] = {"n_specs": int(len(d)), "af_heat_es_range": [float(d["af_heat_es"].min()), float(d["af_heat_es"].max())],
                                   "af_heat_es_iqr": [float(d["af_heat_es"].quantile(0.25)), float(d["af_heat_es"].quantile(0.75))],
                                   "af_cold_es_range": [float(d["af_cold_es"].min()), float(d["af_cold_es"].max())],
                                   "main": d[d["is_main"]].round(4).to_dict("records")}
    bdir = Path(cfg.path("outputs")) / "bulletin"
    s["bulletins"] = sorted(p.name for p in bdir.glob("*.html")) if bdir.exists() else []
    write_json(s, Path(cfg.path("outputs")) / "summary_of_analyses.json")
    return s
