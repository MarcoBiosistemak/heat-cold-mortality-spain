"""Intervals for the forecast comparison that respect clustering, and the final-data test.

Intervals: province-seasons (a province's June-September of one year) are resampled with replacement (2,000 cluster
bootstrap replicates), because forecasts for nearby days of one province, and for all provinces in the same heat
wave, are not independent. Reported for forecasts issued 1-3 days ahead:
  * AUC and Brier score of each forecaster for alarm days (E3) and high-mortality days (E2op), and the differences
    DLNM - LightGBM, DLNM - climatology, DLNM - official thresholds;
  * the equal-budget selection (as many alert days as the official thresholds, forecasts 3 days ahead): excess deaths
    per chosen day for each method, the DLNM / official ratio and the DLNM - LightGBM difference.

    heatmort extend --part decision-bootstrap   -> outputs/forecast/decision_boot.parquet

The final-data test reruns the ECMWF forecasts with the re-levelling ratio computed only from deaths at least 60 days
old (MoMo revises the most recent ~60 days), then this bootstrap on those rows (source tigge_lag60):

    heatmort extend --part decision-vintage
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from ..utils import atomic_write_parquet, get_logger
from . import decision as DE

log = get_logger("forecast.fboot")
MODELS = ["dlnm_fc", "gbm_direct", "clim", "rule_official", "rule_prealert"]


def auc(y: np.ndarray, p: np.ndarray) -> float:
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _cluster_index(keys: pd.DataFrame) -> tuple[list[np.ndarray], pd.DataFrame]:
    g = keys.groupby(["prov", "season"]).indices
    cl = pd.DataFrame(list(g.keys()), columns=["prov", "season"])
    return [g[k] for k in g], cl


def scores_boot(allr: pd.DataFrame, n_boot: int, rng, basque: set) -> pd.DataFrame:
    out = []
    a = allr[(allr["lead_group"] == "1-3") & allr["model"].isin(MODELS)].copy()
    a["season"] = pd.to_datetime(a["date"]).dt.year
    for e in ("e3", "e2op"):
        if f"event_{e}" not in a:
            continue
        w = a[a[f"p_{e}"].notna() & a[f"event_{e}"].notna()]
        # one row per (prov, origin, date, lead) with one column per model: the same cases for every model
        wide = w.pivot_table(index=["prov", "origin", "date", "lead", "season"], columns="model", values=f"p_{e}").dropna()
        ev = w.drop_duplicates(["prov", "origin", "date", "lead"]).set_index(["prov", "origin", "date", "lead"])[f"event_{e}"]
        wide = wide.reset_index()
        wide["y"] = ev.reindex(pd.MultiIndex.from_frame(wide[["prov", "origin", "date", "lead"]])).to_numpy().astype(bool)
        for unit, sub in (("Spain", wide), ("Basque Country", wide[wide["prov"].isin(basque)])):
            if sub["y"].sum() < 5:
                continue
            sub = sub.reset_index(drop=True)
            idx, _ = _cluster_index(sub)
            models = [m for m in MODELS if m in sub]
            y = sub["y"].to_numpy()
            P_ = {m: sub[m].to_numpy(float) for m in models}

            def stats(ii):
                yy = y[ii]
                r = {f"auc_{m}": auc(yy, P_[m][ii]) for m in models}
                r.update({f"brier_{m}": float(np.mean((P_[m][ii] - yy) ** 2)) for m in models})
                return r
            pt = stats(np.arange(len(sub)))
            bs = []
            for _ in range(n_boot):
                pick = rng.integers(0, len(idx), len(idx))
                bs.append(stats(np.concatenate([idx[k] for k in pick])))
            bs = pd.DataFrame(bs)
            for k, v in pt.items():
                lo, hi = np.nanquantile(bs[k], [0.025, 0.975])
                out.append({"event": e, "unit": unit, "stat": k, "value": v, "lo": lo, "hi": hi, "n_cases": len(sub),
                            "n_events": int(y.sum()), "n_clusters": len(idx)})
            for a_, b_ in (("dlnm_fc", "gbm_direct"), ("dlnm_fc", "clim"), ("dlnm_fc", "rule_official"), ("gbm_direct", "clim")):
                if a_ in models and b_ in models:
                    d = bs[f"auc_{a_}"] - bs[f"auc_{b_}"]
                    lo, hi = np.nanquantile(d, [0.025, 0.975])
                    out.append({"event": e, "unit": unit, "stat": f"auc_diff_{a_}_minus_{b_}", "value": pt[f"auc_{a_}"] - pt[f"auc_{b_}"],
                                "lo": lo, "hi": hi, "n_cases": len(sub), "n_events": int(y.sum()), "n_clusters": len(idx)})
    return pd.DataFrame(out)


def budget_boot(bud: pd.DataFrame, source: str, n_boot: int, rng, basque: set) -> pd.DataFrame:
    b = bud[(bud["source"] == source) & (bud["budget"] == "official_matched")]
    models = [m for m in ("dlnm_fc", "gbm_direct", "rule_official", "clim", "dlnm_fc_ratio") if m in set(b["model"])]
    out = []
    for unit, sub in (("Spain", b), ("Basque Country", b[b["prov"].isin(basque)])):
        # only the models compared here: a model missing in some provinces (the RR 1.40 tier) must not drop their seasons
        wide = sub[sub["model"].isin(models)].pivot_table(index=["prov", "season"], columns="model", values=["excess_selected", "k_selected"]).dropna()
        if not len(wide):
            continue
        ex, k = wide["excess_selected"], wide["k_selected"]
        best = sub.drop_duplicates(["prov", "season"]).set_index(["prov", "season"])["excess_best_possible"].reindex(wide.index)
        kk = sub[sub["model"] == "rule_official"].set_index(["prov", "season"])["k"].reindex(wide.index)

        def stats(rows):
            r = {f"per_day_{m}": ex[m].iloc[rows].sum() / k[m].iloc[rows].sum() for m in models}
            r["per_day_best"] = best.iloc[rows].sum() / kk.iloc[rows].sum()
            if "rule_official" in models:
                for m in ("dlnm_fc", "gbm_direct"):
                    if m in models:
                        r[f"ratio_{m}_to_official"] = r[f"per_day_{m}"] / r["per_day_rule_official"]
            if "gbm_direct" in models:
                r["diff_dlnm_minus_gbm"] = r["per_day_dlnm_fc"] - r["per_day_gbm_direct"]
            return r
        pt = stats(np.arange(len(wide)))
        bs = pd.DataFrame([stats(rng.integers(0, len(wide), len(wide))) for _ in range(n_boot)])
        for kname, v in pt.items():
            lo, hi = np.nanquantile(bs[kname], [0.025, 0.975])
            out.append({"source": source, "unit": unit, "stat": kname, "value": v, "lo": lo, "hi": hi,
                        "n_clusters": len(wide), "alert_days": float(kk.sum())})
    return pd.DataFrame(out)


def run(cfg, sources=("perfect", "tigge", "tigge_lag60"), n_boot: int | None = None) -> dict[str, pd.DataFrame]:
    n_boot = int(n_boot or cfg.get_path("decision.n_boot", 2000))
    rng = np.random.default_rng(int(cfg.get("seed", 1)) + 11)
    basque = set(int(p) for p in cfg["basque"]["provinces"])
    fdir = Path(cfg.path("outputs")) / "forecast"
    S, B = [], []
    bud_f = fdir / "decision_budget.parquet"
    bud = pd.read_parquet(bud_f) if bud_f.exists() else pd.DataFrame()
    for src in sources:
        allr = DE.assemble(cfg, src)
        if allr is None:
            continue
        S.append(scores_boot(allr, n_boot, rng, basque).assign(source=src))
        if len(bud) and src in set(bud["source"]):
            B.append(budget_boot(bud, src, n_boot, rng, basque))
        log.info("forecast bootstrap: %s done", src)
    res = {"decision_boot": pd.concat(S, ignore_index=True) if S else pd.DataFrame(),
           "decision_budget_boot": pd.concat(B, ignore_index=True) if B else pd.DataFrame()}
    for k, v in res.items():
        atomic_write_parquet(v, fdir / f"{k}.parquet")
    return res


def run_vintage(cfg, lag_days: int = 60) -> None:
    """ECMWF forecasts re-levelled with deaths at least ``lag_days`` old, then the decision analysis and bootstrap."""
    from . import pipeline

    cfg["forecast"]["ratio_lag_days"] = int(lag_days)
    cfg["forecast"]["rows_suffix"] = f"_lag{int(lag_days)}"
    pipeline.run_source(cfg, "tigge")
    cfg["forecast"]["ratio_lag_days"] = 0
    cfg["forecast"]["rows_suffix"] = ""
    DE.run(cfg)
    run(cfg)
