"""Has the population's sensitivity to temperature changed over time (adaptation)?

The two-stage DLNM is fitted separately on each period of ``epi.periods`` (default 2015–2019 vs 2023–2025, the
COVID years between them excluded). For every province the risk is compared at the SAME temperatures — the
province's P99 (heat) and P1 (cold) over all usable days — each relative to that period's own optimum (MMT):
  difference = log RR(later) − log RR(earlier), SE = sqrt(SE² + SE²) (independent periods), z-test;
  pooled across provinces (REML) and per autonomous community; MMT and its percentile per period; heat and cold
  attributable fractions per period (Spain).
A positive heat difference = more heat-sensitive in the later period; negative = less (adaptation).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .. import panel as PN
from .. import provinces as P
from ..models import dlnm as D
from ..utils import get_logger
from . import associations as A
from . import risk

log = get_logger("epi.temporal")


def _rows(blup: pd.DataFrame) -> pd.DataFrame:
    b = blup.copy()
    for c in ("blup", "blup_vcov", "knots", "boundary", "pcts"):
        b[c] = b[c].map(lambda v: np.asarray(v, float))
    b["prov"] = b["prov"].astype(int)
    return b.set_index("prov")


def run(cfg, subgroup: str = "all") -> dict[str, pd.DataFrame]:
    periods = [tuple(int(v) for v in p) for p in (cfg.get_path("epi.periods", None) or [[2015, 2019], [2023, 2025]])]
    df = PN.load(cfg, subgroup)
    spec = D.Spec.from_cfg(cfg)
    preds = list(cfg["dlnm"]["meta_predictors"])
    fits, totals = {}, []
    for a, b in periods:
        d = df.copy()
        d["use"] = d["use"] & d["year"].between(a, b)
        yrs = d.loc[d["use"], "year"].nunique()
        if yrs < 2 or d.loc[d["use"], "prov"].nunique() < 2:
            log.info("period %d-%d: %d usable years in the data, skipped", a, b, yrs)
            continue
        res = D.two_stage(d, spec, preds, np.random.default_rng(int(cfg.get("seed", 1))), subgroup=subgroup,
                          extra=D._extra_predictors(d), n_sim=int(cfg.get_path("dlnm.sensitivity_n_sim", 300)), with_periods=False)
        fits[f"{a}-{b}"] = _rows(res["blup"])
        t = res["totals"]
        totals.append(t[(t["prov"] == "ES") & t["component"].isin(["heat", "cold"])].assign(period_fit=f"{a}-{b}", years_used=yrs))
    if len(fits) < 2:
        return {}
    labels = list(fits)
    ref_pct = {}
    for p, g in df[df["use"]].groupby("prov"):
        x = g["tmean"].dropna().to_numpy(float)
        if len(x):
            ref_pct[int(p)] = (float(np.percentile(x, 99)), float(np.percentile(x, 1)))
    rows = []
    e, l_ = labels[0], labels[-1]
    for p in sorted(set(fits[e].index) & set(fits[l_].index)):
        if p not in ref_pct:
            continue
        rec = {"prov": p, "province": P.name(p), "ccaa": P.ccaa_map().get(p), "t_p99": ref_pct[p][0], "t_p1": ref_pct[p][1]}
        for lab in (e, l_):
            r = fits[lab].loc[p]
            rec[f"mmt_{lab}"] = float(r["mmt"])
            rec[f"mmt_pct_{lab}"] = float(r["mmt_pct"])
            for name, x in (("heat", ref_pct[p][0]), ("cold", ref_pct[p][1])):
                lr, se = risk.lrr_with_se(r, x)
                rec[f"lrr_{name}_{lab}"], rec[f"se_{name}_{lab}"] = lr, se
                rec[f"rr_{name}_{lab}"] = float(np.exp(lr))
        for name in ("heat", "cold"):
            d_ = rec[f"lrr_{name}_{l_}"] - rec[f"lrr_{name}_{e}"]
            s_ = float(np.hypot(rec[f"se_{name}_{l_}"], rec[f"se_{name}_{e}"]))
            rec[f"diff_log_{name}"], rec[f"diff_se_{name}"] = d_, s_
            rec[f"rr_ratio_{name}"] = float(np.exp(d_))
            rec[f"p_{name}"] = float(2 * stats.norm.sf(abs(d_ / s_))) if s_ > 0 else np.nan
        rows.append(rec)
    prov = pd.DataFrame(rows)
    summ = []
    for level, groups in (("spain", [("ES", prov)]), ("ccaa", list(prov.groupby("ccaa")))):
        for unit, g in groups:
            for name in ("heat", "cold"):
                pr = A.pool(pd.DataFrame({"log_est": g[f"diff_log_{name}"], "se": g[f"diff_se_{name}"]}))
                pe = A.pool(pd.DataFrame({"log_est": g[f"lrr_{name}_{e}"], "se": g[f"se_{name}_{e}"]}))
                pl = A.pool(pd.DataFrame({"log_est": g[f"lrr_{name}_{l_}"], "se": g[f"se_{name}_{l_}"]}))
                summ.append({"level": level, "unit": unit, "component": name, "period_early": e, "period_late": l_,
                             "rr_early": np.exp(pe["log_est"]), "rr_late": np.exp(pl["log_est"]),
                             "rr_ratio_late_vs_early": np.exp(pr["log_est"]),
                             "lo": np.exp(pr["log_est"] - 1.96 * pr["se"]), "hi": np.exp(pr["log_est"] + 1.96 * pr["se"]),
                             "p": float(2 * stats.norm.sf(abs(pr["log_est"] / pr["se"]))) if pr["se"] and pr["se"] > 0 else np.nan,
                             "i2": pr["i2"], "n_prov": pr["n"],
                             "mmt_pct_early": float(g[f"mmt_pct_{e}"].median()), "mmt_pct_late": float(g[f"mmt_pct_{l_}"].median())})
    out = {"temporal_province": prov, "temporal_summary": pd.DataFrame(summ)}
    if totals:
        out["temporal_af"] = pd.concat(totals, ignore_index=True)
    return out
