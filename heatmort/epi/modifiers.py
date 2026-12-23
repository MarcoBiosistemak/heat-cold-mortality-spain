"""Effect modification: why is heat (or cold) more dangerous in some provinces than in others?

Outcome per province: the stage-1 (province-only, not shrunk) log RR at P99 (heat) and at P1 (cold) vs the
province's minimum-mortality temperature, with its variance. Each candidate modifier (standardised: per 1 SD
across provinces) enters a univariate random-effects meta-regression (REML); reported: ratio of RRs per SD
with 95% CI and p, the share of between-province heterogeneity it explains (R² = 1 − τ²_model/τ²_null) and
the residual I². A pre-specified multivariable model (climate, age structure, urbanisation) follows.
Modifiers: climate (mean temperature, P99, tropical nights), population (share 65+, 80+, urban share, share
of 65+ living in rural cells, elevation of residence) and — when inputs/health_system_indicators.csv is
filled in — health-system and socioeconomic indicators (beds, primary care, spending, income, air
conditioning, living alone...), province-level or autonomous-community level (assigned to its provinces).
With ~50 provinces these are ecological, hypothesis-generating associations; CCAA-level indicators have at
most 19 distinct values (clustered), which the report states.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ..models import meta
from ..utils import get_logger
from . import descriptives, health_system, risk

log = get_logger("epi.modifiers")
BUILTIN = ["tmean", "tmean_p99", "tmean_p1", "tropical_nights_py", "share65", "share80", "urban_share", "rural65_share",
           "resident_elev_m"]
MULTI = ["tmean", "share80", "urban_share"]


def _fit(y, s, X):
    S = (s ** 2)[:, None, None]
    return meta.mvmeta(y[:, None], S, X, method="reml", struct="diag")


def run(cfg) -> dict[str, pd.DataFrame]:
    ind = risk.indicators(cfg)
    if ind is None:
        return {}
    ind = ind[ind["subgroup"] == "all"]
    desc = descriptives.province_table(cfg)
    hs = health_system.indicators_by_province(cfg)
    D = ind.merge(desc, on="prov", how="left", suffixes=("", "_d"))
    mods = [c for c in BUILTIN if c in D and D[c].notna().sum() >= 5]
    if hs is not None and len(hs):
        D = D.merge(hs, on="prov", how="left")
        mods += [c for c in hs.columns if c != "prov" and D[c].notna().sum() >= 5]
    rows = []
    for comp in ("heat", "cold"):
        yc, sc = f"lrr1_{comp}", f"se1_{comp}"
        if yc not in D:
            continue
        base_ok = D[yc].notna() & D[sc].notna() & (D[sc] > 0)
        if base_ok.sum() < 5:
            continue
        for mname in mods:
            ok = base_ok & D[mname].notna()
            if ok.sum() < 5:
                continue
            y, s = D.loc[ok, yc].to_numpy(float), D.loc[ok, sc].to_numpy(float)
            x = D.loc[ok, mname].to_numpy(float)
            if np.std(x) == 0:
                continue
            z = (x - x.mean()) / x.std()
            try:
                f0 = _fit(y, s, None)
                f1 = _fit(y, s, z[:, None])
            except Exception as e:  # noqa: BLE001
                log.warning("meta-regression %s/%s failed: %s", comp, mname, e)
                continue
            b, se = float(f1.beta[1]), float(np.sqrt(f1.vcov_beta[1, 1]))
            tau0, tau1 = float(f0.psi[0, 0]), float(f1.psi[0, 0])
            rows.append({"component": comp, "modifier": mname, "n_prov": int(ok.sum()), "n_distinct": int(np.unique(x).size),
                         "rr_ratio_per_sd": np.exp(b), "lo": np.exp(b - 1.96 * se), "hi": np.exp(b + 1.96 * se),
                         "p": float(2 * stats.norm.sf(abs(b) / se)) if se > 0 else np.nan,
                         "r2_heterogeneity": float(max(0.0, 1 - tau1 / tau0)) if tau0 > 0 else np.nan,
                         "i2_residual": float(f1.i2), "sd_of_modifier": float(x.std()),
                         "source": "health_system_input" if hs is not None and mname in hs.columns else "built-in"})
        # pre-specified multivariable model
        cols = [c for c in MULTI if c in D]
        ok = base_ok & D[cols].notna().all(axis=1)
        if len(cols) >= 2 and ok.sum() >= 3 * len(cols) + 3:
            y, s = D.loc[ok, yc].to_numpy(float), D.loc[ok, sc].to_numpy(float)
            Xm = D.loc[ok, cols].to_numpy(float)
            Xm = (Xm - Xm.mean(0)) / np.where(Xm.std(0) > 0, Xm.std(0), 1)
            try:
                f0 = _fit(y, s, None)
                fm = _fit(y, s, Xm)
                for j, c in enumerate(cols, start=1):
                    b, se = float(fm.beta[j]), float(np.sqrt(fm.vcov_beta[j, j]))
                    rows.append({"component": comp, "modifier": c, "model": "multivariable " + "+".join(cols), "n_prov": int(ok.sum()),
                                 "rr_ratio_per_sd": np.exp(b), "lo": np.exp(b - 1.96 * se), "hi": np.exp(b + 1.96 * se),
                                 "p": float(2 * stats.norm.sf(abs(b) / se)) if se > 0 else np.nan,
                                 "r2_heterogeneity": float(max(0.0, 1 - fm.psi[0, 0] / f0.psi[0, 0])) if f0.psi[0, 0] > 0 else np.nan,
                                 "i2_residual": float(fm.i2), "source": "built-in"})
            except Exception as e:  # noqa: BLE001
                log.warning("multivariable meta-regression (%s) failed: %s", comp, e)
    out = pd.DataFrame(rows)
    if len(out) and "model" in out:
        out["model"] = out["model"].fillna("univariate")
    return {"modifiers": out, "modifier_data": D}
