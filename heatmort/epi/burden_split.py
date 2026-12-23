"""Heat and cold deaths split by how extreme the temperature was, and summer windows that
match published estimates, with joint Monte Carlo intervals.

Components (per province, on its own distribution of daily mean temperature over the usable days):
  heat_extreme   days above P97.5                     (Gasparrini et al. 2015 cut-offs)
  heat_moderate  days between the MMT and P97.5
  heat_p90       days above P90 (a common definition of hot days)
  heat           all days above the MMT (the main result)
  cold_extreme   days below P2.5; cold_moderate: P2.5 to the MMT; cold: all days below the MMT
Windows: whole period, each year, each year's June-September, ISO weeks 22-35 and 22-39 of each year (the windows of the
European weekly studies), and each winter (December-March).

The fit is the main specification (Python engine, the same code as the main analysis); intervals come from the same
joint draws, so moderate + extreme = total draw by draw.

    heatmort extend --part burden-split      -> outputs/epi/burden_split.parquet
    heatmort extend --part flu-cold          -> outputs/epi/burden_split_flu.parquet (adjusted for influenza activity)

Further checks:
    heatmort extend --part burden-mmt        -> burden_split_mmt75.parquet, burden_split_mmt90.parquet: the optimum
                                                replaced by the province's 75th / 90th percentile (higher optimum)
    heatmort extend --part negctl-burden     -> burden_split_negctl.parquet: adjusted for FUTURE temperature (mean of
                                                days t+1..t+7, a negative-control exposure); the change in the heat
                                                burden measures the residual seasonal confounding it captures
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .. import panel as PN
from .. import provinces as P
from ..models import dlnm as D
from ..models import splines
from ..utils import atomic_write_parquet, get_logger

log = get_logger("burden_split")


def windows(dates: pd.Series) -> dict[str, np.ndarray]:
    d = pd.to_datetime(dates)
    iso = d.dt.isocalendar()
    out = {"all": np.ones(len(d), bool)}
    for y in sorted(d.dt.year.unique()):
        yy = (d.dt.year == y).to_numpy()
        out[f"{y}"] = yy
        out[f"{y}-JJAS"] = yy & d.dt.month.isin([6, 7, 8, 9]).to_numpy()
        iy = (iso["year"] == y).to_numpy()
        wk = iso["week"].to_numpy()
        out[f"{y}-W22-35"] = iy & (wk >= 22) & (wk <= 35)
        out[f"{y}-W22-39"] = iy & (wk >= 22) & (wk <= 39)
    wy = np.where(d.dt.month == 12, d.dt.year + 1, d.dt.year)
    for y in sorted(np.unique(wy)):
        out[f"{y}-DJFM"] = (wy == y) & d.dt.month.isin([12, 1, 2, 3]).to_numpy()
    return {k: v for k, v in out.items() if v.any()}


def components(x: np.ndarray, mmt: float) -> dict[str, np.ndarray]:
    p25, p90, p975 = np.nanpercentile(x, [2.5, 90, 97.5])
    heat = x > mmt
    return {"heat": heat, "heat_extreme": x > p975, "heat_moderate": heat & (x <= p975), "heat_p90": x > p90,
            "cold": ~heat, "cold_extreme": x < p25, "cold_moderate": (~heat) & (x >= p25)}


def run(cfg, subgroup: str = "all", n_sim: int | None = None, adjust: tuple = (), tag: str = "",
        mmt_pct: float | None = None) -> dict[str, pd.DataFrame]:
    """``adjust=("flu",)``: the influenza sensitivity analysis (heatmort extend --part flu-cold); ``adjust=("tfut",)``:
    adjusted for future temperature (negative control); ``mmt_pct``: optimum fixed at that percentile of the province's
    temperature instead of the estimated minimum."""
    import dataclasses

    spec = dataclasses.replace(D.Spec.from_cfg(cfg), adjust=tuple(adjust))
    n_sim = spec.n_sim if n_sim is None else int(n_sim)
    df = PN.load(cfg, subgroup)
    if "flu" in adjust:
        from ..data import flu

        if cfg.synthetic:
            dd = pd.DataFrame({"date": pd.to_datetime(df["date"].unique())})
            doy = dd["date"].dt.dayofyear.to_numpy()
            dd["flu"] = np.clip(np.cos(2 * np.pi * (doy - 20) / 365.25), 0, None) * 0.3
        else:
            dd = flu.daily(cfg)
        df = df.merge(dd, on="date", how="left")
        log.info("influenza covariate: %.1f%% of panel days covered", 100 * df["flu"].notna().mean())
    if "tfut" in adjust:
        from ..validation.checks import future_mean

        k = int(cfg.get_path("validation.negative_control_lead", 7))
        parts = []
        for p_, g_ in df.groupby("prov"):   # on a complete daily grid, so that t+1..t+k are calendar days
            s_ = g_.set_index("date")[spec.exposure].sort_index()
            s_ = s_.reindex(pd.date_range(s_.index.min(), s_.index.max(), freq="D"))
            parts.append(pd.DataFrame({"prov": p_, "date": s_.index, "tfut": future_mean(s_.to_numpy(float), k)}))
        df = df.merge(pd.concat(parts, ignore_index=True), on=["prov", "date"], how="left")
        log.info("future-temperature covariate (mean of days t+1..t+%d): %.1f%% of panel days covered", k, 100 * df["tfut"].notna().mean())
    rng = np.random.default_rng(int(cfg.get("seed", 1)))
    frames = D.province_frames(df)
    s1 = [r for r in (D.fit_stage1(g, spec) for g in frames.values()) if r is not None]
    fit, _ = D.run_meta(s1, list(cfg["dlnm"]["meta_predictors"]), D._extra_predictors(df))
    joint = bool(spec.joint_draws) and getattr(fit, "loading", None) is not None
    Z = rng.multivariate_normal(np.zeros(len(fit.beta)), fit.vcov_beta, size=n_sim, method="svd") if joint else None
    ccaa = P.ccaa_map()
    acc: dict = {}
    deaths: dict = {}
    for i, s in enumerate(s1):
        b, V = fit.blup[i], fit.vcov_blup[i]
        g = frames[s.prov]
        mmt = D.find_mmt(s, b, spec) if mmt_pct is None else float(np.nanpercentile(g.loc[g["use"].astype(bool), spec.exposure], mmt_pct))
        sims = D.joint_draws(fit, i, Z, rng) if joint else rng.multivariate_normal(b, V, size=n_sim, method="svd")
        var = splines.NS(s.knots, s.boundary, intercept=False)
        x = g[spec.exposure].to_numpy(float)
        y = g["deaths"].to_numpy(float)
        use = g["use"].to_numpy(bool)
        fwd = D.forward_mean(np.where(use, y, np.nan), spec.L)
        Bx = var(x) - var(np.array([mmt]))
        ok = use & np.isfinite(Bx).all(axis=1) & np.isfinite(fwd)
        Bx, fwd, x, y, dates = Bx[ok], fwd[ok], x[ok], y[ok], g["date"].to_numpy()[ok]
        an_pt = (1 - np.exp(-(Bx @ b))) * fwd
        an_sim = (1 - np.exp(-(Bx @ sims.T))).T * fwd[None, :]
        comps = components(x, mmt)
        cc = ccaa.get(int(s.prov), "?")
        for w, wm in windows(pd.Series(dates)).items():
            dsum = float(np.nansum(y[wm]))
            for unit in (str(s.prov), "ES", cc):
                deaths[(unit, w)] = deaths.get((unit, w), 0.0) + dsum
            for c, cm in comps.items():
                m = wm & cm
                pt, sv = float(an_pt[m].sum()), an_sim[:, m].sum(axis=1)
                for unit in (str(s.prov), "ES", cc):
                    k = (unit, w, c)
                    if k in acc:
                        acc[k][0] += pt
                        acc[k][1] = acc[k][1] + sv
                    else:
                        acc[k] = [pt, sv.copy()]
        log.info("burden split: province %s done", s.prov)
    rows = []
    for (unit, w, c), (pt, sv) in acc.items():
        lo, hi = np.quantile(sv, [0.025, 0.975])
        dd = deaths.get((unit, w), np.nan)
        rows.append({"unit": unit, "window": w, "component": c, "an": pt, "an_lo": float(lo), "an_hi": float(hi),
                     "deaths": dd, "af": pt / dd if dd else np.nan, "af_lo": lo / dd if dd else np.nan,
                     "af_hi": hi / dd if dd else np.nan})
    t = pd.DataFrame(rows)
    t["subgroup"] = subgroup
    t["adjust"] = "+".join(adjust) or "none"
    t["mmt"] = "estimated" if mmt_pct is None else f"P{mmt_pct:g}"
    t["level"] = np.where(t["unit"] == "ES", "spain", np.where(t["unit"].str.isdigit(), "province", "ccaa"))
    od = Path(cfg.path("outputs")) / "epi"
    atomic_write_parquet(t, od / f"burden_split{tag}.parquet")
    es = t[(t["unit"] == "ES") & (t["window"] == "all")].set_index("component")
    log.info("burden split, Spain: heat %.0f = moderate %.0f + extreme %.0f; cold %.0f = moderate %.0f + extreme %.0f",
             es.loc["heat", "an"], es.loc["heat_moderate", "an"], es.loc["heat_extreme", "an"],
             es.loc["cold", "an"], es.loc["cold_moderate", "an"], es.loc["cold_extreme", "an"])
    return {"burden_split": t}
