"""Two-tier heat-alert thresholds for every Meteoalerta zone, chosen on 2015-2019 and tested on 2023-2026.

Risk is measured where deaths are recorded (the province); the threshold is expressed on each zone's own daily
maximum temperature, which is what AEMET forecasts and the plan uses. For zone z of province p:

  1. Training model: a two-stage DLNM fitted on the training years only (2015-2019) gives each province's daily
     relative risk RR_train(p, t) = exp(log RR at that day's province mean temperature vs its MMT).
  2. On training-season days (May-Sep), an isotonic (monotone increasing) regression of RR_train(p, t) on the zone's
     daily maximum T_z(t) gives the expected province risk on a day with zone maximum T. The tier thresholds are
     the lowest T at which that expected risk reaches zones.tiers (default pre-alert 1.20, alert 1.40), with at
     least zones.min_days_above training days at or above it.
  3. Evaluation on the test years (2023-2026) and, for reference, on the training years. A province is "on alert"
     for a rule on a day when at least half of its residents live in zones above their threshold (also: any zone).
     Outcomes are model-free where possible: observed deaths vs MoMo's expected deaths (O/E ratio, excess deaths
     per alert day), plus the model's heat-attributable deaths (full-period DLNM) and mean daily relative risk.

Rules compared: official (Anexo II 2026 zone values), pre-alert and alert tiers, and the zone's training P95.
Outputs (outputs/zones/): blup_train.parquet, zone_tiers.parquet, rule_daily.parquet, rule_eval.parquet,
rule_summary.parquet.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import panel as PN
from .. import provinces as P
from ..epi import risk
from ..models import dlnm as D
from ..utils import atomic_write_parquet, get_logger
from . import exposure as ZE
from . import meteoalerta as MA

log = get_logger("zones.thresholds")
SEASON = (5, 6, 7, 8, 9)


def _cfgv(cfg, key, default):
    return cfg.get_path(f"zones.{key}", default)


def training_blup(cfg) -> pd.DataFrame:
    """Two-stage DLNM on the training years only (cached)."""
    f = ZE.out_dir(cfg) / "blup_train.parquet"
    if f.exists():
        b = pd.read_parquet(f)
    else:
        last = int(_cfgv(cfg, "train_last_year", 2019))
        df = PN.load(cfg, "all")
        df = df[df["date"] < pd.Timestamp(f"{last + 1}-01-01")].copy()
        spec = D.Spec.from_cfg(cfg)
        res = D.two_stage(df, spec, list(cfg["dlnm"]["meta_predictors"]), np.random.default_rng(int(cfg.get("seed", 1))),
                          n_sim=50, with_periods=False)
        b = res["blup"]
        atomic_write_parquet(b, f)
    for c in ("blup", "blup_vcov", "knots", "boundary", "pcts"):
        b[c] = b[c].map(lambda v: None if v is None else np.asarray(v, float))
    b["prov"] = b["prov"].astype(int)
    return b.set_index("prov")


def isotonic_threshold(T: np.ndarray, rr: np.ndarray, level: float, min_days: int) -> tuple[float, bool]:
    """Lowest T at which the monotone fit of rr on T reaches ``level`` (NaN if never). Fit on days above the median
    of T (the rising part of the J-curve)."""
    from sklearn.isotonic import IsotonicRegression

    ok = np.isfinite(T) & np.isfinite(rr)
    T, rr = T[ok], rr[ok]
    if len(T) < 50:
        return np.nan, False
    m = T >= np.median(T)
    iso = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(T[m], rr[m])
    grid = np.arange(np.floor(np.median(T)), np.ceil(T.max()) + 0.25, 0.25)
    fit = iso.predict(grid)
    for c, v in zip(grid, fit):
        if v >= level and (T >= c).sum() >= min_days:
            return float(c), True
    return np.nan, False


def tiers(cfg, zd: pd.DataFrame, pan: pd.DataFrame, bt: pd.DataFrame, official: pd.DataFrame) -> pd.DataFrame:
    levels = dict(_cfgv(cfg, "tiers", {"prealert": 1.20, "alert": 1.40}))
    min_days = int(_cfgv(cfg, "min_days_above", 10))
    last = int(_cfgv(cfg, "train_last_year", 2019))
    zt = MA.zone_table(cfg).set_index("zone_code")
    rows = []
    j = zd.drop(columns=["tmean"], errors="ignore").merge(pan[["prov", "date", "tmean"]], on=["prov", "date"], how="inner")
    j = j[j["date"].dt.month.isin(SEASON)]
    for z, g in j.groupby("zone_code"):
        p = int(g["prov"].iloc[0])
        tr = g[g["date"].dt.year <= last].dropna(subset=["tmax", "tmean"])
        r = {"zone_code": int(z), "prov": p, "zone_name": zt.loc[z, "zone_name"] if z in zt.index else str(z),
             "pop": float(zt.loc[z, "pop"]) if z in zt.index else np.nan,
             "pop_share": float(zt.loc[z, "pop_share"]) if z in zt.index else np.nan,
             "official": float(official.get(int(z), np.nan))}
        if p in bt.index and len(tr):
            T = tr["tmax"].to_numpy(float)
            rr = np.exp(risk.log_rr(bt.loc[p], tr["tmean"].to_numpy(float)))
            for name, lvl in levels.items():
                c, reached = isotonic_threshold(T, rr, float(lvl), min_days)
                r[name] = round(c * 2) / 2 if np.isfinite(c) else np.nan
                r[f"{name}_reached"] = reached
            r["p95"] = float(np.percentile(T, 95))
            for k in ("official", *levels, "p95"):
                if np.isfinite(r.get(k, np.nan)):
                    r[f"pct_{k}"] = float((T < r[k]).mean() * 100)
            r["tmax_train_p50"], r["tmax_train_p99"] = float(np.percentile(T, 50)), float(np.percentile(T, 99))
        rows.append(r)
    out = pd.DataFrame(rows)
    out["province"] = out["prov"].map(P.name)
    out["ccaa"] = out["prov"].map(P.ccaa_map())
    return out


def _poisson_ci(k: float, e: float) -> tuple[float, float]:
    from scipy.stats import chi2

    if e <= 0:
        return np.nan, np.nan
    lo = chi2.ppf(0.025, 2 * k) / 2 if k > 0 else 0.0
    hi = chi2.ppf(0.975, 2 * (k + 1)) / 2
    return lo / e, hi / e


def rule_daily(cfg, zd: pd.DataFrame, tz: pd.DataFrame, rules: list[str]) -> pd.DataFrame:
    """Per province-day and rule: share of residents in zones above their threshold."""
    j = zd.merge(tz[["zone_code", "pop", *rules]], on="zone_code", how="inner")
    j = j[j["date"].dt.month.isin(SEASON)]
    out = j[["prov", "date"]].drop_duplicates().set_index(["prov", "date"])
    for r in rules:
        on = (j["tmax"] >= j[r]) & j[r].notna()
        w = j["pop"].where(j[r].notna())
        num = (w * on).groupby([j["prov"], j["date"]]).sum()
        den = w.groupby([j["prov"], j["date"]]).sum()
        out[f"share_{r}"] = (num / den.replace(0, np.nan)).reindex(out.index)
        out[f"any_{r}"] = on.groupby([j["prov"], j["date"]]).any().reindex(out.index)
    return out.reset_index()


def evaluate(cfg, rd: pd.DataFrame, pan: pd.DataFrame, daily_an: pd.DataFrame, bfull: pd.DataFrame, rules: list[str]) -> pd.DataFrame:
    last = int(_cfgv(cfg, "train_last_year", 2019))
    j = rd.merge(pan[["prov", "date", "deaths", "base", "tmean", "use"]], on=["prov", "date"], how="left")
    j = j.merge(daily_an, on=["prov", "date"], how="left")
    j = j[j["use"].fillna(False).astype(bool)]
    j["rr"] = np.nan
    for p, idx in j.groupby("prov").groups.items():
        if p in bfull.index:
            j.loc[idx, "rr"] = np.exp(risk.log_rr(bfull.loc[p], j.loc[idx, "tmean"].to_numpy(float)))
    j["period"] = np.where(j["date"].dt.year <= last, "train", "test")
    rows = []
    for (p, per), g in j.groupby(["prov", "period"]):
        nsy = len(g) / 153.0
        an_tot = g["an_heat"].clip(lower=0).sum()
        for r in rules:
            for mode in ("half", "any"):
                a = (g[f"share_{r}"] >= 0.5) if mode == "half" else g[f"any_{r}"].fillna(False).astype(bool)
                a = a.fillna(False).to_numpy(bool)
                k, e = float(g.loc[a, "deaths"].sum()), float(g.loc[a, "base"].sum())
                lo, hi = _poisson_ci(k, e)
                rows.append({"prov": p, "period": per, "rule": r, "mode": mode, "season_years": nsy,
                             "alert_days_per_season": a.sum() / nsy,
                             "person_alert_days_per_season": float(g[f"share_{r}"].fillna(0).sum() / nsy),
                             "oe_alert": k / e if e > 0 else np.nan, "oe_lo": lo, "oe_hi": hi,
                             "oe_other": float(g.loc[~a, "deaths"].sum() / g.loc[~a, "base"].sum()) if g.loc[~a, "base"].sum() > 0 else np.nan,
                             "excess_per_alert_day": (k - e) / a.sum() if a.sum() else np.nan,
                             "excess_alert_per_season": (k - e) / nsy,
                             "heat_an_alert_per_season": float(g.loc[a, "an_heat"].clip(lower=0).sum() / nsy),
                             "heat_an_total_per_season": float(an_tot / nsy),
                             "share_heat_an": float(g.loc[a, "an_heat"].clip(lower=0).sum() / an_tot) if an_tot > 0 else np.nan,
                             "share_heat_an_person": float((g[f"share_{r}"].fillna(0) * g["an_heat"].clip(lower=0)).sum() / an_tot) if an_tot > 0 else np.nan,
                             "heat_an_per_alert_day": float(g.loc[a, "an_heat"].clip(lower=0).sum() / a.sum()) if a.sum() else np.nan,
                             "mean_rr_alert": float(g.loc[a, "rr"].mean()) if a.any() else np.nan})
    ev = pd.DataFrame(rows)
    ev["province"] = ev["prov"].map(P.name)
    ev["ccaa"] = ev["prov"].map(P.ccaa_map())
    return ev


def summary(ev: pd.DataFrame, basque: list[int]) -> pd.DataFrame:
    """Spain (pooled sums and province medians) and the Basque provinces, per rule and period."""
    rows = []
    for (per, rule, mode), g in ev.groupby(["period", "rule", "mode"]):
        for unit, gg in (("Spain", g), ("Basque Country", g[g["prov"].isin(basque)])):
            if not len(gg):
                continue
            rows.append({"unit": unit, "period": per, "rule": rule, "mode": mode,
                         "alert_days_per_season_median": float(gg["alert_days_per_season"].median()),
                         "share_heat_an_median": float(gg["share_heat_an"].median()),
                         "share_heat_an_pooled": float(gg["heat_an_alert_per_season"].sum() / gg["heat_an_total_per_season"].sum())
                         if gg["heat_an_total_per_season"].sum() > 0 else np.nan,
                         "excess_alert_per_season": float(gg["excess_alert_per_season"].sum()),
                         "heat_an_per_alert_day_median": float(gg["heat_an_per_alert_day"].median()),
                         "oe_alert_median": float(gg["oe_alert"].median()),
                         "mean_rr_alert_median": float(gg["mean_rr_alert"].median())})
    return pd.DataFrame(rows)


def run(cfg) -> dict[str, pd.DataFrame]:
    od = ZE.out_dir(cfg)
    zd_f = od / "zone_daily.parquet"
    zd = pd.read_parquet(zd_f) if zd_f.exists() else ZE.consolidate(cfg)
    pan = PN.load(cfg, "all", columns=["prov", "date", "tmean", "tmax", "deaths", "base", "use"])
    pan["prov"] = pan["prov"].astype(int)
    bt = training_blup(cfg)
    bfull = risk.load_blup(cfg)
    if bfull is None:
        raise FileNotFoundError("outputs/dlnm/blup_python.parquet missing: run the DLNM first")
    bfull = bfull[bfull["subgroup"] == "all"].set_index("prov")
    mp_f = MA.zdir(cfg) / "meteosalud_map.parquet"
    official = {}
    if mp_f.exists():
        from ..epi import health_system as HS

        mp = pd.read_parquet(mp_f).dropna(subset=["zone_code"])
        thr = HS.load_threshold_zones(cfg)
        m = mp.merge(thr[["prov", "zone", "threshold_tmax_c"]], on=["prov", "zone"], how="left")
        official = dict(zip(m["zone_code"].astype(int), m["threshold_tmax_c"]))
    tz = tiers(cfg, zd, pan, bt, official)
    rules = ["official", *dict(_cfgv(cfg, "tiers", {"prealert": 1.20, "alert": 1.40})), "p95"]
    rd = rule_daily(cfg, zd, tz, rules)
    d_dir, eng = risk.engine_dir(cfg)
    dan = pd.read_parquet(d_dir / f"daily_{eng}.parquet")
    dan = dan[dan["subgroup"] == "all"][["prov", "date", "an_heat"]].assign(prov=lambda d: d["prov"].astype(int))
    ev = evaluate(cfg, rd, pan, dan, bfull, rules)
    sm = summary(ev, list(cfg["basque"]["provinces"]))
    out = {"zone_tiers": tz, "rule_daily": rd, "rule_eval": ev, "rule_summary": sm}
    for k, v in out.items():
        atomic_write_parquet(v, od / f"{k}.parquet")
    log.info("zone tiers: %d zones; pre-alert reached in %d, alert in %d", len(tz), int(tz.get("prealert_reached", pd.Series()).sum()),
             int(tz.get("alert_reached", pd.Series()).sum()))
    return out
