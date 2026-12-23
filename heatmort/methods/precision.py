"""How much data does a province need? Precision of heat and cold estimates vs years of data.

For k = 1..K years, ``methods.precision.reps`` random sets of k full years are drawn from the usable years; the
two-stage DLNM is refitted with only those years marked usable (exposure history kept) and, per province, the
standard error of the log relative risk at the province's P99 (heat) and P1 (cold) is recorded for its own
first-stage estimate (what a region analysing only its own data gets) and for the BLUP (borrowing strength from
the other provinces), with the number of deaths the province contributed. The summary fits
log SE = a + b log(deaths) separately for the two estimators, which gives the number of deaths (daily deaths x
years) needed for a chosen precision, e.g. a 95% CI for the heat RR of +/-10%.
Outputs: outputs/methods/_parts -> outputs/methods/precision.parquet, precision_fit.parquet
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import panel as PN
from ..epi import risk
from ..models import dlnm as D
from ..utils import atomic_write_parquet, get_logger
from .mechanisms import mdir

log = get_logger("methods.precision")


def full_years(pan: pd.DataFrame) -> list[int]:
    u = pan[pan["use"]]
    n = u.groupby("year")["date"].nunique()
    return [int(y) for y, k in n.items() if k >= 330]


def _se(s1, coef, vcov, x, cen) -> tuple[float, float]:
    ns = risk.basis({"knots": s1.knots, "boundary": s1.boundary})
    d = (ns(np.array([x])) - ns(np.array([cen])))[0]
    return float(d @ coef), float(np.sqrt(max(d @ vcov @ d, 0.0)))


def run_task(cfg, k: int) -> None:
    pan = PN.load(cfg, "all")
    yrs = full_years(pan)
    reps = int(cfg.get_path("methods.precision.reps", 10))
    rng = np.random.default_rng(int(cfg.get("seed", 1)) + 31 * k)
    spec = D.Spec.from_cfg(cfg)
    rows = []
    seen = set()
    for r in range(reps):
        if k > len(yrs):
            break
        sel = tuple(sorted(rng.choice(yrs, k, replace=False).tolist()))
        if sel in seen and k == len(yrs):
            break
        seen.add(sel)
        df = pan.copy()
        df["use"] = df["use"] & df["year"].isin(sel)
        try:
            res = D.two_stage(df, spec, list(cfg["dlnm"]["meta_predictors"]), np.random.default_rng(r), n_sim=200, with_periods=False)
        except Exception as e:  # noqa: BLE001
            log.error("precision k=%d rep %d failed: %s", k, r, e)
            continue
        bl = res["blup"].set_index("prov")
        tot = res["totals"]
        for s in res["stage1"]:
            b = bl.loc[s.prov]
            mmt = float(b["mmt"])
            p99, p1 = s.pcts[99], s.pcts[1]
            V = np.asarray(b["blup_vcov"], float).reshape(len(s.red_coef), -1)
            h1, sh1 = _se(s, s.red_coef, s.red_vcov, p99, D.find_mmt(s, s.red_coef, spec))
            c1, sc1 = _se(s, s.red_coef, s.red_vcov, p1, D.find_mmt(s, s.red_coef, spec))
            hb, shb = _se(s, np.asarray(b["blup"], float), V, p99, mmt)
            cb, scb = _se(s, np.asarray(b["blup"], float), V, p1, mmt)
            t = tot[(tot["prov"] == str(s.prov)) & (tot["period"] == "all")].set_index("component")
            g = df[(df["prov"] == s.prov) & df["use"]]
            rows.append({"k": k, "rep": r, "years": ",".join(map(str, sel)), "prov": s.prov, "deaths": float(g["deaths"].sum()),
                         "days": int(len(g)), "daily_deaths": float(g["deaths"].mean()),
                         "lrr_heat_s1": h1, "se_heat_s1": sh1, "lrr_cold_s1": c1, "se_cold_s1": sc1,
                         "lrr_heat_blup": hb, "se_heat_blup": shb, "lrr_cold_blup": cb, "se_cold_blup": scb,
                         "af_heat": float(t.loc["heat", "af"]) if "heat" in t.index else np.nan,
                         "af_heat_lo": float(t.loc["heat", "af_lo"]) if "heat" in t.index else np.nan,
                         "af_heat_hi": float(t.loc["heat", "af_hi"]) if "heat" in t.index else np.nan,
                         "af_cold": float(t.loc["cold", "af"]) if "cold" in t.index else np.nan,
                         "af_cold_lo": float(t.loc["cold", "af_lo"]) if "cold" in t.index else np.nan,
                         "af_cold_hi": float(t.loc["cold", "af_hi"]) if "cold" in t.index else np.nan})
        log.info("precision k=%d rep %d done (%s)", k, r, sel)
    if rows:
        atomic_write_parquet(pd.DataFrame(rows), mdir(cfg) / "_parts" / f"precision_{k}.parquet")


def fit_summary(d: pd.DataFrame) -> pd.DataFrame:
    """log SE = a + b log(deaths) per estimator and component; deaths needed for a 95% CI of +/-10% and +/-20%
    on the RR scale (SE = log(1.1)/1.96, log(1.2)/1.96)."""
    rows = []
    for est in ("s1", "blup"):
        for comp in ("heat", "cold"):
            se = d[f"se_{comp}_{est}"]
            ok = (se > 0) & np.isfinite(se) & (d["deaths"] > 0)
            if ok.sum() < 10:
                continue
            X = np.log(d.loc[ok, "deaths"].to_numpy())
            Y = np.log(se[ok].to_numpy())
            b, a = np.polyfit(X, Y, 1)
            need = {lab: float(np.exp((np.log(np.log(1 + h) / 1.96) - a) / b)) for lab, h in (("10", 0.10), ("20", 0.20))}
            rows.append({"estimator": est, "component": comp, "a": float(a), "b": float(b), "n": int(ok.sum()),
                         "deaths_for_pm10": need["10"], "deaths_for_pm20": need["20"]})
    return pd.DataFrame(rows)


def consolidate(cfg) -> dict[str, pd.DataFrame] | None:
    files = sorted((mdir(cfg) / "_parts").glob("precision_*.parquet"))
    dest = mdir(cfg) / "precision.parquet"
    frames = [pd.read_parquet(f) for f in files]
    if dest.exists():
        old = pd.read_parquet(dest)
        ks = set(pd.concat(frames)["k"]) if frames else set()
        frames = [old[~old["k"].isin(ks)]] + frames
    if not frames:
        return None
    d = pd.concat(frames, ignore_index=True)
    atomic_write_parquet(d, dest)
    fs = fit_summary(d)
    atomic_write_parquet(fs, mdir(cfg) / "precision_fit.parquet")
    for f in files:
        f.unlink()
    return {"precision": d, "precision_fit": fs}
