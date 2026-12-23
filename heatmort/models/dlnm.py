"""Two-stage DLNM (Ballester / Gasparrini / Janoš design), all year, heat AND cold.

Stage 1 (per province × subgroup): quasi-Poisson regression of daily deaths on a cross-basis of
population-weighted daily mean temperature — ns(temp, knots at P10/P75/P90) × ns(lag 0–21, 3 log-spaced
knots, intercept) — plus ns(time, 8 df/year), day of week and public holidays. The cross-basis is reduced
to the overall cumulative (lag 0–21) exposure–response.
Stage 2: multivariate random-effects meta-regression (REML) of the reduced coefficients on province mean
temperature and temperature IQR -> BLUPs. MMT = minimum of the BLUP curve within P1–P99. Attributable
deaths in the forward perspective (dlnm::attrdl dir="forw"), heat (T > MMT) and cold (T < MMT), with
Monte Carlo CIs from the BLUP covariance (n_sim draws), by province, nationally and by period.

engine="r" runs R/dlnm_two_stage.R (dlnm 2.4.7 + mixmeta, the reference implementation); "python" runs
this numpy mirror (validated against R in tests/test_dlnm_r_vs_python.py); "auto" prefers R.
The CV ("predictive") variant replaces ns(time) — which cannot extrapolate — by annual harmonics + a
linear trend, so the fitted model can predict an unseen test year; it is scored like every other model.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .. import panel as PN
from .. import provinces as P
from ..utils import atomic_write_parquet, get_logger, write_json
from . import glm, meta, splines

log = get_logger("dlnm")


# ------------------------------------------------------------------------------------------- data helpers
def province_frames(df: pd.DataFrame) -> dict[int, pd.DataFrame]:
    out = {}
    for prov, g in df.groupby("prov"):
        g = g.sort_values("date").set_index("date")
        full = pd.date_range(g.index.min(), g.index.max(), freq="D")
        g = g.reindex(full)
        g.index.name = "date"
        g["prov"] = prov
        g["use"] = g["use"].fillna(False).astype(bool)
        out[int(prov)] = g.reset_index()
    return out


def dow_dummies(dow: np.ndarray) -> np.ndarray:
    return np.column_stack([(dow == d).astype(float) for d in range(1, 7)])


def fourier(doy: np.ndarray, K: int = 3) -> np.ndarray:
    t = 2 * np.pi * np.asarray(doy, float) / 365.25
    return np.column_stack([f(k * t) for k in range(1, K + 1) for f in (np.sin, np.cos)])


@dataclass
class Spec:
    knots_pct: tuple = (10, 75, 90)
    L: int = 21
    lag_nk: int = 3
    df_time_per_year: int = 8
    dow: bool = True
    holidays: bool = True
    mmt_range: tuple = (1, 99)
    n_sim: int = 1000
    covid_mode: str = "exclude"
    exposure: str = "tmean"
    joint_draws: bool = True
    mmt_uncertainty: bool = False
    adjust: tuple = ()          # extra baseline covariates (panel columns), each as ns(3 df), e.g. ("flu",)

    @classmethod
    def from_cfg(cls, cfg) -> "Spec":
        d = cfg["dlnm"]
        return cls(tuple(d["var_knots_pct"]), int(d["lag_max"]), int(d["lag_nk"]), int(d["df_time_per_year"]),
                   bool(d["dow"]), bool(d["holidays"]), tuple(d["mmt_range_pct"]), int(d["n_sim"]),
                   cfg.get_path("covid.mode", "exclude"), joint_draws=bool(d.get("joint_draws", True)),
                   mmt_uncertainty=bool(d.get("mmt_uncertainty", False)))


@dataclass
class Stage1:
    prov: int
    coef: np.ndarray
    vcov: np.ndarray
    red_coef: np.ndarray
    red_vcov: np.ndarray
    phi: float
    n: int
    knots: np.ndarray
    boundary: tuple
    pcts: np.ndarray          # temperature percentiles 0..100 of the fitting days
    tmean_avg: float
    tmean_iqr: float
    converged: bool
    extra: dict = field(default_factory=dict)

    def basis(self, spec: Spec) -> splines.CrossBasis:
        var = splines.NS(self.knots, self.boundary, intercept=False)
        lag = splines.NS(splines.logknots(spec.L, spec.lag_nk), (0.0, float(spec.L)), intercept=True)
        return splines.CrossBasis(var, lag, spec.L)


# ------------------------------------------------------------------------------------------- stage 1
def _baseline_attr(g: pd.DataFrame, rows: np.ndarray, spec: Spec) -> np.ndarray:
    t = g["time"].to_numpy(float)
    nyears = max(1.0, len(np.unique(g.loc[rows, "year"])))
    tb = splines.ns_df(t[rows], int(round(spec.df_time_per_year * nyears)))
    cols = [tb(t)]
    if spec.covid_mode == "model":
        cov = g["covid"].fillna(0).to_numpy(float)
        if (cov[rows] > 0).any():
            tcv = splines.ns_df(t[rows & (cov > 0)], int(16 * len(np.unique(g.loc[rows & (cov > 0), "year"]))))
            cols.append(tcv(t) * cov[:, None])
    if spec.dow:
        cols.append(dow_dummies(g["dow"].to_numpy()))
    if spec.holidays:
        cols.append(g["holiday"].fillna(0).to_numpy(float)[:, None])
    for c in spec.adjust:
        v = g[c].to_numpy(float)
        v = np.where(np.isfinite(v), v, np.nanmedian(v[rows]) if np.isfinite(v[rows]).any() else 0.0)
        vr = v[rows]
        lo_, hi_ = float(np.min(vr)), float(np.max(vr))
        pos = vr[vr > lo_]                       # many identical values (e.g. no influenza in summer): knots on the rest
        kn = np.unique(np.quantile(pos, [1 / 3, 2 / 3])) if len(pos) > 10 else np.array([])
        kn = kn[(kn > lo_) & (kn < hi_)]
        cols.append(splines.NS(kn, (lo_, hi_), intercept=False)(v) if hi_ > lo_ else np.zeros((len(v), 1)))
    return np.column_stack(cols)


def _baseline_pred(g: pd.DataFrame, spec: Spec, t0: float) -> np.ndarray:
    cols = [fourier(g["doy"].to_numpy(), 3), ((g["time"].to_numpy(float) - t0) / 3652.5)[:, None]]
    if spec.dow:
        cols.append(dow_dummies(g["dow"].to_numpy()))
    if spec.holidays:
        cols.append(g["holiday"].fillna(0).to_numpy(float)[:, None])
    return np.column_stack(cols)


def fit_stage1(g: pd.DataFrame, spec: Spec, ycol: str = "deaths", fit_rows: np.ndarray | None = None) -> Stage1 | None:
    x = g[spec.exposure].to_numpy(float)
    rows = (g["use"].to_numpy(bool) if fit_rows is None else fit_rows) & np.isfinite(g[ycol].to_numpy(float))
    xr = x[rows & np.isfinite(x)]
    if rows.sum() < 200 or len(xr) < 200:
        return None
    cb = splines.dlnm_temperature_basis(xr, spec.knots_pct, spec.L, spec.lag_nk)
    CB = cb(x)
    rows = rows & np.isfinite(CB).all(axis=1)
    B = _baseline_attr(g, rows, spec)
    X = np.column_stack([np.ones(len(g)), CB, B])
    X = X[rows]
    keep = X.std(axis=0) > 0
    keep[0] = True
    f = glm.fit_quasipoisson(X[:, keep], g.loc[rows, ycol].to_numpy(float))
    coef = np.full(X.shape[1], np.nan)
    coef[keep] = f.coef
    V = np.full((X.shape[1], X.shape[1]), np.nan)
    V[np.ix_(keep, keep)] = f.vcov
    ic = slice(1, 1 + cb.ncol)
    c_cb, V_cb = coef[ic], V[ic, ic]
    M = cb.reduce_overall()
    red, red_v = M @ c_cb, M @ V_cb @ M.T
    return Stage1(prov=int(g["prov"].iloc[0]), coef=c_cb, vcov=V_cb, red_coef=red, red_vcov=red_v, phi=f.phi,
                  n=int(rows.sum()), knots=cb.var.knots, boundary=cb.var.boundary,
                  pcts=np.percentile(xr, np.arange(101)), tmean_avg=float(np.mean(xr)),
                  tmean_iqr=float(np.subtract(*np.percentile(xr, [75, 25]))), converged=f.converged)


# ------------------------------------------------------------------------------------------- stage 2
def meta_design(s1: list[Stage1], predictors: list[str], extra: dict[int, dict] | None = None) -> np.ndarray | None:
    if not predictors:
        return None
    cols = []
    for name in predictors:
        if name == "tmean_avg":
            cols.append([s.tmean_avg for s in s1])
        elif name == "tmean_iqr":
            cols.append([s.tmean_iqr for s in s1])
        elif extra is not None:
            cols.append([extra.get(s.prov, {}).get(name, np.nan) for s in s1])
    X = np.column_stack(cols)
    if not np.isfinite(X).all():
        return None
    return X


def run_meta(s1: list[Stage1], predictors: list[str], extra=None) -> tuple[meta.MetaFit, dict]:
    m = len(s1)
    y = np.array([s.red_coef for s in s1])
    S = np.array([s.red_vcov for s in s1])
    k = y.shape[1]
    X = meta_design(s1, predictors, extra)
    q = 1 + (0 if X is None else X.shape[1])
    if X is not None and m <= 2 * q + 1:
        X = None
    if m < 3:
        method, struct = "fixed", "unstructured"
    elif m < 2 * k + 2:
        method, struct = "reml", "diag"
    else:
        method, struct = "reml", "unstructured"
    fit = meta.mvmeta(y, S, X, method=method, struct=struct)
    info = {"m": m, "method": method, "struct": struct, "predictors": predictors if X is not None else [],
            "Q": fit.q_stat, "Q_df": fit.q_df, "Q_p": fit.q_p, "I2": fit.i2, "wald": fit.wald,
            "psi": fit.psi.tolist(), "converged": fit.converged}
    return fit, info


# ------------------------------------------------------------------------------------------- MMT + curves
def curve(s: Stage1, coef: np.ndarray, spec: Spec, cen: float | None = None, grid: np.ndarray | None = None):
    var = splines.NS(s.knots, s.boundary, intercept=False)
    grid = s.pcts if grid is None else grid
    B = var(grid)
    lp = B @ coef
    if cen is not None:
        lp = lp - (var(np.array([cen])) @ coef)[0]
    return grid, lp, B


def find_mmt(s: Stage1, coef: np.ndarray, spec: Spec) -> float:
    lo, hi = s.pcts[spec.mmt_range[0]], s.pcts[spec.mmt_range[1]]
    grid = np.linspace(lo, hi, 400)
    _, lp, _ = curve(s, coef, spec, grid=grid)
    return float(grid[int(np.argmin(lp))])


def mmt_ci(s: Stage1, coef, vcov, spec: Spec, rng, n: int = 500) -> tuple[float, float, float, float]:
    sims = rng.multivariate_normal(coef, vcov, size=n, method="svd")
    lo, hi = s.pcts[spec.mmt_range[0]], s.pcts[spec.mmt_range[1]]
    grid = np.linspace(lo, hi, 400)
    var = splines.NS(s.knots, s.boundary, intercept=False)
    B = var(grid)
    m = grid[np.argmin(B @ sims.T, axis=0)]
    mmt = find_mmt(s, coef, spec)
    pct = float(np.searchsorted(s.pcts, mmt))
    return mmt, float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975)), pct


# ------------------------------------------------------------------------------------------- attribution
def forward_mean(y: np.ndarray, L: int) -> np.ndarray:
    """mean(y_t..y_{t+L}) ignoring NaN (dlnm attrdl forward perspective)."""
    s = pd.Series(y[::-1]).rolling(L + 1, min_periods=1).mean().to_numpy()[::-1]
    return s


def _psd(C: np.ndarray) -> np.ndarray:
    C = 0.5 * (C + C.T)
    w, v = np.linalg.eigh(C)
    return (v * np.clip(w, 0, None)) @ v.T


def joint_draws(fit, i: int, Z: np.ndarray, rng) -> np.ndarray:
    """Coefficient draws for province i that share the uncertainty of the pooled meta-regression coefficients with
    every other province. blup_i depends on beta through loading A_i, so draw_i = blup_i + A_i z + e_i with
    z ~ N(0, V_beta) COMMON to all provinces in a draw and e_i ~ N(0, Vblup_i - A_i V_beta A_i'): each province keeps
    its marginal covariance, and sums over provinces (Spain, autonomous communities) get the correlation that
    independent draws ignored (in simulations with independent draws, national 95% CIs covered the truth only 59-74% of the time,
    province CIs ~90-95%)."""
    A = fit.loading[i]
    C = _psd(fit.vcov_blup[i] - A @ fit.vcov_beta @ A.T)
    e = rng.multivariate_normal(np.zeros(len(fit.blup[i])), C, size=len(Z), method="svd")
    return fit.blup[i][None, :] + Z @ A.T + e


def attributable(g: pd.DataFrame, s: Stage1, coef: np.ndarray, vcov: np.ndarray, mmt: float, spec: Spec,
                 rng, ycol: str = "deaths", n_sim: int | None = None, extreme_pct=(2.5, 97.5), sims: np.ndarray | None = None):
    """Daily forward AF/AN (point) and simulated AN matrix (n_sim × n_days) for the use-days. ``sims``: coefficient
    draws to use (joint draws across provinces); default independent draws from N(coef, vcov)."""
    n_sim = spec.n_sim if n_sim is None else n_sim
    var = splines.NS(s.knots, s.boundary, intercept=False)
    x = g[spec.exposure].to_numpy(float)
    y = g[ycol].to_numpy(float)
    yuse = np.where(g["use"].to_numpy(bool), y, np.nan)
    fwd = forward_mean(yuse, spec.L)
    Bx = var(x) - var(np.array([mmt]))
    lp = Bx @ coef
    af = 1 - np.exp(-lp)
    an = af * fwd
    use = g["use"].to_numpy(bool) & np.isfinite(an)
    if sims is None:
        sims = rng.multivariate_normal(coef, vcov, size=n_sim, method="svd")
    heat = x[use] > mmt
    if spec.mmt_uncertainty:
        # optional (dlnm.mmt_uncertainty, off by default): each draw is centred at ITS OWN minimum.
        # Centring a noisy curve at its own minimum makes every relative risk >= 1, so the draws sit above the point
        # estimate (real data: present-day projected heat 10,187 with interval 10,819-12,956) -> diagnostic only
        grid = np.linspace(s.pcts[spec.mmt_range[0]], s.pcts[spec.mmt_range[1]], 400)
        mj = grid[np.argmin(var(grid) @ sims.T, axis=0)]
        cj = np.einsum("ij,ij->i", var(mj), sims)
        lp_sim = (var(x[use]) @ sims.T).T - cj[:, None]
        an_sim = (1 - np.exp(-lp_sim)) * fwd[use][None, :]
        heat_sim = x[use][None, :] > mj[:, None]
    else:
        an_sim = (1 - np.exp(-(Bx[use] @ sims.T))).T * fwd[use][None, :]
        heat_sim = np.broadcast_to(heat[None, :], an_sim.shape)
    lo_x, hi_x = np.nanpercentile(x[use], extreme_pct)
    daily = pd.DataFrame({"prov": s.prov, "date": g["date"].to_numpy()[use], "tmean": x[use], "deaths": y[use],
                          "rr": np.exp(lp[use]), "af": af[use], "an": an[use],
                          "an_heat": np.where(heat, an[use], 0.0), "an_cold": np.where(~heat, an[use], 0.0),
                          "an_xheat": np.where(x[use] > hi_x, an[use], 0.0), "an_xcold": np.where(x[use] < lo_x, an[use], 0.0)})
    comps = {"heat": heat, "cold": ~heat, "xheat": x[use] > hi_x, "xcold": x[use] < lo_x, "total": np.ones_like(heat)}
    comps_sim = {"heat": heat_sim, "cold": ~heat_sim}          # per-draw split (others: the day masks above)
    return daily, an_sim, comps, comps_sim


def period_masks(dates: pd.Series) -> dict[str, np.ndarray]:
    d = pd.to_datetime(dates)
    out = {"all": np.ones(len(d), bool)}
    for y in sorted(d.dt.year.unique()):
        out[f"{y}"] = (d.dt.year == y).to_numpy()
        out[f"{y}-JJAS"] = ((d.dt.year == y) & d.dt.month.isin([6, 7, 8, 9])).to_numpy()
    # winter = Dec of y-1 .. Mar of y
    wy = np.where(d.dt.month == 12, d.dt.year + 1, d.dt.year)
    for y in sorted(np.unique(wy)):
        out[f"{y}-DJFM"] = ((wy == y) & d.dt.month.isin([12, 1, 2, 3])).to_numpy()
    for ym in sorted(d.dt.strftime("%Y-%m").unique()):
        out[f"m{ym}"] = (d.dt.strftime("%Y-%m") == ym).to_numpy()
    return out


def summarise(sims_by_key: dict, point_by_key: dict, deaths_by_key: dict) -> list[dict]:
    rows = []
    for key, sims in sims_by_key.items():
        prov, period, comp = key
        pt = point_by_key[key]
        dd = deaths_by_key.get((prov, period), np.nan)
        lo, hi = np.quantile(sims, [0.025, 0.975])
        rows.append({"prov": prov, "period": period, "component": comp, "an": pt, "an_lo": lo, "an_hi": hi,
                     "deaths": dd, "af": pt / dd if dd else np.nan, "af_lo": lo / dd if dd else np.nan,
                     "af_hi": hi / dd if dd else np.nan})
    return rows


def two_stage(df: pd.DataFrame, spec: Spec, predictors: list[str], rng, subgroup: str = "all",
              ycol: str = "deaths", extra=None, n_sim: int | None = None, with_periods: bool = True) -> dict:
    """Full two-stage analysis on a panel slice (one subgroup). Returns tables."""
    frames = province_frames(df)
    s1 = []
    for prov, g in frames.items():
        r = fit_stage1(g, spec, ycol=ycol)
        if r is not None:
            s1.append(r)
        else:
            log.warning("stage 1 skipped for province %s (too few days)", prov)
    if not s1:
        raise RuntimeError("no province could be fitted")
    fit, info = run_meta(s1, predictors, extra)
    n_sim = spec.n_sim if n_sim is None else n_sim
    blup_rows, curves, dailies = [], [], []
    sims_acc: dict = {}
    point_acc: dict = {}
    deaths_acc: dict = {}
    nat_sims: dict = {}
    ccaa = P.ccaa_map()
    cc_sims: dict = {}
    cc_point: dict = {}
    cc_deaths: dict = {}
    joint = bool(spec.joint_draws) and getattr(fit, "loading", None) is not None
    Z = rng.multivariate_normal(np.zeros(len(fit.beta)), fit.vcov_beta, size=n_sim, method="svd") if joint else None
    for i, s in enumerate(s1):
        b, V = fit.blup[i], fit.vcov_blup[i]
        mmt, mlo, mhi, mpct = mmt_ci(s, b, V, spec, rng)
        mmt_own = find_mmt(s, s.red_coef, spec)
        blup_rows.append({"prov": s.prov, "subgroup": subgroup, "mmt": mmt, "mmt_lo": mlo, "mmt_hi": mhi, "mmt_pct": mpct,
                          "mmt_stage1": mmt_own, "tmean_avg": s.tmean_avg, "tmean_iqr": s.tmean_iqr, "phi": s.phi,
                          "n": s.n, "converged": s.converged, "blup": b.tolist(), "blup_vcov": V.ravel().tolist(),
                          "red_coef": s.red_coef.tolist(), "red_vcov": s.red_vcov.ravel().tolist(),
                          "knots": s.knots.tolist(), "boundary": list(s.boundary), "pcts": s.pcts.tolist(),
                          # what downstream sums need to draw provinces jointly (heatmort.epi.risk.joint_row_draws)
                          "blup_loading": fit.loading[i].ravel().tolist() if joint else None,
                          "vcov_beta": fit.vcov_beta.ravel().tolist() if joint else None})
        grid = np.unique(np.concatenate([s.pcts, np.linspace(s.pcts[0], s.pcts[100], 60)]))
        _, lp, B = curve(s, b, spec, cen=mmt, grid=grid)
        Bc = B - splines.NS(s.knots, s.boundary)(np.array([mmt]))
        se = np.sqrt(np.einsum("ij,jk,ik->i", Bc, V, Bc))
        _, lp1, B1 = curve(s, s.red_coef, spec, cen=mmt_own, grid=grid)
        curves.append(pd.DataFrame({"prov": s.prov, "subgroup": subgroup, "temp": grid,
                                    "pct": np.interp(grid, s.pcts, np.arange(101)), "rr": np.exp(lp),
                                    "rr_lo": np.exp(lp - 1.96 * se), "rr_hi": np.exp(lp + 1.96 * se),
                                    "rr_stage1": np.exp(lp1)}))
        g = frames[s.prov]
        daily, an_sim, comps, comps_sim = attributable(g, s, b, V, mmt, spec, rng, ycol=ycol, n_sim=n_sim,
                                                       sims=joint_draws(fit, i, Z, rng) if joint else None)
        daily["subgroup"] = subgroup
        dailies.append(daily)
        if with_periods:
            pm = period_masks(daily["date"])
        else:
            pm = {"all": np.ones(len(daily), bool)}
        cc = ccaa.get(int(s.prov), "?")
        for per, mask in pm.items():
            deaths_acc[(s.prov, per)] = float(np.nansum(daily["deaths"].to_numpy()[mask]))
            deaths_acc[("ES", per)] = deaths_acc.get(("ES", per), 0.0) + deaths_acc[(s.prov, per)]
            cc_deaths[(cc, per)] = cc_deaths.get((cc, per), 0.0) + deaths_acc[(s.prov, per)]
            for comp, cm in comps.items():
                mm = mask & cm
                if comp in comps_sim:
                    sv = np.nansum(np.where(mask[None, :] & comps_sim[comp], an_sim, 0.0), axis=1)
                else:
                    sv = np.nansum(an_sim[:, mm], axis=1)
                pt = float(np.nansum(daily["an"].to_numpy()[mm]))
                sims_acc[(s.prov, per, comp)] = sv
                point_acc[(s.prov, per, comp)] = pt
                nat_sims[(per, comp)] = nat_sims.get((per, comp), 0.0) + sv
                point_acc[("ES", per, comp)] = point_acc.get(("ES", per, comp), 0.0) + pt
                # autonomous communities: draw-wise sums of their provinces (each runs its own health service)
                cc_sims[(cc, per, comp)] = cc_sims.get((cc, per, comp), 0.0) + sv
                cc_point[(cc, per, comp)] = cc_point.get((cc, per, comp), 0.0) + pt
    for (per, comp), sv in nat_sims.items():
        sims_acc[("ES", per, comp)] = sv
    totals = pd.DataFrame(summarise(sims_acc, point_acc, deaths_acc))
    totals["subgroup"] = subgroup
    totals["prov"] = totals["prov"].astype(str)
    totals_ccaa = pd.DataFrame(summarise(cc_sims, cc_point, cc_deaths)).rename(columns={"prov": "ccaa"})
    totals_ccaa["subgroup"] = subgroup
    # pooled (average) curve at the mean meta-predictors
    info["subgroup"] = subgroup
    return {"blup": pd.DataFrame(blup_rows), "curves": pd.concat(curves, ignore_index=True),
            "daily": pd.concat(dailies, ignore_index=True), "totals": totals, "totals_ccaa": totals_ccaa,
            "meta": info, "stage1": s1, "metafit": fit}


# ------------------------------------------------------------------------------------------- predictive (CV)
@dataclass
class PredModel:
    prov: int
    s1: Stage1
    coef: np.ndarray           # full coefficient vector [intercept, cb, baseline]
    phi: float
    t0: float
    ncb: int


def fit_predictive(g: pd.DataFrame, spec: Spec, train_rows: np.ndarray, ycol: str = "deaths") -> PredModel | None:
    x = g[spec.exposure].to_numpy(float)
    rows = train_rows & np.isfinite(g[ycol].to_numpy(float))
    xr = x[rows & np.isfinite(x)]
    if rows.sum() < 200:
        return None
    cb = splines.dlnm_temperature_basis(xr, spec.knots_pct, spec.L, spec.lag_nk)
    CB = cb(x)
    rows = rows & np.isfinite(CB).all(axis=1)
    t0 = float(g.loc[rows, "time"].mean())
    X = np.column_stack([np.ones(len(g)), CB, _baseline_pred(g, spec, t0)])
    f = glm.fit_quasipoisson(X[rows], g.loc[rows, ycol].to_numpy(float), ridge=1e-8)
    ic = slice(1, 1 + cb.ncol)
    M = cb.reduce_overall()
    s1 = Stage1(prov=int(g["prov"].iloc[0]), coef=f.coef[ic], vcov=f.vcov[ic, ic], red_coef=M @ f.coef[ic],
                red_vcov=M @ f.vcov[ic, ic] @ M.T, phi=f.phi, n=int(rows.sum()), knots=cb.var.knots,
                boundary=cb.var.boundary, pcts=np.percentile(xr, np.arange(101)), tmean_avg=float(xr.mean()),
                tmean_iqr=float(np.subtract(*np.percentile(xr, [75, 25]))), converged=f.converged)
    return PredModel(int(g["prov"].iloc[0]), s1, f.coef, f.phi, t0, cb.ncol)


def predict_predictive(pm: PredModel, g: pd.DataFrame, spec: Spec, cb_coef: np.ndarray | None = None,
                       baseline_coef: np.ndarray | None = None, exposure_override: np.ndarray | None = None) -> np.ndarray:
    cb = pm.s1.basis(spec)
    x = g[spec.exposure].to_numpy(float) if exposure_override is None else exposure_override
    CB = cb(x)
    base = _baseline_pred(g, spec, pm.t0)
    c = pm.coef.copy()
    if cb_coef is not None:
        c[1:1 + pm.ncb] = cb_coef
    if baseline_coef is not None:
        c[0] = baseline_coef[0]
        c[1 + pm.ncb:] = baseline_coef[1:]
    X = np.column_stack([np.ones(len(g)), CB, base])
    return np.exp(np.clip(X @ c, -30, 30))


def refit_baseline(pm: PredModel, g: pd.DataFrame, spec: Spec, rows: np.ndarray, cb_coef: np.ndarray,
                   ycol: str = "deaths") -> np.ndarray:
    """Re-estimate intercept + baseline with the temperature term fixed (offset) at shrunk coefficients."""
    cb = pm.s1.basis(spec)
    CB = cb(g[spec.exposure].to_numpy(float))
    rows = rows & np.isfinite(CB).all(axis=1) & np.isfinite(g[ycol].to_numpy(float))
    off = CB @ cb_coef
    B = np.column_stack([np.ones(len(g)), _baseline_pred(g, spec, pm.t0)])
    f = glm.fit_quasipoisson(B[rows], g.loc[rows, ycol].to_numpy(float), offset=off[rows], ridge=1e-8)
    return f.coef


def cv_predictions(df: pd.DataFrame, folds: list[dict], spec: Spec, ycol: str = "deaths", ledger: list | None = None,
                   L_cases: int | None = None) -> pd.DataFrame:
    """Out-of-sample predictions for every fold: 'dlnm_prov' (province-only) and 'dlnm_blup' (cross-basis
    coefficients shrunk by a multivariate meta-analysis with diagonal Psi, baseline re-estimated). Cases = the
    canonical masks of heatmort.folds; ``ledger`` (a list) receives (model, fold, train keys, test keys, in-sample
    predictions) for heatmort.predstore.record_fit."""
    from .. import folds as FO

    frames = province_frames(df)
    out = []
    Lc = spec.L if L_cases is None else L_cases
    for fold in folds:
        pms, tests = {}, {}
        for prov, g in frames.items():
            tr, te = FO.masks(g, fold, Lc)
            if te.sum() == 0:
                continue
            pm = fit_predictive(g, spec, tr, ycol)
            if pm is None:
                continue
            pms[prov] = (pm, tr)
            tests[prov] = te
        if not pms:
            continue
        provs = list(pms)
        y = np.array([pms[p][0].coef[1:1 + pms[p][0].ncb] for p in provs])
        S = np.array([pms[p][0].s1.vcov for p in provs])
        shrink = None
        if len(provs) >= 3:
            try:
                mf = meta.mvmeta(y, S, None, method="reml", struct="diag")
                shrink = mf.blup if np.isfinite(mf.blup).all() else None
            except Exception as e:  # noqa: BLE001
                log.warning("full-coefficient meta-analysis failed in fold %s: %s", fold["fold"], e)
        acc = {"dlnm_prov": ([], [], []), "dlnm_blup": ([], [], [])}
        for i, p in enumerate(provs):
            pm, tr = pms[p]
            g = frames[p]
            te = tests[p]
            mu_p = predict_predictive(pm, g, spec)
            rec = pd.DataFrame({"prov": p, "date": g["date"].to_numpy()[te], "y": g[ycol].to_numpy(float)[te],
                                "fold": fold["fold"], "test_year": fold["test_year"]})
            out.append(rec.assign(model="dlnm_prov", mu=mu_p[te], phi=pm.phi))
            kt, ke = FO.keys(g, tr), FO.keys(g, te)
            for k_, arr in zip(acc["dlnm_prov"], (kt, ke, mu_p[tr])):
                k_.append(arr)
            if shrink is not None:
                bc = refit_baseline(pm, g, spec, tr, shrink[i], ycol)
                mu_b = predict_predictive(pm, g, spec, cb_coef=shrink[i], baseline_coef=bc)
                out.append(rec.assign(model="dlnm_blup", mu=mu_b[te], phi=pm.phi))
                for k_, arr in zip(acc["dlnm_blup"], (kt, ke, mu_b[tr])):
                    k_.append(arr)
        if ledger is not None:
            for name, (kt_, ke_, mu_) in acc.items():
                if kt_:
                    ledger.append((name, fold, np.concatenate(kt_), np.concatenate(ke_), np.concatenate(mu_)))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# ------------------------------------------------------------------------------------------- orchestration
def r_available() -> bool:
    if shutil.which("Rscript") is None:
        return False
    try:
        r = subprocess.run(["Rscript", "-e", "quit(status=!(requireNamespace('dlnm',quietly=TRUE)&&requireNamespace('mixmeta',quietly=TRUE)))"],
                           capture_output=True, timeout=120)
        return r.returncode == 0
    except Exception:  # noqa: BLE001
        return False


def _extra_predictors(df: pd.DataFrame) -> dict[int, dict]:
    s = df[df["use"]].groupby("prov")["share80"].mean()
    return {int(k): {"share80": float(v)} for k, v in s.items()}


def run_python(cfg, subgroup: str, out_dir: Path) -> dict:
    spec = Spec.from_cfg(cfg)
    df = PN.load(cfg, subgroup)
    rng = np.random.default_rng(int(cfg.get("seed", 1)))
    res = two_stage(df, spec, list(cfg["dlnm"]["meta_predictors"]), rng, subgroup=subgroup,
                    extra=_extra_predictors(df))
    return res


def run_r(cfg, subgroup: str, out_dir: Path) -> dict:
    """Export the subgroup slice, run R/dlnm_two_stage.R, read back the same tables."""
    from ..config import PROJECT_ROOT

    df = PN.load(cfg, subgroup)
    cols = ["prov", "date", "deaths", "tmean", "dow", "holiday", "time", "year", "use", "covid", "share80"]
    tmp = out_dir / f"_r_{subgroup}"
    tmp.mkdir(parents=True, exist_ok=True)
    df[cols].assign(date=df["date"].dt.strftime("%Y-%m-%d"), use=df["use"].astype(int)).to_csv(tmp / "input.csv.gz", index=False)
    write_json({"knots_pct": cfg["dlnm"]["var_knots_pct"], "lag_max": cfg["dlnm"]["lag_max"], "lag_nk": cfg["dlnm"]["lag_nk"],
                "df_time_per_year": cfg["dlnm"]["df_time_per_year"], "meta_predictors": cfg["dlnm"]["meta_predictors"],
                "mmt_range_pct": cfg["dlnm"]["mmt_range_pct"], "n_sim": cfg["dlnm"]["n_sim"], "seed": cfg.get("seed", 1),
                "subgroup": subgroup, "covid_mode": cfg.get_path("covid.mode", "exclude"),
                "extreme_pct": cfg["dlnm"]["extreme_pct"], "joint_draws": bool(cfg["dlnm"].get("joint_draws", True)),
                "mmt_uncertainty": bool(cfg["dlnm"].get("mmt_uncertainty", False))}, tmp / "spec.json")
    script = PROJECT_ROOT / "R" / "dlnm_two_stage.R"
    r = subprocess.run(["Rscript", str(script), str(tmp)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"R failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    log.info("R output (tail):\n%s", r.stdout[-1500:])
    blup = pd.read_csv(tmp / "blup.csv")
    for c in ("blup", "blup_vcov", "red_coef", "red_vcov", "knots", "boundary", "pcts"):
        if c in blup:
            blup[c] = blup[c].map(lambda s: [float(v) for v in str(s).split(";")])
    res = {"blup": blup.assign(subgroup=subgroup), "curves": pd.read_csv(tmp / "curves.csv").assign(subgroup=subgroup),
           "daily": pd.read_csv(tmp / "daily.csv.gz", parse_dates=["date"]).assign(subgroup=subgroup),
           "totals": pd.read_csv(tmp / "totals.csv", dtype={"prov": str}).assign(subgroup=subgroup),
           "meta": json.loads((tmp / "meta.json").read_text())}
    shutil.rmtree(tmp, ignore_errors=True)
    return res


def run_inla(cfg, out_dir: Path) -> None:
    """Optional Bayesian hierarchical DLNM (R-INLA); skipped cleanly when INLA is not installed."""
    from ..config import PROJECT_ROOT

    if not cfg.get_path("models.inla.enabled", False):
        log.info("INLA disabled (models.inla.enabled=false)")
        return
    df = PN.load(cfg, "all")
    tmp = out_dir / "_inla"
    tmp.mkdir(parents=True, exist_ok=True)
    cols = ["prov", "date", "deaths", "tmean", "dow", "holiday", "time", "year", "use"]
    df[cols].assign(date=df["date"].dt.strftime("%Y-%m-%d"), use=df["use"].astype(int)).to_csv(tmp / "input.csv.gz", index=False)
    write_json({"knots_pct": cfg["dlnm"]["var_knots_pct"], "lag_max": cfg["dlnm"]["lag_max"], "lag_nk": cfg["dlnm"]["lag_nk"],
                "threads": int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))}, tmp / "spec.json")
    r = subprocess.run(["Rscript", str(PROJECT_ROOT / "R" / "inla_dlnm.R"), str(tmp)], capture_output=True, text=True)
    log.info("INLA: %s", (r.stdout + r.stderr)[-800:])
    for f in ("inla_blup.csv", "inla_meta.json"):
        if (tmp / f).exists():
            shutil.copy(tmp / f, out_dir / f)
    shutil.rmtree(tmp, ignore_errors=True)


DEFAULT_SENSITIVITY = [{"name": "main"}, {"name": "lag28", "lag_max": 28},
                       {"name": "janos_spec", "years": [2015, 2019], "holidays": False,
                        "meta_predictors": ["tmean_avg", "tmean_iqr", "share80"]},
                       {"name": "df_time_6", "df_time_per_year": 6}, {"name": "df_time_10", "df_time_per_year": 10}]


def sensitivity(cfg, subgroup: str = "all") -> pd.DataFrame:
    """The two-stage DLNM under alternative specifications (python mirror, ``dlnm.sensitivity``):
    lag28 (longer lag for cold / displacement), janos_spec (fit 2015-2019, no holiday term, meta-predictors mean,
    IQR and share 80+ as Janoš et al. 2025), df_time_6/10 (seasonal control). Writes outputs/dlnm/
    sensitivity_{totals,blup,summary}.parquet; the BLUPs feed the published-estimate benchmark."""
    out_dir = cfg.path("outputs") / "dlnm"
    variants = cfg.get_path("dlnm.sensitivity", None) or DEFAULT_SENSITIVITY
    base = PN.load(cfg, subgroup)
    n_sim = int(cfg.get_path("dlnm.sensitivity_n_sim", 300))
    tots, blups, summ = [], [], []
    for v in variants:
        spec = Spec.from_cfg(cfg)
        spec.L = int(v.get("lag_max", spec.L))
        spec.df_time_per_year = int(v.get("df_time_per_year", spec.df_time_per_year))
        spec.holidays = bool(v.get("holidays", spec.holidays))
        if "knots_pct" in v:
            spec.knots_pct = tuple(v["knots_pct"])
        df = base.copy()
        if "years" in v:
            y0, y1 = v["years"]
            df["use"] = df["use"] & df["year"].between(y0, y1)
        preds = list(v.get("meta_predictors", cfg["dlnm"]["meta_predictors"]))
        rng = np.random.default_rng(int(cfg.get("seed", 1)))
        try:
            res = two_stage(df, spec, preds, rng, subgroup=subgroup, extra=_extra_predictors(df), n_sim=n_sim)
        except Exception as e:  # noqa: BLE001
            log.warning("sensitivity %s failed: %s", v["name"], e)
            continue
        t = res["totals"]
        tots.append(t[t["prov"] == "ES"].assign(variant=v["name"]))
        blups.append(res["blup"].assign(variant=v["name"], lag_max=spec.L))
        es = t[(t["prov"] == "ES") & (t["period"] == "all")].set_index("component")
        summ.append({"variant": v["name"], "lag_max": spec.L, "df_time_per_year": spec.df_time_per_year, "holidays": spec.holidays,
                     "years": str(v.get("years", "all usable")), "meta_predictors": ", ".join(preds),
                     "af_heat": es.loc["heat", "af"] if "heat" in es.index else np.nan,
                     "af_heat_lo": es.loc["heat", "af_lo"] if "heat" in es.index else np.nan,
                     "af_heat_hi": es.loc["heat", "af_hi"] if "heat" in es.index else np.nan,
                     "af_cold": es.loc["cold", "af"] if "cold" in es.index else np.nan,
                     "af_cold_lo": es.loc["cold", "af_lo"] if "cold" in es.index else np.nan,
                     "af_cold_hi": es.loc["cold", "af_hi"] if "cold" in es.index else np.nan,
                     "mmt_pct_median": float(res["blup"]["mmt_pct"].median()), "I2": res["meta"].get("I2"), "n_prov": len(res["blup"])})
        log.info("sensitivity %s done", v["name"])
    if tots:
        atomic_write_parquet(pd.concat(tots, ignore_index=True), out_dir / "sensitivity_totals.parquet")
        atomic_write_parquet(pd.concat(blups, ignore_index=True), out_dir / "sensitivity_blup.parquet")
        atomic_write_parquet(pd.DataFrame(summ), out_dir / "sensitivity_summary.parquet")
    return pd.DataFrame(summ)


def _save(res: dict, out_dir: Path, engine: str, subgroup: str) -> None:
    parts = out_dir / "_parts"
    for k in ("blup", "curves", "daily", "totals", "totals_ccaa"):
        if k in res:
            atomic_write_parquet(res[k], parts / f"{k}_{engine}_{subgroup}.parquet")
    write_json(res["meta"], parts / f"meta_{engine}_{subgroup}.json")


def consolidate(out_dir: Path) -> None:
    """Merge per-subgroup parts into ONE file per table and engine."""
    from ..utils import read_json

    parts = out_dir / "_parts"
    if not parts.exists():
        return
    for k in ("blup", "curves", "daily", "totals_ccaa", "totals"):
        for engine in ("python", "r"):
            files = sorted(parts.glob(f"{k}_{engine}_*.parquet"))
            if not files:
                continue
            dest = out_dir / f"{k}_{engine}.parquet"
            frames = [pd.read_parquet(f) for f in files]
            if dest.exists():
                old = pd.read_parquet(dest)
                new_sg = set(pd.concat(frames)["subgroup"].unique())
                frames.insert(0, old[~old["subgroup"].isin(new_sg)])
            atomic_write_parquet(pd.concat(frames, ignore_index=True), dest)
            for f in files:
                f.unlink()
    for engine in ("python", "r"):
        files = sorted(parts.glob(f"meta_{engine}_*.json"))
        if files:
            dest = out_dir / f"meta_{engine}.json"
            allm = read_json(dest, {}) or {}
            for f in files:
                m = read_json(f)
                allm[m.get("subgroup", f.stem)] = m
                f.unlink()
            write_json(allm, dest)
    try:
        parts.rmdir()
    except OSError:
        pass


def run(cfg, stage: str = "all", engine: str | None = None, subgroup: str = "all", array_index: int | None = None) -> None:
    engine = engine or cfg["dlnm"].get("engine", "auto")
    out_dir = cfg.path("outputs") / "dlnm"
    out_dir.mkdir(parents=True, exist_ok=True)
    subgroups = list(cfg["panel"]["subgroups"].keys())
    if stage in ("all", "stage1", "stage2", "subgroups"):
        if stage == "subgroups":
            todo = [subgroups[array_index]] if array_index is not None else subgroups
        else:
            todo = [subgroup]
        engines = []
        if engine in ("auto", "r"):
            if r_available():
                engines.append("r")
            elif engine == "r":
                raise RuntimeError("engine=r but R with dlnm+mixmeta is not available (see slurms/setup_login.sh)")
        if engine in ("auto", "python") or not engines or cfg.get_path("dlnm.always_python", True):
            engines.append("python")
        for sg in todo:
            for eng in dict.fromkeys(engines):
                log.info("two-stage DLNM: subgroup=%s engine=%s", sg, eng)
                res = run_r(cfg, sg, out_dir) if eng == "r" else run_python(cfg, sg, out_dir)
                _save(res, out_dir, eng, sg)
        if array_index is None:
            consolidate(out_dir)
    if stage == "inla":
        run_inla(cfg, out_dir)
    if stage == "sensitivity":
        sensitivity(cfg)
    if stage in ("all", "cv"):
        from .. import folds as F

        spec = Spec.from_cfg(cfg)
        df = PN.load(cfg, "all")
        led: list = []
        pred = cv_predictions(df, F.load(cfg), spec, ledger=led, L_cases=F.lag_max(cfg))
        if len(pred):
            from ..predstore import record_fit, save_predictions

            for m, g in pred.groupby("model"):
                save_predictions(cfg, g, m)
            for name, fold, kt, ke, mu in led:
                record_fit(cfg, name, fold, kt, ke, mu, uses={"reference_stats": "training cases",
                                                              "meta_analysis": "training-year fits only" if name == "dlnm_blup" else None})
