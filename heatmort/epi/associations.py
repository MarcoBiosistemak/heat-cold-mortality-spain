"""How is each environmental feature associated with daily mortality? Per province, then pooled per autonomous
community and nationally (univariate random-effects meta-analysis, REML).

Temperature-like features (tmean, tmax, tmin, tnight, Humidex, UTCI): the same DLNM as the main analysis
(natural spline at the province's P10/P75/P90 × lag 0–21) with the same baseline (ns(time, 8 df/yr), day of
week, holidays) fitted to that feature alone; reported: RR at the feature's P99 and P1 vs its own minimum-
mortality value, and the Q-AIC (common dispersion: the tmean model's) to see which temperature metric
describes mortality best in each province.
Other features (wind speed, relative humidity, O₃ MDA8, PM2.5, PM10, NO₂): linear term of the lag 0–1 mean,
crude and adjusted for temperature (tmean cross-basis), as RR per interquartile-range increase.
These are ASSOCIATIONS from observational time series (short-term, within-province): they control for
season, trend, day of week and holidays, not for every confounder; the pollutant estimates adjusted for
temperature are the ones to interpret.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import panel as PN
from .. import provinces as P
from ..models import dlnm as D
from ..models import glm, meta, splines
from ..utils import get_logger

log = get_logger("epi.associations")
TEMP_FEATURES = ["tmean", "tmax", "tmin", "tnight", "humidex_mean", "utci_mean"]
LINEAR_FEATURES = ["ws_mean", "rh_mean", "o3_mda8", "pm25", "pm10", "no2"]
LABELS = {"tmean": "mean temperature", "tmax": "maximum temperature", "tmin": "minimum temperature",
          "tnight": "night-time temperature", "humidex_mean": "Humidex", "utci_mean": "UTCI (felt temperature)",
          "ws_mean": "wind speed", "rh_mean": "relative humidity", "o3_mda8": "ozone (MDA8)", "pm25": "PM2.5",
          "pm10": "PM10", "no2": "NO2"}


def _ma01(x: np.ndarray) -> np.ndarray:
    s = pd.Series(x)
    return ((s + s.shift(1)) / 2).to_numpy()


def province_associations(g: pd.DataFrame, spec: D.Spec) -> tuple[list[dict], list[dict]]:
    rows_all = g["use"].to_numpy(bool) & np.isfinite(g["deaths"].to_numpy(float))
    feats_t = [f for f in TEMP_FEATURES if f in g and np.isfinite(g[f].to_numpy(float)[rows_all]).mean() > 0.9]
    if "tmean" not in feats_t:
        return [], []
    cbs = {}
    for f in feats_t:
        x = g[f].to_numpy(float)
        cb = splines.dlnm_temperature_basis(x[rows_all & np.isfinite(x)], spec.knots_pct, spec.L, spec.lag_nk)
        cbs[f] = (cb, cb(x))
    common = rows_all.copy()
    for f, (cb, CB) in cbs.items():
        common &= np.isfinite(CB).all(axis=1)
    if common.sum() < 365:
        return [], []
    B = D._baseline_attr(g, common, spec)
    y = g.loc[common, "deaths"].to_numpy(float)
    est, fit_rows = [], []
    phi_ref = None
    for f in feats_t:
        cb, CB = cbs[f]
        X = np.column_stack([np.ones(common.sum()), CB[common], B[common]])
        keep = X.std(axis=0) > 0
        keep[0] = True
        fit = glm.fit_quasipoisson(X[:, keep], y)
        coef = np.zeros(X.shape[1])
        coef[keep] = fit.coef
        V = np.zeros((X.shape[1], X.shape[1]))
        V[np.ix_(keep, keep)] = fit.vcov
        ic = slice(1, 1 + cb.ncol)
        M = cb.reduce_overall()
        red, rv = M @ coef[ic], M @ V[ic, ic] @ M.T
        x = g[f].to_numpy(float)[common]
        pcts = np.percentile(x, np.arange(101))
        ns = splines.NS(cb.var.knots, cb.var.boundary, intercept=False)
        grid = np.linspace(pcts[1], pcts[99], 300)
        lp = (ns(grid) @ red)
        mmt = float(grid[int(np.argmin(lp))])
        for name, p in (("rr_heat", 99), ("rr_cold", 1)):
            d = (ns(np.array([pcts[p]])) - ns(np.array([mmt])))[0]
            lr, se = float(d @ red), float(np.sqrt(max(d @ rv @ d, 0)))
            est.append({"feature": f, "metric": name, "log_est": lr, "se": se, "ref_value": mmt, "at_value": float(pcts[p])})
        if f == "tmean":
            phi_ref = fit.phi
        fit_rows.append({"feature": f, "deviance": fit.deviance, "phi": fit.phi, "k": int(keep.sum()), "n": int(common.sum())})
    for r in fit_rows:
        r["qaic"] = r["deviance"] / (phi_ref or r["phi"]) + 2 * r["k"]
    # linear features: crude and temperature-adjusted, per IQR of the lag 0-1 mean
    cbt, CBt = cbs["tmean"]
    for f in LINEAR_FEATURES:
        if f not in g:
            continue
        z = _ma01(g[f].to_numpy(float))
        ok = common & np.isfinite(z)
        if ok.sum() < 365 or np.nanstd(z[ok]) == 0:
            continue
        iqr = float(np.subtract(*np.nanpercentile(z[ok], [75, 25])))
        if iqr <= 0:
            continue
        yy = g.loc[ok, "deaths"].to_numpy(float)
        # the seasonal/trend baseline is built on the rows this feature is available on. Pollutants stop
        # in 2025 (CAMS), so the baseline built for all rows had spline columns that are ~0 on these rows: a
        # near-singular design and nonsense estimates (pooled RR 0 or inf).
        Bb = D._baseline_attr(g, ok, spec)[ok]
        zm, zs = float(np.mean(z[ok])), float(np.std(z[ok]))
        for adj in (False, True):
            # standardised exposure (better-conditioned IRLS); coefficients rescaled back below
            cols = [np.ones(ok.sum()), (z[ok] - zm) / zs] + ([CBt[ok]] if adj else []) + [Bb]
            X = np.column_stack(cols)
            keep = X.std(axis=0) > 1e-8 * np.maximum(np.abs(X).max(axis=0), 1)
            keep[:2] = True
            fit = glm.fit_quasipoisson(X[:, keep], yy)
            b, se = float(fit.coef[1]) / zs, float(np.sqrt(max(fit.vcov[1, 1], 0))) / zs
            if not fit.converged or not np.isfinite(b) or not np.isfinite(se) or abs(b * iqr) > 2:
                log.warning("association %s (adj=%s) did not converge or is implausible in this province: skipped", f, adj)
                continue
            est.append({"feature": f, "metric": "rr_iqr_adj" if adj else "rr_iqr", "log_est": b * iqr, "se": se * iqr,
                        "ref_value": np.nan, "at_value": iqr})
    return est, fit_rows


def pool(rows: pd.DataFrame) -> dict:
    """Random-effects (REML) pooled log estimate; with one estimate it is returned as is."""
    y = rows["log_est"].to_numpy(float)
    s = rows["se"].to_numpy(float)
    ok = np.isfinite(y) & np.isfinite(s) & (s > 0)
    y, s = y[ok], s[ok]
    if len(y) == 0:
        return {"log_est": np.nan, "se": np.nan, "i2": np.nan, "n": 0}
    if len(y) == 1:
        return {"log_est": float(y[0]), "se": float(s[0]), "i2": np.nan, "n": 1}
    fit = meta.mvmeta(y[:, None], (s ** 2)[:, None, None], None, method="reml" if len(y) >= 3 else "fixed", struct="diag")
    return {"log_est": float(fit.beta[0]), "se": float(np.sqrt(fit.vcov_beta[0, 0])), "i2": float(fit.i2), "n": int(len(y))}


def run(cfg) -> dict[str, pd.DataFrame]:
    spec = D.Spec.from_cfg(cfg)
    frames = D.province_frames(PN.load(cfg, "all"))
    est_rows, fit_rows = [], []
    for p, g in frames.items():
        try:
            e, f = province_associations(g, spec)
        except Exception as ex:  # noqa: BLE001
            log.warning("associations failed for province %s: %s", p, ex)
            continue
        est_rows += [dict(r, prov=int(p)) for r in e]
        fit_rows += [dict(r, prov=int(p)) for r in f]
    if not est_rows:
        return {}
    E = pd.DataFrame(est_rows)
    cmap = P.ccaa_map()
    E["ccaa"] = E["prov"].map(cmap)
    out = [E.assign(level="province", unit=E["prov"].astype(str), n=1, i2=np.nan)]
    pooled = []
    for (f, mtr), g in E.groupby(["feature", "metric"]):
        for cc, h in g.groupby("ccaa"):
            pooled.append({"feature": f, "metric": mtr, "level": "ccaa", "unit": cc, "ccaa": cc, **pool(h)})
        pooled.append({"feature": f, "metric": mtr, "level": "national", "unit": "ES", **pool(g)})
    A = pd.concat(out + [pd.DataFrame(pooled)], ignore_index=True)
    A["est"] = np.exp(A["log_est"])
    A["lo"] = np.exp(A["log_est"] - 1.96 * A["se"])
    A["hi"] = np.exp(A["log_est"] + 1.96 * A["se"])
    A["feature_label"] = A["feature"].map(LABELS)
    F = pd.DataFrame(fit_rows)
    if len(F):
        F["delta_qaic_vs_tmean"] = F["qaic"] - F["prov"].map(F[F["feature"] == "tmean"].set_index("prov")["qaic"])
        best = F.loc[F.groupby("prov")["qaic"].idxmin(), ["prov", "feature"]].rename(columns={"feature": "best_feature"})
        F = F.merge(best, on="prov")
    return {"associations": A, "association_fit": F}
