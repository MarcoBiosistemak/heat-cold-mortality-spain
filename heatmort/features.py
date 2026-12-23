"""Shared feature matrix for the ML/DL challengers (white-listed: MoMo's baseline/attribution columns and
lagged deaths are NEVER features of the hindcast models; lagged deaths enter only the forecasting models).

Temperature features are built from a daily exposure frame, so a COUNTERFACTUAL frame (temperatures set to
a province's optimum) can be pushed through exactly the same code to obtain counterfactual predictions:
  attributable(t) = mu_t(observed exposures) - mu_t(counterfactual exposures).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import provinces as P
from .exposure import meteo

TEMP_VARS = ["tmean", "tmax", "tmin", "tday", "tnight", "humidex_mean", "humidex_max", "humidex_day", "humidex_night",
             "utci_mean", "utci_max", "td_mean", "rh_mean"]
POLL_VARS = ["o3_mda8", "pm25", "pm10", "no2"]
CAL = ["doy_sin", "doy_cos", "doy_sin2", "doy_cos2", "dow", "holiday", "year_c", "month"]
STATIC = ["prov_tavg", "prov_tiqr", "share80", "lat"]
KNOWN_EXPOSURES = set(TEMP_VARS) | {"ws_mean", "humidex_min", "tmean_65", "tmax_65", "tmin_65"}


@dataclass
class FeatureSpec:
    L: int = 21
    exposures: list = field(default_factory=lambda: ["tmean", "tmax", "tmin", "tday", "tnight", "humidex_mean", "ws_mean"])
    pollutants: list = field(default_factory=list)
    use_relative: bool = True        # anomaly and within-province percentile of tmean (helps pooling)
    use_static: bool = True
    deaths_lags: bool = False        # forecasting only
    cross_basis: bool = False        # add the DLNM cross-basis of tmean (lags 0..L) as features (gbm_cb, automl)
    cb_knots_pct: tuple = (10, 75, 90)
    cb_lag_nk: int = 3

    @classmethod
    def from_cfg(cls, cfg, pollution: bool = False, **kw) -> "FeatureSpec":
        f = cfg["models"]["features"]
        exp, pol = list(f["exposures"]), list(f["pollutants"])
        bad = [v for v in exp if v not in KNOWN_EXPOSURES] + [v for v in pol if v not in POLL_VARS]
        if bad:   # a misspelt name would otherwise be skipped silently (panel column absent)
            raise ValueError(f"models.features: unknown panel column(s) {bad}; exposures must be in {sorted(KNOWN_EXPOSURES)}, "
                             f"pollutants in {POLL_VARS}")
        return cls(L=int(f["temp_lags"]), exposures=exp, pollutants=pol if pollution else [], **kw)


def _ma(x: pd.Series, a: int, b: int) -> pd.Series:
    """mean of lags a..b (inclusive)."""
    return x.shift(a).rolling(b - a + 1, min_periods=max(1, (b - a + 1) // 2)).mean()


def province_refs(g: pd.DataFrame, train_rows: np.ndarray | None = None) -> dict:
    """Province reference statistics from the training days (no leakage)."""
    rows = g["use"].to_numpy(bool) if train_rows is None else train_rows
    x = g.loc[rows, "tmean"].to_numpy(float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        x = g["tmean"].dropna().to_numpy(float)
    clim = pd.Series(meteo.doy_climatology(g["tmean"].where(rows), g["date"]), index=g.index)
    return {"pcts": np.percentile(x, np.arange(101)), "avg": float(x.mean()),
            "iqr": float(np.subtract(*np.percentile(x, [75, 25]))), "clim": clim}


def build_province(g: pd.DataFrame, spec: FeatureSpec, refs: dict) -> pd.DataFrame:
    """Features for ONE contiguous province frame (rows = days, same index as g)."""
    out = {}
    L = spec.L
    t = g["tmean"]
    for l in range(L + 1):
        out[f"tmean_l{l}"] = t.shift(l)
    for v in spec.exposures:
        if v == "tmean" or v not in g:
            continue
        x = g[v]
        out[f"{v}_l0"] = x
        out[f"{v}_l1"] = x.shift(1)
        out[f"{v}_ma0_2"] = _ma(x, 0, 2)
        out[f"{v}_ma3_6"] = _ma(x, 3, 6)
        out[f"{v}_ma7_13"] = _ma(x, 7, 13)
        out[f"{v}_ma14_21"] = _ma(x, 14, min(21, L))
    for v in spec.pollutants:
        if v in g:
            out[f"{v}_l0"] = g[v]
            out[f"{v}_ma0_2"] = _ma(g[v], 0, 2)
    if spec.use_relative:
        anom = t - refs["clim"]
        out["tanom_l0"] = anom
        out["tanom_ma0_2"] = _ma(anom, 0, 2)
        out["tanom_ma3_10"] = _ma(anom, 3, 10)
        pct = pd.Series(np.interp(t.to_numpy(float), refs["pcts"], np.arange(101)), index=g.index).where(t.notna())
        out["tpct_l0"] = pct
        out["tpct_ma0_2"] = _ma(pct, 0, 2)
        out["tpct_ma3_21"] = _ma(pct, 3, min(21, L))
    if spec.cross_basis:
        # the Gasparrini/Ballester/Janoš cross-basis (ns temperature, knots at the TRAINING P10/P75/P90, boundary =
        # training range; ns lag with log-spaced knots): the distributed-lag history of the day in DLNM form
        from .models import splines as SP

        pc = np.asarray(refs["pcts"], float)
        var = SP.NS(np.interp(spec.cb_knots_pct, np.arange(101), pc), (pc[0], pc[100]), intercept=False)
        lag = SP.NS(SP.logknots(L, spec.cb_lag_nk), (0.0, float(L)), intercept=True)
        CB = SP.CrossBasis(var, lag, L)(t.to_numpy(float))
        for j in range(CB.shape[1]):
            out[f"cb_{j}"] = CB[:, j]
    doy = g["doy"].to_numpy(float)
    w = 2 * np.pi * doy / 365.25
    out["doy_sin"], out["doy_cos"] = np.sin(w), np.cos(w)
    out["doy_sin2"], out["doy_cos2"] = np.sin(2 * w), np.cos(2 * w)
    out["dow"] = g["dow"].to_numpy(float)
    out["holiday"] = g["holiday"].fillna(0).to_numpy(float)
    out["year_c"] = (g["time"].to_numpy(float) / 365.25)
    out["month"] = g["month"].to_numpy(float)
    if spec.use_static:
        tab = P.table().set_index("ine_code")
        out["prov_tavg"] = refs["avg"]
        out["prov_tiqr"] = refs["iqr"]
        out["share80"] = g["share80"].to_numpy(float) if "share80" in g else np.nan
        out["lat"] = float(tab.loc[int(g["prov"].iloc[0]), "lat"])
    if "flu_ili" in g:
        out["flu_ili"] = g["flu_ili"].to_numpy(float)
    if spec.deaths_lags:
        y = g["deaths"].where(g["use"])
        for l in (0, 1, 2, 6):
            out[f"y_l{l}"] = y.shift(l)
        out["y_ma0_6"] = _ma(y, 0, 6)
        out["y_ma7_27"] = _ma(y, 7, 27)
        out["y_ma0_27"] = _ma(y, 0, 27)
    F = pd.DataFrame(out, index=g.index)
    F["prov"] = int(g["prov"].iloc[0])
    F["date"] = g["date"].to_numpy()
    return F


FEATURE_GROUPS = [("temperature", ("tmean_l", "tmax_", "tmin_", "tday_", "tnight_", "tanom_", "tpct_", "hx_", "cx_", "cb_")),
                  ("humidity / felt temperature", ("humidex_", "rh_", "td_", "utci_")),
                  ("wind", ("ws_", "u_", "v_", "wdir")),
                  ("air pollution", ("o3_", "pm25_", "pm10_", "no2_")),
                  ("season / calendar", ("doy_", "dow", "holiday", "year_c", "month")),
                  ("demography", ("share80", "share65")),
                  ("province / climate context", ("prov_", "lat")),
                  ("epidemics", ("flu_",)),
                  ("recent deaths", ("y_",))]


def feature_group(name: str) -> str:
    """Thematic group of a model feature (for SHAP summaries by group)."""
    for g, keys in FEATURE_GROUPS:
        if name.startswith(keys):
            return g
    return "other"


def temperature_columns(cols: list[str]) -> list[str]:
    keys = tuple(v + "_" for v in TEMP_VARS) + ("tanom_", "tpct_", "tmean_l", "cb_")
    return [c for c in cols if c.startswith(keys)]


def comfort_values(g: pd.DataFrame, mmt: float, rows: np.ndarray, band: float = 1.0) -> dict:
    """Province-specific values of the other temperature variables on days whose tmean is within ±band of the
    optimum (conditional means) — used to build a coherent counterfactual day."""
    sel = rows & (np.abs(g["tmean"].to_numpy(float) - mmt) <= band)
    if sel.sum() < 10:
        sel = rows & (np.abs(g["tmean"].to_numpy(float) - mmt) <= 3 * band)
    out = {}
    for v in TEMP_VARS:
        if v in g and v != "tmean":
            out[v] = float(np.nanmean(g.loc[sel, v])) if sel.any() else np.nan
    return out


def counterfactual_frame(g: pd.DataFrame, mmt: float, comfort: dict, which: str = "total") -> pd.DataFrame:
    """Replace temperatures by the optimum: which = total (all days), heat (days above MMT), cold (below)."""
    cf = g.copy()
    for v in ["tmean"] + list(comfort):
        if v in cf:
            cf[v] = cf[v].astype("float64")
    t = g["tmean"].to_numpy(float)
    m = np.ones(len(g), bool) if which == "total" else (t > mmt if which == "heat" else t < mmt)
    cf.loc[m, "tmean"] = mmt
    for v, val in comfort.items():
        if v in cf and np.isfinite(val):
            cf.loc[m, v] = val
    return cf


def build_panel(frames: dict[int, pd.DataFrame], spec: FeatureSpec, refs: dict[int, dict]) -> pd.DataFrame:
    return pd.concat([build_province(g, spec, refs[p]) for p, g in frames.items()], axis=0)
