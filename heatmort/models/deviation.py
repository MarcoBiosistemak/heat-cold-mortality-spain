"""Secondary analysis: the design of Boudreault, Campagna & Chebana (2023, Sci Total Environ) on our cases.

Their response was the daily DEVIATION of deaths from an expected level: crude deaths minus a fitted trend made of a
natural spline of day of year (5 df), a linear year trend, day of week and holidays; the ML model then predicts the
deviation from weather. Here, to keep the test year unseen, the baseline is fitted per province on the fold's
TRAINING cases only (quasi-Poisson GLM, so it stays positive), the deviation y - baseline is learned by LightGBM with
a squared-error loss (as their models) from the same features as `gbm` minus the season/calendar ones (already in
the baseline), and the prediction is baseline + predicted deviation. It is scored with the same metrics on the same
cases as every other model, and its grouped permutation importance is computed like theirs (heatmort.validation.
importance). Its R² on deviations is the number comparable with Boudreault et al.'s.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from .. import features as FE
from ..utils import get_logger
from . import glm, splines
from .dlnm import dow_dummies

log = get_logger("deviation")


def baseline_design(G: pd.DataFrame, rows: np.ndarray, year0: float) -> np.ndarray:
    nsd = splines.ns_df(G.loc[rows, "doy"].to_numpy(float), 5)
    cols = [np.ones(len(G)), nsd(G["doy"].to_numpy(float)), (G["year"].to_numpy(float) - year0)[:, None],
            dow_dummies(G["dow"].to_numpy()), G["holiday"].fillna(0).to_numpy(float)[:, None]]
    return np.column_stack([c if c.ndim == 2 else c[:, None] for c in cols])


def fit_baseline(G: pd.DataFrame, train: np.ndarray) -> np.ndarray:
    """Expected deaths per row from a province GLM on the training cases (never the test year)."""
    out = np.full(len(G), np.nan)
    y = G["deaths"].to_numpy(float)
    for p in G["prov"].unique():
        rp = (G["prov"] == p).to_numpy()
        tr = rp & train & np.isfinite(y)
        if tr.sum() < 200:
            continue
        y0 = float(G.loc[tr, "year"].mean())
        X = baseline_design(G[rp], tr[rp], y0)
        f = glm.fit_quasipoisson(X[tr[rp]], y[tr], ridge=1e-8)
        out[rp] = f.predict(X)
    return out


def feature_columns(F: pd.DataFrame) -> list[str]:
    return [c for c in F.columns if c not in ("prov", "date", "prov_cat") and FE.feature_group(c) != "season / calendar"]


def deviation_fold(cfg, data, F: pd.DataFrame, G: pd.DataFrame, train: np.ndarray, test: np.ndarray, fold: dict,
                   uses: dict) -> dict:
    import lightgbm as lgb

    from .ml_runner import holdout_rows

    base = fit_baseline(G, train)
    ok = np.isfinite(base)
    train, test = train & ok, test & ok
    y = G["deaths"].to_numpy(float)
    d = y - base
    cols = feature_columns(F)
    p = cfg["models"]["gbm"]
    kw = dict(objective="regression", learning_rate=float(p["learning_rate"]), num_leaves=int(p["num_leaves"]),
              min_child_samples=int(p["min_child_samples"]), subsample=float(p["subsample"]), subsample_freq=1,
              colsample_bytree=float(p["colsample_bytree"]), reg_lambda=1.0, verbose=-1,
              n_jobs=int(cfg.get_path("models.n_jobs", 0)) or None, random_state=int(cfg.get("seed", 1)) % 100000)
    X = F[cols]
    val = holdout_rows(G, train)
    n_iter = int(p["n_estimators"])
    if val.any():
        tr = train & ~val
        m0 = lgb.LGBMRegressor(n_estimators=int(p["n_estimators"]), **kw)
        m0.fit(X[tr], d[tr], eval_set=[(X[val], d[val])],
               callbacks=[lgb.early_stopping(int(p["early_stopping_rounds"]), verbose=False)])
        n_iter = max(20, int(m0.best_iteration_ or p["n_estimators"]))
    m1 = lgb.LGBMRegressor(n_estimators=n_iter, **kw)
    m1.fit(X[train], d[train])

    def predict(Xf: pd.DataFrame, rows: np.ndarray) -> np.ndarray:
        return np.clip(base[rows] + m1.predict(Xf[cols]), 0.05, None)

    mu_tr = predict(F[train], train)
    phi = float(np.mean((y[train] - mu_tr) ** 2 / mu_tr) * len(mu_tr) / max(len(mu_tr) - len(cols), 1))
    m = SimpleNamespace(phi=max(phi, 1.0), n_iter=n_iter, model=m1, cols=cols)
    uses = dict(uses, response="deaths - seasonal baseline (Boudreault et al. 2023)",
                baseline="province quasi-Poisson GLM: ns(doy, 5 df) + year + dow + holiday, training cases",
                loss="squared error")
    return {"m": m, "F": F, "G": G, "train": train, "test": test, "off": np.log(np.clip(base, 1e-9, None)),
            "fold": fold, "uses": uses, "predict": predict, "baseline": base}
