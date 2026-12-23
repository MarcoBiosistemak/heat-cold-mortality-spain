"""ML count models with a common interface (Poisson objectives accept MoMo's non-integer targets; log(pop)
enters as an offset/init score so trees model RATES and the population trend is not a tree split).

  gbm           LightGBM, Poisson objective, one model across provinces (province = categorical feature)
  gbm_pollution LightGBM + O3/PM/NO2 (sensitivity: 'direct' temperature effect given pollution)
  gbm_monotone  LightGBM on heat-excess / cold-excess features with monotone(+) constraints around a
                province reference (P75 of training temperatures) — a guaranteed U/J-shaped response
  xgb           XGBoost count:poisson
  ebm           Explainable Boosting Machine (interpret), Poisson deviance, additive shape functions + pairs
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..utils import get_logger

log = get_logger("ml")
NON_FEATURES = {"prov", "date", "prov_cat"}


def _xy(F: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    X = F[cols].copy()
    if "prov_cat" in cols:
        X["prov_cat"] = X["prov_cat"].astype("category")
    return X


@dataclass
class CountModel:
    name: str
    params: dict
    cols: list = field(default_factory=list)
    model: object = None
    phi: float = 1.0
    n_iter: int | None = None
    categories: list = field(default_factory=list)

    # ----------------------------------------------------------------------------- columns
    def select(self, F: pd.DataFrame) -> list[str]:
        cols = [c for c in F.columns if c not in NON_FEATURES]
        if self.name == "ebm":
            keep = ["tmean_l0", "tmean_l1", "tmean_l2", "tanom_ma0_2", "tanom_ma3_10", "tpct_l0", "tpct_ma0_2",
                    "tpct_ma3_21", "tnight_l0", "tday_l0", "humidex_mean_l0", "doy_sin", "doy_cos", "dow", "holiday",
                    "year_c", "prov_tavg", "prov_tiqr", "share80"]
            cols = [c for c in keep if c in F.columns]
        return cols + ["prov_cat"]

    def _prep(self, F: pd.DataFrame) -> pd.DataFrame:
        F = F.copy()
        F["prov_cat"] = pd.Categorical(F["prov"].astype(int), categories=self.categories or sorted(F["prov"].unique()))
        return F

    # ----------------------------------------------------------------------------- fit/predict
    def fit(self, F: pd.DataFrame, y: np.ndarray, offset: np.ndarray, F_val=None, y_val=None, off_val=None,
            n_iter: int | None = None) -> "CountModel":
        self.categories = sorted(F["prov"].astype(int).unique())
        F = self._prep(F)
        if not self.cols:
            self.cols = self.select(F)
        X = _xy(F, self.cols)
        p = self.params
        if self.name.startswith("gbm"):
            import lightgbm as lgb

            mono = [1 if (c.startswith("hx_") or c.startswith("cx_")) else 0 for c in self.cols] \
                if self.name == "gbm_monotone" else None
            kw = dict(objective="poisson", n_estimators=n_iter or int(p["n_estimators"]), learning_rate=float(p["learning_rate"]),
                      num_leaves=int(p["num_leaves"]), min_child_samples=int(p["min_child_samples"]),
                      subsample=float(p["subsample"]), subsample_freq=1, colsample_bytree=float(p["colsample_bytree"]),
                      reg_lambda=1.0, verbose=-1, n_jobs=int(p.get("n_jobs", 0)) or None,
                      random_state=int(p.get("seed", 1)))
            if mono:
                kw["monotone_constraints"] = mono
                kw["monotone_constraints_method"] = "advanced"
            m = lgb.LGBMRegressor(**kw)
            fit_kw = dict(init_score=offset, categorical_feature=["prov_cat"])
            if F_val is not None and n_iter is None:
                Fv = self._prep(F_val)
                fit_kw.update(eval_set=[(_xy(Fv, self.cols), y_val)], eval_init_score=[off_val],
                              callbacks=[lgb.early_stopping(int(p["early_stopping_rounds"]), verbose=False)])
            m.fit(X, y, **fit_kw)
            self.n_iter = int(m.best_iteration_) if getattr(m, "best_iteration_", None) else (n_iter or int(p["n_estimators"]))
            self.model = m
        elif self.name == "xgb":
            import xgboost as xgb

            kw = dict(objective="count:poisson", n_estimators=n_iter or int(p["n_estimators"]), learning_rate=float(p["learning_rate"]),
                      max_depth=6, subsample=float(p["subsample"]), colsample_bytree=float(p["colsample_bytree"]),
                      tree_method="hist", enable_categorical=True, max_delta_step=0.7, random_state=int(p.get("seed", 1)),
                      n_jobs=int(p.get("n_jobs", 0)) or None)
            if F_val is not None and n_iter is None:
                kw["early_stopping_rounds"] = int(p["early_stopping_rounds"])
            m = xgb.XGBRegressor(**kw)
            fit_kw = dict(base_margin=offset, verbose=False)
            if F_val is not None and n_iter is None:
                Fv = self._prep(F_val)
                fit_kw.update(eval_set=[(_xy(Fv, self.cols), y_val)], base_margin_eval_set=[off_val])
            m.fit(X, y, **fit_kw)
            bi = getattr(m, "best_iteration", None)
            self.n_iter = int(bi) + 1 if bi is not None else (n_iter or int(p["n_estimators"]))
            self.model = m
        elif self.name == "ebm":
            from interpret.glassbox import ExplainableBoostingRegressor

            Xe = X.copy()
            Xe["prov_cat"] = Xe["prov_cat"].astype(str)
            m = ExplainableBoostingRegressor(objective="poisson_deviance", max_bins=int(p.get("max_bins", 128)),
                                             interactions=int(p.get("interactions", 10)), outer_bags=4,
                                             random_state=int(p.get("seed", 1)), n_jobs=int(p.get("n_jobs", 0)) or -1)
            ok = np.isfinite(Xe.drop(columns=["prov_cat"]).to_numpy(float)).all(axis=1)
            m.fit(Xe[ok], y[ok], init_score=offset[ok])
            self.model = m
            self.n_iter = None
        else:
            raise ValueError(self.name)
        mu = self.predict_prepped(F, offset)
        resid = (y - mu) ** 2 / np.maximum(mu, 1e-9)
        self.phi = float(max(1.0, np.nanmean(resid)))
        return self

    def predict_prepped(self, F: pd.DataFrame, offset: np.ndarray) -> np.ndarray:
        X = _xy(F, self.cols)
        if self.name.startswith("gbm"):
            return np.exp(self.model.predict(X, raw_score=True) + offset)
        if self.name == "xgb":
            import xgboost as xgb

            d = xgb.DMatrix(X, base_margin=offset, enable_categorical=True)
            return self.model.get_booster().predict(d)
        if self.name == "ebm":
            Xe = X.copy()
            Xe["prov_cat"] = Xe["prov_cat"].astype(str)
            out = np.full(len(Xe), np.nan)
            ok = np.isfinite(Xe.drop(columns=["prov_cat"]).to_numpy(float)).all(axis=1)
            if ok.any():
                # Poisson EBM predicts on the response scale: exp(score + init_score)
                out[ok] = (self.model.predict(Xe[ok], init_score=offset[ok]) if _ebm_has_init(self.model)
                           else self.model.predict(Xe[ok]) * np.exp(offset[ok]))
            return out
        raise ValueError(self.name)

    def predict(self, F: pd.DataFrame, offset: np.ndarray) -> np.ndarray:
        return self.predict_prepped(self._prep(F), offset)

    def contributions(self, F: pd.DataFrame) -> pd.DataFrame | None:
        """Exact TreeSHAP contributions on the log-rate scale (LightGBM/XGBoost built-ins)."""
        Fp = self._prep(F)
        X = _xy(Fp, self.cols)
        if self.name.startswith("gbm"):
            c = self.model.predict(X, pred_contrib=True)
        elif self.name == "xgb":
            import xgboost as xgb

            c = self.model.get_booster().predict(xgb.DMatrix(X, enable_categorical=True), pred_contribs=True)
        else:
            return None
        return pd.DataFrame(np.asarray(c)[:, : len(self.cols) + 1], columns=self.cols + ["bias"], index=F.index)


def _ebm_has_init(m) -> bool:
    """EBM regressors predict on the response scale; with a Poisson objective interpret returns exp(score) and
    accepts init_score in predict from 0.6 on. Detect the signature once."""
    import inspect

    try:
        return "init_score" in inspect.signature(m.predict).parameters
    except (TypeError, ValueError):
        return False


def monotone_features(F: pd.DataFrame, refs: dict[int, dict], ref_pct: int = 75, L: int = 21) -> pd.DataFrame:
    """Heat/cold excess features around a province reference temperature; raw temperature features dropped."""
    from ..features import temperature_columns

    out = F.drop(columns=temperature_columns(list(F.columns))).copy()
    ref = F["prov"].map({p: r["pcts"][ref_pct] for p, r in refs.items()}).to_numpy(float)
    for l in range(L + 1):
        t = F[f"tmean_l{l}"].to_numpy(float)
        out[f"hx_l{l}"] = np.where(np.isfinite(t), np.maximum(t - ref, 0), np.nan)
        out[f"cx_l{l}"] = np.where(np.isfinite(t), np.maximum(ref - t, 0), np.nan)
    if "tnight_l0" in F:
        out["hx_night"] = np.maximum(F["tnight_l0"].to_numpy(float) - (ref - 6.0), 0)
    return out
