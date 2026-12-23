"""AutoML challenger (FLAML): a search over LightGBM, XGBoost, random forest and extra trees with their
hyper-parameters, on the SAME features, cases and folds as every other model.

Set-up that keeps it comparable and leak-free:
  * the search happens INSIDE each fold, on the training years only: candidates are fitted on the training years
    minus the last one and ranked on that last training year (a temporal hold-out, like the GBM early stopping);
    the winning configuration is then refitted on all training years; the test year is never seen;
  * counts with a population offset are modelled as RATES per 100,000 with the population as sample weight
    (equivalent to the Poisson offset model); LightGBM / XGBoost use Poisson objectives; candidates are ranked by
    the Poisson deviance of the predicted COUNTS;
  * the search is bounded by a number of trials (``models.automl.max_iter``), not by wall time, so it is
    reproducible (same data + seed -> same model; the leakage canary relies on it);
  * the predictive distribution is quasi-Poisson / negative binomial with the dispersion measured on the hold-out
    year (out of sample), so the AutoML model is scored with the same distributional metrics (CRPS, PIT, coverage).
Missing feature values (series starts) are imputed with training medians (random forests cannot take NaN).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..utils import get_logger

log = get_logger("automl")
DROP = {"prov", "date", "prov_cat"}


def _poisson_metric(X_val, y_val, estimator, labels, X_train, y_train, weight_val=None, weight_train=None, *args, **kw):
    w = np.ones(len(y_val)) if weight_val is None else np.asarray(weight_val, float)
    mu = np.clip(np.asarray(estimator.predict(X_val), float), 1e-9, None) * w
    y = np.asarray(y_val, float) * w
    dev = 2 * np.mean(np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0.0) - (y - mu))
    return float(dev), {"poisson_deviance": float(dev)}


class AutoMLCount:
    """Same interface as heatmort.models.ml.CountModel: fit(F, y, offset, ...), predict(F, offset), phi."""

    def __init__(self, params: dict):
        self.name = "automl"
        self.params = params
        self.cols: list[str] = []
        self.medians: pd.Series | None = None
        self.model = None
        self.phi = 1.0
        self.n_iter = None
        self.best_estimator: str | None = None
        self.best_config: dict | None = None
        self.search_log: list[dict] = []

    def _X(self, F: pd.DataFrame) -> pd.DataFrame:
        X = F[self.cols].astype(float)
        return X.fillna(self.medians)

    def fit(self, F: pd.DataFrame, y: np.ndarray, offset: np.ndarray, F_val=None, y_val=None, off_val=None, n_iter=None):
        """F/y/offset: the search-training rows; F_val/...: the temporal hold-out (last training year). The final
        model is refitted on search-training + hold-out rows (= all training rows of the fold)."""
        from flaml import AutoML
        from sklearn.base import clone

        p = self.params
        self.cols = [c for c in F.columns if c not in DROP]
        allF = F if F_val is None else pd.concat([F, F_val])
        self.medians = allF[self.cols].astype(float).median()
        w_tr = np.exp(offset)
        rate_tr = np.asarray(y, float) / w_tr
        Xtr = self._X(F)
        kw = dict(task="regression", metric=_poisson_metric, estimator_list=list(p.get("estimators", ["lgbm", "xgboost", "rf", "extra_tree"])),
                  max_iter=int(p.get("max_iter", 40)), time_budget=-1, seed=int(p.get("seed", 1)) % 100000,
                  n_jobs=int(p.get("n_jobs", 0)) or -1, verbose=0, retrain_full=False,
                  custom_hp={"lgbm": {"objective": {"domain": "poisson"}}, "xgboost": {"objective": {"domain": "count:poisson"}}})
        automl = AutoML()
        if F_val is not None and len(F_val):
            w_v = np.exp(off_val)
            automl.fit(X_train=Xtr, y_train=rate_tr, sample_weight=w_tr, X_val=self._X(F_val), y_val=np.asarray(y_val, float) / w_v,
                       sample_weight_val=w_v, **kw)
            mu_v = np.clip(automl.predict(self._X(F_val)), 1e-9, None) * w_v
            yv = np.asarray(y_val, float)
            self.phi = float(max(1.0, np.mean((yv - mu_v) ** 2 / mu_v)))       # out-of-sample dispersion
            Xall = pd.concat([Xtr, self._X(F_val)])
            rall = np.concatenate([rate_tr, np.asarray(y_val, float) / w_v])
            wall = np.concatenate([w_tr, w_v])
        else:
            automl.fit(X_train=Xtr, y_train=rate_tr, sample_weight=w_tr, eval_method="holdout", split_ratio=0.2, **kw)
            Xall, rall, wall = Xtr, rate_tr, w_tr
        self.best_estimator = automl.best_estimator
        self.best_config = dict(automl.best_config or {})
        est = clone(automl.model.estimator)
        if "random_state" in est.get_params():
            est.set_params(random_state=int(p.get("seed", 1)) % 100000)      # reproducible refit (forests)
        est.fit(Xall, rall, sample_weight=wall)
        self.model = est
        if F_val is None:
            mu = np.clip(est.predict(Xall), 1e-9, None) * wall
            self.phi = float(max(1.0, np.mean((rall * wall - mu) ** 2 / mu)))
        log.info("automl: best %s %s (phi %.2f)", self.best_estimator, self.best_config, self.phi)
        return self

    def predict(self, F: pd.DataFrame, offset: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(self.model.predict(self._X(F)), float), 1e-9, None) * np.exp(offset)

    def contributions(self, F: pd.DataFrame):
        return None
