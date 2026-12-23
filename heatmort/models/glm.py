"""Quasi-Poisson GLM by IRLS (numpy), with offsets and non-integer responses (MoMo corrected counts)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class GLMFit:
    coef: np.ndarray
    vcov: np.ndarray          # quasi-Poisson: phi * (X'WX)^-1
    phi: float
    deviance: float
    df_resid: int
    converged: bool
    n_iter: int

    def predict(self, X: np.ndarray, offset: np.ndarray | None = None) -> np.ndarray:
        eta = X @ self.coef + (0 if offset is None else offset)
        return np.exp(np.clip(eta, -30, 30))

    @property
    def qaic_like(self) -> float:
        return self.deviance / self.phi + 2 * len(self.coef)


def fit_quasipoisson(X: np.ndarray, y: np.ndarray, offset: np.ndarray | None = None, maxit: int = 50,
                     tol: float = 1e-9, ridge: float = 0.0) -> GLMFit:
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    off = np.zeros(len(y)) if offset is None else np.asarray(offset, float)
    mu = np.maximum(y, 0.5) if np.all(np.isfinite(y)) else np.full(len(y), np.nanmean(y))
    eta = np.log(mu)
    beta = np.zeros(X.shape[1])
    dev_old = np.inf
    converged = False
    it = 0
    for it in range(1, maxit + 1):
        z = eta - off + (y - mu) / mu
        w = mu
        XtW = X.T * w
        A = XtW @ X
        if ridge:
            A = A + ridge * np.eye(A.shape[0])
        try:
            beta = np.linalg.solve(A, XtW @ z)
        except np.linalg.LinAlgError:
            beta = np.linalg.lstsq(A, XtW @ z, rcond=None)[0]
        eta = X @ beta + off
        mu = np.exp(np.clip(eta, -30, 30))
        with np.errstate(divide="ignore", invalid="ignore"):
            dev = 2 * np.sum(np.where(y > 0, y * np.log(y / mu), 0) - (y - mu))
        if abs(dev - dev_old) / (abs(dev) + 0.1) < tol:
            converged = True
            break
        dev_old = dev
    p = X.shape[1]
    df_resid = max(len(y) - np.linalg.matrix_rank(X), 1)
    phi = float(np.sum((y - mu) ** 2 / mu) / df_resid)
    A = (X.T * mu) @ X
    try:
        inv = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        inv = np.linalg.pinv(A)
    return GLMFit(coef=beta, vcov=phi * inv, phi=phi, deviance=float(dev), df_resid=int(df_resid),
                  converged=converged, n_iter=it)
