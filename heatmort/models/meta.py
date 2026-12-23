"""Multivariate random-effects meta-regression (REML) and BLUPs — a numpy mirror of R ``mixmeta``.

y_i (k) = X_i beta + b_i + e_i,  b_i ~ N(0, Psi),  e_i ~ N(0, S_i),  X_i = I_k ⊗ x_i'
Psi: 'unstructured' (Cholesky-parametrised, as mixmeta's default) or 'diag'; method 'reml' | 'ml' | 'fixed'.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats


@dataclass
class MetaFit:
    beta: np.ndarray            # (k*q,)
    vcov_beta: np.ndarray
    psi: np.ndarray             # (k, k)
    blup: np.ndarray            # (m, k)
    vcov_blup: np.ndarray       # (m, k, k)
    fitted: np.ndarray          # (m, k)  X_i beta
    loglik: float
    q_stat: float
    q_df: int
    q_p: float
    i2: float
    wald: dict
    converged: bool
    k: int
    q: int
    loading: np.ndarray | None = None   # (m, k, k*q): d blup_i / d beta = (I - Psi Sigma_i^-1) X_i

    def predict(self, x_new: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Population-average coefficients for new meta-predictor rows x_new (n, q) (with intercept)."""
        x_new = np.atleast_2d(x_new)
        out, V = [], []
        for x in x_new:
            X = np.kron(np.eye(self.k), x[None, :])
            out.append(X @ self.beta)
            V.append(X @ self.vcov_beta @ X.T)
        return np.array(out), np.array(V)


def _chol_from_par(par: np.ndarray, k: int, struct: str) -> np.ndarray:
    if struct == "diag":
        return np.diag(np.exp(par))
    L = np.zeros((k, k))
    L[np.tril_indices(k)] = par
    L[np.diag_indices(k)] = np.exp(np.diag(L))
    return L


def _gls(y, S, X, psi):
    m, k = y.shape
    A = np.zeros((X.shape[2], X.shape[2]))
    b = np.zeros(X.shape[2])
    Sinv, logdet = [], 0.0
    for i in range(m):
        Sig = S[i] + psi
        c, low = np.linalg.cholesky(Sig), True
        inv = np.linalg.inv(Sig)
        Sinv.append(inv)
        logdet += 2 * np.log(np.diag(c)).sum()
        A += X[i].T @ inv @ X[i]
        b += X[i].T @ inv @ y[i]
    Ainv = np.linalg.pinv(A)
    beta = Ainv @ b
    quad = sum(float((y[i] - X[i] @ beta) @ Sinv[i] @ (y[i] - X[i] @ beta)) for i in range(m))
    return beta, Ainv, Sinv, logdet, quad, A


def mvmeta(y: np.ndarray, S: np.ndarray, xmeta: np.ndarray | None = None, method: str = "reml",
           struct: str = "unstructured") -> MetaFit:
    y = np.asarray(y, dtype=float)
    S = np.asarray(S, dtype=float)
    m, k = y.shape
    xm = np.ones((m, 1)) if xmeta is None else np.column_stack([np.ones(m), np.asarray(xmeta, dtype=float)])
    q = xm.shape[1]
    X = np.stack([np.kron(np.eye(k), xm[i][None, :]) for i in range(m)])        # (m, k, k*q)
    p = k * q

    def nll(par):
        psi = 0.0 if method == "fixed" else (lambda L: L @ L.T)(_chol_from_par(par, k, struct))
        try:
            beta, Ainv, _, logdet, quad, A = _gls(y, S, X, psi)
        except np.linalg.LinAlgError:
            return 1e12
        val = 0.5 * (logdet + quad)
        if method == "reml":
            sign, ld = np.linalg.slogdet(A)
            val += 0.5 * ld
        return val

    converged = True
    if method == "fixed":
        par = np.array([])
        psi = np.zeros((k, k))
    else:
        # starting values: method-of-moments-like diagonal (between-province variance of the coefficients)
        v0 = np.maximum(np.var(y, axis=0) - np.mean([np.diag(s) for s in S], axis=0), 1e-4 * np.var(y, axis=0) + 1e-8)
        if struct == "diag":
            par0 = 0.5 * np.log(v0)
        else:
            L0 = np.diag(np.sqrt(v0))
            par0 = L0[np.tril_indices(k)].copy()
            di = np.diag_indices(k)
            Ltmp = np.zeros((k, k))
            Ltmp[np.tril_indices(k)] = par0
            Ltmp[di] = np.log(np.diag(Ltmp))
            par0 = Ltmp[np.tril_indices(k)]
        if struct == "diag":
            bounds = [(-20.0, 6.0)] * len(par0)
        else:
            tri = np.tril_indices(k)
            bounds = [(-20.0, 6.0) if i == j else (-1e3, 1e3) for i, j in zip(*tri)]
        par0 = np.clip(par0, [b[0] for b in bounds], [b[1] for b in bounds])
        res = optimize.minimize(nll, par0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 2000})
        if not res.success:
            res2 = optimize.minimize(nll, res.x, method="Nelder-Mead", bounds=bounds,
                                     options={"maxiter": 20000, "xatol": 1e-8, "fatol": 1e-10})
            res = res2 if res2.fun <= res.fun else res
            converged = bool(res.success)
        par = res.x
        L = _chol_from_par(par, k, struct)
        psi = L @ L.T
    beta, Vb, Sinv, logdet, quad, A = _gls(y, S, X, psi)
    blup = np.zeros((m, k))
    Vblup = np.zeros((m, k, k))
    fitted = np.zeros((m, k))
    loading = np.zeros((m, k, X.shape[2]))
    for i in range(m):
        fit = X[i] @ beta
        fitted[i] = fit
        if method == "fixed":
            blup[i], Vblup[i] = fit, X[i] @ Vb @ X[i].T
            loading[i] = X[i]
            continue
        G = psi @ Sinv[i]
        loading[i] = (np.eye(k) - G) @ X[i]
        blup[i] = fit + G @ (y[i] - fit)
        # as mixmeta::blup(vcov=TRUE): X V_beta X' + Psi - Psi Sigma^-1 Psi
        Vblup[i] = X[i] @ Vb @ X[i].T + psi - G @ psi
        Vblup[i] = 0.5 * (Vblup[i] + Vblup[i].T)
    # Cochran's Q (fixed-effects) and multivariate I²
    _, _, Sinv0, _, Q, _ = _gls(y, S, X, np.zeros((k, k)))
    qdf = m * k - p
    i2 = max(0.0, (Q - qdf) / Q) if Q > 0 else 0.0
    wald = {}
    if q > 1:
        for j in range(1, q):
            idx = [jj * q + j for jj in range(k)]
            b = beta[idx]
            V = Vb[np.ix_(idx, idx)]
            w = float(b @ np.linalg.pinv(V) @ b)
            wald[j] = {"stat": w, "df": k, "p": float(stats.chi2.sf(w, k))}
    return MetaFit(beta=beta, vcov_beta=Vb, psi=psi, blup=blup, vcov_blup=Vblup, fitted=fitted,
                   loglik=-nll(par) if method != "fixed" else -0.5 * (logdet + quad), q_stat=float(Q), q_df=int(qdf),
                   q_p=float(stats.chi2.sf(Q, qdf)) if qdf > 0 else np.nan, i2=float(i2), wald=wald,
                   converged=converged, k=k, q=q, loading=loading)
