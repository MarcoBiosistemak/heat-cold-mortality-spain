"""Spline bases that reproduce R's ``splines::ns`` / ``splines::bs`` and ``dlnm::crossbasis`` / ``logknots``.

* ns: natural cubic spline, linear beyond the boundary knots (R: same), intercept optional.
* bs: B-spline of any degree (Wu et al. use degree 2 with one knot at P80).
* crossbasis: column order as dlnm (variable basis outer, lag basis inner), lags 0..L, NaN where lags are
  unavailable (the first L rows of each series).
The span of each basis equals R's; the parametrisation can differ by an orthogonal rotation (R's LINPACK
QR vs LAPACK), which leaves fitted values, curves, MMTs and attributable numbers unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import BSpline


def _design(t: np.ndarray, x: np.ndarray, k: int, deriv: int = 0) -> np.ndarray:
    n = len(t) - k - 1
    out = np.empty((len(x), n))
    for j in range(n):
        c = np.zeros(n)
        c[j] = 1.0
        b = BSpline(t, c, k, extrapolate=True)
        out[:, j] = b.derivative(deriv)(x) if deriv else b(x)
    return out


@dataclass
class NS:
    knots: np.ndarray
    boundary: tuple[float, float]
    intercept: bool = False
    _proj: np.ndarray = field(default=None, repr=False)

    def __post_init__(self):
        self.knots = np.sort(np.asarray(self.knots, dtype=float))
        b0, b1 = map(float, self.boundary)
        self.boundary = (b0, b1)
        self._t = np.concatenate([[b0] * 4, self.knots, [b1] * 4])
        const = _design(self._t, np.array([b0, b1]), 3, deriv=2)
        if not self.intercept:
            const = const[:, 1:]
        q, _ = np.linalg.qr(const.T, mode="complete")
        self._proj = q[:, 2:]          # orthogonal complement of the boundary 2nd-derivative constraints

    @property
    def df(self) -> int:
        return len(self.knots) + 1 + int(self.intercept)

    def _raw(self, x: np.ndarray) -> np.ndarray:
        b0, b1 = self.boundary
        x = np.asarray(x, dtype=float)
        inside = (x >= b0) & (x <= b1)
        B = np.empty((len(x), len(self._t) - 4))
        if inside.any():
            B[inside] = _design(self._t, x[inside], 3)
        for side, b in ((x < b0, b0), (x > b1, b1)):
            if side.any():
                v = _design(self._t, np.array([b]), 3)
                d = _design(self._t, np.array([b]), 3, deriv=1)
                B[side] = v + (x[side] - b)[:, None] * d
        return B if self.intercept else B[:, 1:]

    def __call__(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        out = np.full((len(x), self.df), np.nan)
        ok = np.isfinite(x)
        if ok.any():
            out[ok] = self._raw(x[ok]) @ self._proj
        return out


@dataclass
class BS:
    knots: np.ndarray
    boundary: tuple[float, float]
    degree: int = 3
    intercept: bool = False

    def __post_init__(self):
        self.knots = np.sort(np.asarray(self.knots, dtype=float))
        b0, b1 = map(float, self.boundary)
        self.boundary = (b0, b1)
        k = self.degree
        self._t = np.concatenate([[b0] * (k + 1), self.knots, [b1] * (k + 1)])

    @property
    def df(self) -> int:
        return len(self.knots) + self.degree + int(self.intercept)

    def __call__(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        out = np.full((len(x), self.df), np.nan)
        ok = np.isfinite(x)
        if ok.any():
            B = _design(self._t, x[ok], self.degree)
            out[ok] = B if self.intercept else B[:, 1:]
        return out


@dataclass
class Linear:
    """Linear 'basis' (dlnm fun='lin')."""
    df: int = 1

    def __call__(self, x) -> np.ndarray:
        return np.asarray(x, dtype=float)[:, None]


def logknots(maxlag: int, nk: int) -> np.ndarray:
    """dlnm::logknots(c(0, maxlag), nk): knots equally spaced on the log scale."""
    rng = (0.0, float(maxlag))
    return rng[0] + np.exp(((1 + np.log(rng[1])) / (nk + 1)) * np.arange(1, nk + 1) - 1)


@dataclass
class Constant:
    """Degenerate basis (one all-zero column) used when the variable has a single value."""
    df: int = 1

    def __call__(self, x) -> np.ndarray:
        return np.zeros((len(np.asarray(x)), 1))


def ns_df(x, df: int, intercept: bool = False):
    """R ns(x, df=): interior knots at equally spaced quantiles."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(np.unique(x)) < 2:
        return Constant()
    nk = df - 1 - int(intercept)
    knots = np.quantile(x, np.linspace(0, 1, nk + 2)[1:-1]) if nk > 0 else np.array([])
    return NS(knots, (x.min(), x.max()), intercept)


def lag_matrix(x: np.ndarray, L: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    n = len(x)
    out = np.full((n, L + 1), np.nan)
    for l in range(L + 1):
        out[l:, l] = x[: n - l]
    return out


@dataclass
class CrossBasis:
    var: object               # NS / BS / Linear evaluated on exposure values
    lag: object               # NS (intercept=True) evaluated on 0..L
    L: int

    @property
    def lagbasis(self) -> np.ndarray:
        return self.lag(np.arange(self.L + 1, dtype=float))

    @property
    def ncol(self) -> int:
        return self.var.df * self.lagbasis.shape[1]

    def __call__(self, x: np.ndarray, lagged: np.ndarray | None = None) -> np.ndarray:
        """x: one contiguous daily series (or pass ``lagged`` (n, L+1) directly)."""
        X = lag_matrix(x, self.L) if lagged is None else lagged
        n = X.shape[0]
        Bl = self.lagbasis
        vb = self.var(X.reshape(-1)).reshape(n, self.L + 1, self.var.df)
        out = np.einsum("nlv,lk->nvk", vb, Bl).reshape(n, -1)       # var outer, lag inner (as dlnm)
        return out

    def reduce_overall(self) -> np.ndarray:
        """M such that overall-cumulative coef (var.df) = M @ crossbasis coef."""
        s = self.lagbasis.sum(axis=0)                                  # (nlag_df,)
        return np.kron(np.eye(self.var.df), s[None, :])

    def reduce_lag(self, value: float, cen: float) -> np.ndarray:
        """M_lag such that lag-specific effect at exposure=value (vs cen) over lags 0..L = M_lag @ coef."""
        dv = (self.var(np.array([value])) - self.var(np.array([cen])))[0]
        return np.kron(dv[None, :], self.lagbasis)                    # (L+1, ncol)


def dlnm_temperature_basis(x_ref: np.ndarray, knots_pct=(10, 75, 90), L: int = 21, lag_nk: int = 3) -> CrossBasis:
    """The Gasparrini/Ballester/Janoš specification: ns(temp, knots P10/P75/P90), ns(lag, logknots(L, 3))."""
    xr = np.asarray(x_ref, dtype=float)
    xr = xr[np.isfinite(xr)]
    var = NS(np.percentile(xr, knots_pct), (xr.min(), xr.max()), intercept=False)
    lag = NS(logknots(L, lag_nk), (0.0, float(L)), intercept=True)
    return CrossBasis(var, lag, L)
