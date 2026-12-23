"""Scoring rules, calibration, discrimination and model-comparison tests.

Count forecasts are scored as negative-binomial predictive distributions NB(mu, size) with
Var = mu + mu²/size (size = inf -> Poisson). Quasi-Poisson dispersion phi maps to size = mu/(phi-1).
MoMo's observed deaths are non-integer (delay/coverage-corrected); for distributional scores (CRPS, log
score, PIT) they are rounded to the nearest integer — the rounding error (<0.5 death) is negligible
relative to the predictive spread; Poisson deviance uses the unrounded values.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import gammaln


# ------------------------------------------------------------------------------------------ point / deviance
def poisson_deviance(y, mu) -> np.ndarray:
    y, mu = np.asarray(y, float), np.clip(np.asarray(mu, float), 1e-10, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(y > 0, y * np.log(y / mu), 0.0)
    return 2 * (t - (y - mu))


def size_from_phi(mu, phi):
    mu = np.asarray(mu, float)
    phi = np.broadcast_to(np.asarray(phi, float), mu.shape)
    with np.errstate(divide="ignore"):
        return np.where(phi > 1.0001, mu / (phi - 1.0), np.inf)


# ------------------------------------------------------------------------------------------ NB distribution
def nb_logpmf(k, mu, size):
    k, mu, size = np.asarray(k, float), np.asarray(mu, float), np.asarray(size, float)
    pois = stats.poisson.logpmf(k, mu)
    with np.errstate(divide="ignore", invalid="ignore"):
        nb = (gammaln(k + size) - gammaln(size) - gammaln(k + 1) + size * np.log(size / (size + mu))
              + k * np.log(mu / (size + mu)))
    return np.where(np.isinf(size), pois, nb)


def nb_cdf(k, mu, size):
    k, mu, size = np.asarray(k, float), np.asarray(mu, float), np.asarray(size, float)
    finite = np.isfinite(size)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(finite, size / (size + mu), 0.5)
    nb = stats.nbinom.cdf(k, np.where(finite, size, 1.0), p)
    return np.where(finite, nb, stats.poisson.cdf(k, mu))


def nb_sample(rng, mu, size, n):
    """n draws per element from NB(mu, size) (Poisson where size is infinite) by inverse CDF of common uniforms:
    the random stream used is the same whatever the parameters, so an element's draws depend only on its own
    (mu, size) and position — predictions that are identical give identical samples (no cross-row coupling)."""
    from scipy import stats

    mu = np.clip(np.asarray(mu, float), 1e-12, None)
    size = np.broadcast_to(np.asarray(size, float), mu.shape)
    u = rng.uniform(size=(n,) + mu.shape)
    fin = np.isfinite(size) & (size > 0)
    s = np.where(fin, size, 1.0)
    nb = stats.nbinom.ppf(u, s[None], (s / (s + mu))[None])
    po = stats.poisson.ppf(u, mu[None])
    return np.where(fin[None], nb, po)


def crps_nb(y, mu, size) -> np.ndarray:
    """Exact CRPS of a NB/Poisson predictive distribution at integer-rounded observations
    (sum over the support of (F(k) - 1{y<=k})^2)."""
    y = np.rint(np.asarray(y, float))
    mu = np.clip(np.nan_to_num(np.asarray(mu, float), nan=1e-6), 1e-6, 1e5)
    size = np.broadcast_to(np.asarray(size, float), mu.shape)
    sd = np.sqrt(mu + np.where(np.isfinite(size), mu ** 2 / np.where(np.isfinite(size), size, 1), 0))
    kmax = int(min(np.nanmax(np.maximum(y, mu + 12 * sd)), 2e5)) + 5
    out = np.empty(len(y))
    chunk = max(1, 2_000_000 // (kmax + 1))
    ks = np.arange(kmax + 1)
    for s in range(0, len(y), chunk):
        sl = slice(s, s + chunk)
        F = nb_cdf(ks[None, :], mu[sl, None], size[sl, None])
        ind = (y[sl, None] <= ks[None, :]).astype(float)
        out[sl] = ((F - ind) ** 2).sum(axis=1)
    return out


def crps_ensemble(y, samples) -> np.ndarray:
    """Fair CRPS of an ensemble / sample predictive distribution. samples: (n_obs, m)."""
    y = np.asarray(y, float)
    X = np.asarray(samples, float)
    m = X.shape[1]
    t1 = np.abs(X - y[:, None]).mean(axis=1)
    Xs = np.sort(X, axis=1)
    i = np.arange(1, m + 1)
    t2 = (2 * (2 * i - m - 1) * Xs).sum(axis=1) / (m * (m - 1)) / 2 if m > 1 else 0.0
    return t1 - t2


def log_score_nb(y, mu, size) -> np.ndarray:
    return -nb_logpmf(np.rint(np.asarray(y, float)), mu, size)


def pit_nb(y, mu, size, rng=None) -> np.ndarray:
    """Randomised PIT for discrete predictive distributions (uniform if calibrated)."""
    rng = rng or np.random.default_rng(0)
    y = np.rint(np.asarray(y, float))
    lo = nb_cdf(y - 1, mu, size)
    hi = nb_cdf(y, mu, size)
    return lo + rng.uniform(size=len(y)) * (hi - lo)


def pit_hist(pit, bins: int = 10) -> np.ndarray:
    h, _ = np.histogram(pit, bins=bins, range=(0, 1))
    return h / max(len(pit), 1)


def interval_coverage(y, mu, size, level: float = 0.9) -> float:
    y = np.rint(np.asarray(y, float))
    a = (1 - level) / 2
    lo = nb_quantile(a, mu, size)
    hi = nb_quantile(1 - a, mu, size)
    return float(np.mean((y >= lo) & (y <= hi)))


def nb_quantile(q, mu, size):
    mu = np.asarray(mu, float)
    size = np.broadcast_to(np.asarray(size, float), mu.shape)
    finite = np.isfinite(size)
    out = stats.poisson.ppf(q, mu)
    if finite.any():
        out = np.where(finite, stats.nbinom.ppf(q, np.where(finite, size, 1.0), np.where(finite, size / (size + mu), 0.5)), out)
    return out


# ------------------------------------------------------------------------------------------ discrimination
def auc(y_true, score) -> float:
    y_true = np.asarray(y_true).astype(bool)
    s = np.asarray(score, float)
    pos, neg = s[y_true], s[~y_true]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = stats.rankdata(np.concatenate([pos, neg]))
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _midrank_auc_components(pos, neg):
    m, n = len(pos), len(neg)
    allv = np.concatenate([pos, neg])
    r = stats.rankdata(allv)
    rp = stats.rankdata(pos)
    rn = stats.rankdata(neg)
    v10 = (r[:m] - rp) / n
    v01 = 1 - (r[m:] - rn) / m
    return v10, v01


def auc_delong(y_true, score) -> dict:
    """AUC with DeLong standard error and 95% CI."""
    y_true = np.asarray(y_true).astype(bool)
    s = np.asarray(score, float)
    pos, neg = s[y_true], s[~y_true]
    if len(pos) < 2 or len(neg) < 2:
        return {"auc": np.nan, "se": np.nan, "lo": np.nan, "hi": np.nan, "n_pos": int(len(pos)), "n_neg": int(len(neg))}
    v10, v01 = _midrank_auc_components(pos, neg)
    a = float(v10.mean())
    se = float(np.sqrt(np.var(v10, ddof=1) / len(pos) + np.var(v01, ddof=1) / len(neg)))
    return {"auc": a, "se": se, "lo": max(0.0, a - 1.96 * se), "hi": min(1.0, a + 1.96 * se),
            "n_pos": int(len(pos)), "n_neg": int(len(neg))}


def auc_delong_paired(y_true, s1, s2) -> dict:
    """Paired DeLong test of two correlated AUCs on the same events."""
    y_true = np.asarray(y_true).astype(bool)
    comps = [_midrank_auc_components(np.asarray(s)[y_true], np.asarray(s)[~y_true]) for s in (s1, s2)]
    v10 = np.vstack([c[0] for c in comps])
    v01 = np.vstack([c[1] for c in comps])
    a = v10.mean(axis=1)
    S = np.cov(v10) / v10.shape[1] + np.cov(v01) / v01.shape[1]
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    z = (a[0] - a[1]) / np.sqrt(var) if var > 0 else np.nan
    return {"auc1": float(a[0]), "auc2": float(a[1]), "diff": float(a[0] - a[1]), "z": float(z),
            "p": float(2 * stats.norm.sf(abs(z))) if np.isfinite(z) else np.nan}


def brier(y_true, p) -> float:
    return float(np.mean((np.asarray(p, float) - np.asarray(y_true, float)) ** 2))


def brier_skill(y_true, p, p_ref) -> float:
    b, r = brier(y_true, p), brier(y_true, p_ref)
    return 1 - b / r if r > 0 else np.nan


def reliability(y_true, p, bins: int = 10) -> pd.DataFrame:
    p = np.asarray(p, float)
    y = np.asarray(y_true, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    df = pd.DataFrame({"bin": idx, "p": p, "y": y})
    return df.groupby("bin").agg(p_mean=("p", "mean"), obs_freq=("y", "mean"), n=("y", "size")).reset_index()


# ------------------------------------------------------------------------------------------ comparisons
def newey_west_var(d: np.ndarray, lag: int) -> float:
    d = np.asarray(d, float)
    d = d - d.mean()
    n = len(d)
    v = np.dot(d, d) / n
    for l in range(1, min(lag, n - 1) + 1):
        w = 1 - l / (lag + 1)
        v += 2 * w * np.dot(d[l:], d[:-l]) / n
    return v / n


def diebold_mariano(loss_a, loss_b, lag: int = 14) -> dict:
    """DM test of equal expected loss (a − b < 0 favours a), HAC variance + Harvey–Leybourne–Newbold
    small-sample correction; t distribution with n−1 df."""
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 10:
        return {"mean_diff": np.nan, "stat": np.nan, "p": np.nan, "n": n}
    v = newey_west_var(d, lag)
    stat = d.mean() / np.sqrt(v) if v > 0 else np.nan
    h = lag + 1
    corr = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n) if n > 2 * h else 1.0
    stat_c = stat * corr
    return {"mean_diff": float(d.mean()), "stat": float(stat_c), "p": float(2 * stats.t.sf(abs(stat_c), n - 1)), "n": n}


def holm(pvals: list[float]) -> np.ndarray:
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    m = len(p)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def block_bootstrap_indices(n: int, block: int, rng) -> np.ndarray:
    """Moving-block bootstrap indices (circular), preserving within-block autocorrelation."""
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n, nb)
    idx = (starts[:, None] + np.arange(block)[None, :]).reshape(-1) % n
    return idx[:n]


def block_bootstrap_ci(values: np.ndarray, stat=np.mean, block: int = 28, n_boot: int = 1000, seed: int = 0,
                       level: float = 0.95) -> tuple[float, float, float]:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) < 3:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    bs = np.array([stat(v[block_bootstrap_indices(len(v), block, rng)]) for _ in range(n_boot)])
    a = (1 - level) / 2
    return float(stat(v)), float(np.quantile(bs, a)), float(np.quantile(bs, 1 - a))


def oe_ratio(y, mu) -> dict:
    """Observed/expected ratio with an exact Poisson CI on the observed total (calibration on extremes)."""
    o, e = float(np.nansum(y)), float(np.nansum(mu))
    lo = stats.chi2.ppf(0.025, 2 * o) / 2 if o > 0 else 0.0
    hi = stats.chi2.ppf(0.975, 2 * (o + 1)) / 2
    return {"O": o, "E": e, "OE": o / e if e > 0 else np.nan, "lo": lo / e if e > 0 else np.nan, "hi": hi / e if e > 0 else np.nan}


def score_frame(y, mu, size) -> pd.DataFrame:
    """Per-observation scores: deviance, CRPS, log score, PIT."""
    return pd.DataFrame({"dev": poisson_deviance(y, mu), "crps": crps_nb(y, mu, size), "logs": log_score_nb(y, mu, size),
                         "pit": pit_nb(y, mu, size), "ae": np.abs(np.asarray(y, float) - np.asarray(mu, float))})
