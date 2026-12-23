"""Paper 1: how the burden depends on the optimum temperature, and how well the data locate it.

Usage: python p1_optimum.py BLUP_PYTHON.parquet PROV_TMEAN.parquet FORWARD_DEATHS.parquet OUTDIR
  BLUP_PYTHON     outputs/dlnm/blup_python.parquet (curve coefficients, their covariance and the loadings of the joint draws)
  PROV_TMEAN      date x province, daily mean temperature
  FORWARD_DEATHS  date x province (usable days), mean daily deaths of the day and the next 21
Writes p1_optimum_curve.csv (national heat and cold deaths with every province's optimum at the same percentile, 40-95) and
p1_mmt.parquet (estimated optimum per province with its 95% interval); prints the burden with the optimum fixed at its estimate and
with the optimum located again in each of 1,000 joint draws.
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, os.environ.get("HEATMORT_SRC", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
from heatmort.models import splines

bp = pd.read_parquet(sys.argv[1]); bp = bp[bp.subgroup == "all"].copy(); bp["prov"] = bp.prov.astype(int)
T, F = pd.read_parquet(sys.argv[2]), pd.read_parquet(sys.argv[3]); T.columns = T.columns.astype(int); F.columns = F.columns.astype(int); T = T.loc[F.index]
OUT = Path(sys.argv[4]); rng = np.random.default_rng(7); N = 1000; PCT = np.arange(40, 96)
H0, H1, C0, C1 = (np.zeros(N) for _ in range(4)); hp, cp_ = np.zeros(len(PCT)), np.zeros(len(PCT)); rows = []; Z = None
for r in bp.itertuples():
    b = np.array(r.blup); q = len(b); V = np.array(r.blup_vcov).reshape(q, q); ns = splines.NS(np.array(r.knots), tuple(r.boundary)); x = T[r.prov].to_numpy(); f = F[r.prov].to_numpy()
    A = np.array(r.blup_loading).reshape(q, -1); VB = np.array(r.vcov_beta).reshape(A.shape[1], A.shape[1])
    Z = rng.multivariate_normal(np.zeros(A.shape[1]), VB, size=N, method="svd") if Z is None else Z
    S = V - A @ VB @ A.T; w, U = np.linalg.eigh((S + S.T) / 2); sims = b + Z @ A.T + rng.standard_normal((N, q)) @ (U * np.sqrt(np.clip(w, 0, None))).T
    grid = np.linspace(*np.percentile(x, [1, 99]), 300); BG = ns(grid); m0 = grid[np.argmin(BG @ b)]; mi = grid[np.argmin(BG @ sims.T, axis=0)]
    lx = ns(x) @ b
    for i, p in enumerate(PCT):
        c = np.percentile(x, p); an = (1 - np.exp(-(lx - (ns(np.array([c])) @ b)[0]))) * f; hp[i] += an[x > c].sum(); cp_[i] += an[x <= c].sum()
    gx = np.linspace(x.min(), x.max(), 400); wt = np.bincount(np.clip(np.searchsorted(gx, x), 0, 399), f, 400); lp = ns(gx) @ sims.T        # temperatures binned for the draws
    a0 = (1 - np.exp(-(lp - ns(np.array([m0])) @ sims.T))) * wt[:, None]; a1 = (1 - np.exp(-(lp - np.einsum("ij,ij->i", ns(mi), sims)))) * wt[:, None]
    hot0, hot1 = gx[:, None] > m0, gx[:, None] > mi[None]
    H0 += (a0 * hot0).sum(0); C0 += (a0 * ~hot0).sum(0); H1 += (a1 * hot1).sum(0); C1 += (a1 * ~hot1).sum(0)
    lo, hi = np.percentile(mi, [2.5, 97.5]); at = lambda v: 100 * np.mean(x <= v); rows.append((r.prov, m0, lo, hi, at(m0), at(lo), at(hi)))
s = lambda v: "%.0f (%.0f to %.0f)" % tuple(np.percentile(v, [50, 2.5, 97.5]))
print("heat: optimum fixed", s(H0), "| located again in every draw", s(H1)); print("cold: optimum fixed", s(C0), "| located again in every draw", s(C1))
M = pd.DataFrame(rows, columns=["prov", "mmt", "lo", "hi", "pct", "pct_lo", "pct_hi"]); M.to_parquet(OUT / "p1_mmt.parquet"); wd = M.hi - M.lo
print("width of the 95%% interval: median %.1f, range %.1f-%.1f degC; median limits P%.0f-P%.0f; includes P75 in %d, P90 in %d provinces" % (wd.median(), wd.min(), wd.max(), M.pct_lo.median(), M.pct_hi.median(), (M.pct_hi >= 75).sum(), (M.pct_hi >= 90).sum()))
C = pd.DataFrame({"pct": PCT, "heat": hp, "cold": cp_}); C.to_csv(OUT / "p1_optimum_curve.csv", index=False); print(C[C.pct.isin([40, 50, 57, 58, 59, 60, 75, 84, 85, 90])].round(0).to_string(index=False))
