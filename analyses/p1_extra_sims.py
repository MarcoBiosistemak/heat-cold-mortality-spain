"""Paper 1: three further known-truth scenarios for the two-stage DLNM (simulated deaths on Spain's real temperatures).

Usage: python p1_extra_sims.py INPUT_DIR OUT.parquet N_REP N_PROC
INPUT_DIR holds prov_tmean.parquet (date x province daily mean temperature), curves.parquet (fitted BLUP curves:
prov, temp, rr) and level.parquet (prov, mean daily deaths, dispersion phi).

Scenarios
  baseline       the fitted curve is the truth and the model sees the true temperature (check against the main benchmark)
  meas_error     the risk depends on the temperature people experience, T* = T + 1.8 + 0.1 (T - P75)+ + N(0, 1): the
                 series the model sees reads 1.8 C low, more so on hot days, with a random daily error of 1 C
  vulnerability  the heat log relative risk falls linearly from 1.15 times (2015) to 0.85 times (2026) the fitted one
  two_optima     half of the deaths come from people whose curve is shifted 3 C down, half 3 C up
Truth: forward attribution, relative to the true optimum of each (sub)population. Deaths: gamma-Poisson with the
province's dispersion. The model is the paper's (heatmort.models.dlnm.two_stage, 200 joint draws).
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys
import logging
from multiprocessing import Pool
import numpy as np
import pandas as pd

sys.path.insert(0, os.environ.get("HEATMORT_SRC", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
from heatmort.models import dlnm as D, splines
from heatmort.synthetic import lag_matrix, true_log_rr

logging.disable(logging.WARNING)
# the temperature series and knots are the same in every replicate, so spline bases are evaluated once and reused
_NS, _memo = splines.NS.__call__, {}


def _cached(self, x):
    x = np.asarray(x, float)
    k = (np.asarray(self.knots, float).tobytes(), tuple(map(float, self.boundary)), x.shape, hash(x.tobytes()), getattr(self, "intercept", None))
    if k not in _memo:
        if len(_memo) > 4000:
            _memo.clear()
        _memo[k] = _NS(self, x)
    return _memo[k].copy()


splines.NS.__call__ = _cached
IN, OUT, NREP, NPROC = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
T = pd.read_parquet(f"{IN}/prov_tmean.parquet"); T.columns = T.columns.astype(int)
CUR = {int(p): (g.temp.to_numpy(float), np.log(g.rr.to_numpy(float))) for p, g in pd.read_parquet(f"{IN}/curves.parquet").groupby("prov")}
LEV = pd.read_parquet(f"{IN}/level.parquet").set_index("prov")
L = 21
DATES = T.index
USE = (~DATES.year.isin([2020, 2021, 2022])) & (DATES >= "2015-01-01") & (DATES <= "2026-08-23")
doy = DATES.dayofyear.to_numpy(); tt = (DATES - pd.Timestamp("2015-01-01")).days.to_numpy()
SEAS = 0.13 * np.cos(2 * np.pi * (doy - 15) / 365.25) + 0.03 * np.cos(4 * np.pi * (doy - 15) / 365.25)
DOW = np.array([0.02, 0.01, 0, 0, 0, -0.02, -0.01])[DATES.dayofweek.to_numpy()]
BASE = np.exp(SEAS + DOW + 0.012 * tt / 365.25)


def parts(x, curve, hs=1.0):
    """log RR of the day's deaths (lagged), cumulative log RR of the day's exposure, hot flag."""
    mmt = float(curve[0][np.argmin(curve[1])])
    h, c, xs = true_log_rr(lag_matrix(x, L), mmt, heat=0.05, shape="dlnm", curve=curve)
    fh, fc, _ = true_log_rr(np.repeat(x[:, None], L + 1, 1), mmt, heat=0.05, shape="dlnm", curve=curve)
    return np.nan_to_num(h) * hs + np.nan_to_num(c), np.nan_to_num(fh) * hs + np.nan_to_num(fc), x > xs


def fmean(mu):
    return pd.Series(mu[::-1]).rolling(L + 1, min_periods=1).mean().to_numpy()[::-1]


def one(a):
    sc, rep = a
    rng = np.random.default_rng(910000 + 1000 * ["baseline", "meas_error", "vulnerability", "two_optima"].index(sc) + rep)
    rows, th, tc = [], 0.0, 0.0
    sub = {"early": 0.0, "late": 0.0}
    for p in T.columns:
        x = T[p].to_numpy(float); cu = CUR[p]; w = LEV.loc[p]
        groups = [(1.0, x, cu, 1.0)]
        if sc == "meas_error":
            p75 = np.nanpercentile(x[USE], 75)
            xt = x + 1.8 + 0.1 * np.clip(x - p75, 0, None) + rng.normal(0, 1, len(x))
            groups = [(1.0, xt, (cu[0] + 1.8, cu[1]), 1.0)]
        elif sc == "vulnerability":
            groups = [(1.0, x, cu, np.clip(1.15 - 0.30 * tt / tt[-1], 0.85, 1.15))]
        elif sc == "two_optima":
            groups = [(0.5, x, (cu[0] - 3, cu[1]), 1.0), (0.5, x, (cu[0] + 3, cu[1]), 1.0)]
        mu0 = w.level * BASE / BASE[USE].mean()
        mu = np.zeros(len(x))
        for share, xx, c, hs in groups:
            lr, F, hot = parts(xx, c, hs)
            m = share * mu0 * np.exp(lr); mu += m
            an = (1 - np.exp(-F)) * fmean(m)
            th += an[hot & USE].sum(); tc += an[~hot & USE].sum()
            yy = DATES.year.to_numpy()
            sub["early"] += an[hot & USE & (yy <= 2019)].sum(); sub["late"] += an[hot & USE & (yy >= 2023)].sum()
        th_ = np.maximum(mu / max(w.phi - 1, 0.02), 1e-6)
        y = rng.poisson(rng.gamma(th_, mu / th_)).astype(float)
        rows.append(pd.DataFrame({"prov": p, "date": DATES, "tmean": x, "deaths": y, "use": USE, "holiday": 0.0, "covid": 0.0,
                                  "year": DATES.year, "dow": DATES.dayofweek, "doy": doy, "time": tt.astype(float)}))
    df = pd.concat(rows, ignore_index=True)
    spec = D.Spec(); spec.holidays = False
    r = D.two_stage(df, spec, ["tmean_avg", "tmean_iqr"], rng, n_sim=200, with_periods=False)
    t = r["totals"]; t = t[(t["prov"].astype(str) == "ES") & (t["period"] == "all")].set_index("component")
    dd = r["daily"]; yr = pd.to_datetime(dd["date"]).dt.year
    h, c = t.loc["heat"], t.loc["cold"]
    return {"scenario": sc, "rep": rep, "heat": h.an, "heat_lo": h.an_lo, "heat_hi": h.an_hi, "heat_true": th, "cold": c.an, "cold_lo": c.an_lo,
            "cold_hi": c.an_hi, "cold_true": tc, "heat_early": float(dd.loc[yr <= 2019, "an_heat"].sum()), "heat_late": float(dd.loc[yr >= 2023, "an_heat"].sum()),
            "heat_early_true": sub["early"], "heat_late_true": sub["late"]}


if __name__ == "__main__":
    jobs = [(s, r) for r in range(NREP) for s in ("baseline", "meas_error", "vulnerability", "two_optima")]
    out = []
    with Pool(NPROC) as pool:
        for i, x in enumerate(pool.imap_unordered(one, jobs)):
            out.append(x)
            if (i + 1) % 8 == 0 or i + 1 == len(jobs):
                pd.DataFrame(out).to_parquet(OUT); print(i + 1, "of", len(jobs), flush=True)
