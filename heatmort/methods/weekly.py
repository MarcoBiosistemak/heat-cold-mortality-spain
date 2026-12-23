"""Why weekly data lose heat deaths: a controlled experiment with an analytic check.

Deaths are simulated from real daily temperatures of the provinces with a KNOWN cumulative exposure-response
f_p(x) (the fitted BLUP curve of each province) and a known lag profile w_l (sum S):
    log mu_t = log mu0_t + sum_l w_l f_p(x_{t-l})
Profiles: acute (lags 0-1), short (0-4, the default truth of the validation study), spread (0-10) and
displacement (0-2 positive, 3-14 negative: S = 0.6, part of the excess is deaths brought forward).
The true summer heat burden (forward perspective) is sum_t [x_t > MMT] (1 - exp(-S f(x_t))) * mean future mu.

Estimates per replicate and province (each also centred at the TRUE optimum, *_truecen, because
centring a noisy single-province curve at its own minimum inflates every relative risk):
  daily      province DLNM on daily data (lags 0-21)
  weekly     the same model on ISO-week totals and weekly mean temperature (lags 0-3 weeks)
  ideal_wk   the TRUE curve applied to weekly mean temperatures: the loss due to averaging exposure alone,
             without any estimation error
and the second-order (Jensen) approximation of that averaging loss,
  Delta ≈ sum_days [x̄_w > MMT] 1/2 g''(x̄_w) (x_t - x̄_w)^2 * mean future mu,   g(x) = 1 - exp(-S f(x)),
which shows that the loss grows with the within-week variance of temperature and the curvature of the
exposure-response at the hot end.
Outputs: outputs/methods/weekly.parquet (one row per profile, replicate and province, summer heat burden)
"""
from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

from .. import panel as PN
from ..models import dlnm as D
from ..models import glm, splines
from ..utils import atomic_write_parquet, get_logger
from .mechanisms import mdir

log = get_logger("methods.weekly")
SUMMER = (6, 7, 8, 9)


def lag_profile(name: str, L: int = 21) -> np.ndarray:
    w = np.zeros(L + 1)
    if name == "acute":
        w[:2] = [0.7, 0.3]
    elif name == "short":
        w[:5] = np.exp(-np.arange(5) / 1.2)
        w /= w.sum()
    elif name == "spread":
        w[:11] = np.exp(-np.arange(11) / 4.0)
        w /= w.sum()
    elif name == "displacement":
        w[:3] = np.array([0.6, 0.3, 0.1])
        w[3:15] = -0.4 / 12
    else:
        raise ValueError(name)
    return w


def _curve_fn(row):
    from ..epi import risk

    ns = risk.basis(row)
    b = np.asarray(row["blup"], float)
    c = float(row["mmt"])
    lo, hi = np.asarray(row["pcts"], float)[[0, 100]]
    return lambda x: (ns(np.clip(np.asarray(x, float), lo, hi)) - ns(np.array([c]))) @ b


def simulate(g: pd.DataFrame, f, w: np.ndarray, level: float, rng, theta: float = 60.0) -> tuple[np.ndarray, np.ndarray]:
    x = g["tmean"].to_numpy(float)
    L = len(w) - 1
    X = splines.lag_matrix(x, L)
    eff = np.nan_to_num(np.stack([f(X[:, l]) for l in range(L + 1)], axis=1)) @ w
    doy = g["date"].dt.dayofyear.to_numpy()
    mu0 = level * np.exp(0.13 * np.cos(2 * np.pi * (doy - 15) / 365.25))
    mu = mu0 * np.exp(eff)
    y = rng.poisson(rng.gamma(theta, mu / theta)).astype(float)
    return y, mu


def weekly_fit(g: pd.DataFrame, y: np.ndarray, knots_pct=(10, 75, 90), Lw: int = 3) -> tuple | None:
    d = g.assign(y=y)
    d = d[d["date"] >= d["date"].min() + pd.Timedelta(days=21)]
    wk = d.groupby(["iso_year", "iso_week"]).agg(y=("y", "sum"), x=("tmean", "mean"), n=("y", "size"),
                                                  date=("date", "min"), month=("month", "median")).reset_index()
    wk = wk[wk["n"] == 7].reset_index(drop=True)
    if len(wk) < 150:
        return None
    cb = splines.dlnm_temperature_basis(wk["x"].to_numpy(), knots_pct, Lw, 1)
    CB = cb(wk["x"].to_numpy())
    t = np.arange(len(wk), dtype=float)
    tb = splines.ns_df(t, max(3, int(round(8 * len(wk) / 52.0))))
    X = np.column_stack([np.ones(len(wk)), CB, tb(t)])
    ok = np.isfinite(X).all(1)
    fit = glm.fit_quasipoisson(X[ok], wk.loc[ok, "y"].to_numpy(float), ridge=1e-8)
    red = cb.reduce_overall() @ fit.coef[1:1 + cb.ncol]
    return wk, cb, red


def run_task(cfg, profile: str, reps: list[int]) -> None:
    from ..epi import risk

    b = risk.load_blup(cfg)
    if b is None:
        raise FileNotFoundError("outputs/dlnm/blup_python.parquet missing")
    b = b[b["subgroup"] == "all"].set_index("prov")
    years = set(int(y) for y in cfg["validation"]["sim"]["years"])
    pan = PN.load(cfg, "all", columns=["prov", "date", "tmean", "deaths", "use", "iso_year", "iso_week", "month", "year",
                                       "time", "dow", "holiday", "pop", "doy"])
    pan = pan[pan["year"].isin(years) | (pan["date"] < pd.Timestamp(f"{min(years)}-01-01"))]
    provs = [p for p in sorted(pan["prov"].unique()) if p in b.index]
    nprov = int(cfg.get_path("methods.weekly.provinces", 20))
    rng0 = np.random.default_rng(int(cfg.get("seed", 1)) + 5)
    if len(provs) > nprov:
        provs = sorted(rng0.choice(provs, nprov, replace=False).tolist())
    w = lag_profile(profile)
    S_ = float(w.sum())
    spec = D.Spec.from_cfg(cfg)
    rows = []
    for rep in reps:
        rng = np.random.default_rng(int(cfg.get("seed", 1)) * 3 + 1000 * rep + zlib.crc32(profile.encode()) % 997)
        for p in provs:
            g = pan[pan["prov"] == p].sort_values("date").reset_index(drop=True)
            row = b.loc[p]
            f = _curve_fn(row)
            level = float(g.loc[g["use"], "deaths"].mean())
            y, mu = simulate(g, f, w, level, rng)
            g = g.assign(deaths=y, use=g["use"] & np.isfinite(y))
            mmt = float(row["mmt"])
            x = g["tmean"].to_numpy(float)
            summer = g["month"].isin(SUMMER).to_numpy() & g["use"].to_numpy()
            fwd_mu = D.forward_mean(mu, 21)
            gfun = lambda v: 1 - np.exp(-S_ * f(v))                                  # noqa: E731
            hot = x > mmt
            truth = float(np.nansum((gfun(x) * fwd_mu)[summer & hot]))
            # ideal weekly: true curve at the weekly mean temperature of each day's ISO week
            xbar = g.groupby(["iso_year", "iso_week"])["tmean"].transform("mean").to_numpy()
            hotw = xbar > mmt
            ideal = float(np.nansum((gfun(xbar) * fwd_mu)[summer & hotw]))
            h = 0.05
            g2 = (gfun(xbar + h) - 2 * gfun(xbar) + gfun(xbar - h)) / h ** 2
            jensen = float(np.nansum((0.5 * g2 * (x - xbar) ** 2 * fwd_mu)[summer & hotw]))
            var_within = float(np.nanmean(((x - xbar) ** 2)[summer]))
            # daily DLNM (province only)
            s1 = D.fit_stage1(g, spec)
            est_d = est_d_tc = mmt_d = np.nan
            if s1 is not None:
                mmt_d = D.find_mmt(s1, s1.red_coef, spec)
                daily, *_ = D.attributable(g, s1, s1.red_coef, s1.red_vcov, mmt_d, spec, rng, n_sim=10)
                est_d = float(daily.loc[daily["date"].dt.month.isin(SUMMER), "an_heat"].sum())
                # the same fitted curve centred at the TRUE optimum: removes the upward bias of centring a
                # noisy single-province curve at its own minimum, so daily vs weekly isolates aggregation
                daily_tc, *_ = D.attributable(g, s1, s1.red_coef, s1.red_vcov, mmt, spec, rng, n_sim=10)
                est_d_tc = float(daily_tc.loc[daily_tc["date"].dt.month.isin(SUMMER), "an_heat"].sum())
            # weekly DLNM
            est_w = est_w_tc = cw = np.nan
            wf = weekly_fit(g, y)
            if wf is not None:
                wk, cb, red = wf
                xs = wk["x"].to_numpy(float)
                grid = np.linspace(np.percentile(xs, 1), np.percentile(xs, 99), 300)
                lr = cb.var(grid) @ red
                cw = float(grid[np.argmin(lr)])
                lp = (cb.var(xs) - cb.var(np.array([cw]))) @ red
                yw = wk["y"].to_numpy(float)
                fw = pd.Series(yw[::-1]).rolling(4, min_periods=1).mean().to_numpy()[::-1]
                summ = wk["month"].isin(SUMMER).to_numpy() & (xs > cw)
                est_w = float(np.sum(((1 - np.exp(-lp)) * fw)[summ]))
                lp_tc = (cb.var(xs) - cb.var(np.array([mmt]))) @ red
                est_w_tc = float(np.sum(((1 - np.exp(-lp_tc)) * fw)[wk["month"].isin(SUMMER).to_numpy() & (xs > mmt)]))
            rows.append({"profile": profile, "S": S_, "rep": rep, "prov": p, "truth": truth, "ideal_weekly": ideal,
                         "jensen_approx": jensen, "daily": est_d, "weekly": est_w, "daily_truecen": est_d_tc,
                         "weekly_truecen": est_w_tc, "mmt_true": mmt, "mmt_daily": mmt_d, "mmt_weekly": cw,
                         "var_within_summer": var_within})
    atomic_write_parquet(pd.DataFrame(rows), mdir(cfg) / "_parts" / f"weekly_{profile}_{reps[0]}.parquet")


def consolidate(cfg) -> pd.DataFrame | None:
    files = sorted((mdir(cfg) / "_parts").glob("weekly_*.parquet"))
    if not files:
        return None
    d = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    dest = mdir(cfg) / "weekly.parquet"
    if dest.exists():
        old = pd.read_parquet(dest)
        key = set(zip(d["profile"], d["rep"]))
        old = old[~pd.Series(list(zip(old["profile"], old["rep"])), index=old.index).isin(key)]
        d = pd.concat([old, d], ignore_index=True)
    atomic_write_parquet(d, dest)
    for f in files:
        f.unlink()
    return d
