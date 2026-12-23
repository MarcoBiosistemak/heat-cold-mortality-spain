"""Replication of Wu et al. (Nat Commun 2025) on DAILY data, then on the same data aggregated to ISO weeks.

Designs (summer = ISO weeks 22–35, as in the paper):
  daily_2stage   per province: quasi-Poisson, cross-basis of daily mean Humidex (B-spline degree 2, one knot
                 at P80; lag 0–21 days ns logknots) + daily heat-extreme strata (DH/NH/CH × 1 day / ≥2-day run,
                 lag 0–1) + year + ns(doy, 3) + dow + holiday; multivariate meta-analysis of the curve (BLUPs),
                 univariate REML pooling of the strata.
  weekly_2stage  per province on ISO-week sums: cross-basis of weekly mean Humidex (degree-2 B-spline, knot P80;
                 lag 0–4 weeks, ns logknots(4, 2) ≈ knots 1 and 2 weeks) + Wu's six strata (CDH, CNH, CCH,
                 NDH, NNH, NCH, each 1/2/≥3) + ns(year, 4) + ns(week, 3); two-stage pooling.
  weekly_pooled  Wu's Eq. 5: ONE curve for all provinces + province factor + log(pop) offset.
Outputs (outputs/wu/): thresholds, effects, attributable (summer heat AN), collinearity diagnostics,
weekly out-of-sample deviance, and the daily-vs-weekly comparison (weekly aggregation bias).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import folds as F
from .. import panel as PN
from ..models import dlnm as D
from ..models import glm, meta, splines
from ..utils import atomic_write_parquet, get_logger, write_json
from . import indicators as I

log = get_logger("wu")
STRATA_W = ["CDH", "CNH", "CCH", "NDH", "NNH", "NCH"]


def _humidex_basis(h_ref: np.ndarray, L: int, lag_nk: int, knot_pct: float) -> splines.CrossBasis:
    h_ref = h_ref[np.isfinite(h_ref)]
    var = splines.BS(np.percentile(h_ref, [knot_pct]), (h_ref.min(), h_ref.max()), degree=2)
    lag = splines.NS(splines.logknots(L, lag_nk), (0.0, float(L)), intercept=True)
    return splines.CrossBasis(var, lag, L)


def _dummies(v: np.ndarray, levels=(1, 2, 3), prefix: str = "") -> tuple[np.ndarray, list[str]]:
    cols = [(v == lv).astype(float) for lv in levels]
    return np.column_stack(cols), [f"{prefix}{lv}" for lv in levels]


def _vif(X: np.ndarray, names: list[str], targets: list[str]) -> dict:
    out = {}
    for t in targets:
        j = names.index(t)
        y = X[:, j]
        if y.std() == 0:
            out[t] = np.nan
            continue
        others = np.delete(X, j, axis=1)
        beta, *_ = np.linalg.lstsq(others, y, rcond=None)
        r2 = 1 - np.var(y - others @ beta) / np.var(y)
        out[t] = float(1 / max(1 - r2, 1e-9))
    return out


# --------------------------------------------------------------------------------------------- daily
def fit_daily(g: pd.DataFrame, thr: dict, cfg, rows_extra: np.ndarray | None = None) -> dict | None:
    w = cfg["wu"]
    L = int(w["daily_lag_max"])
    summer = I.summer_mask(g, w["summer_weeks"])
    rows = g["use"].to_numpy(bool) & summer & np.isfinite(g["deaths"].to_numpy(float))
    if rows_extra is not None:
        rows &= rows_extra
    h = g["humidex_mean"].to_numpy(float)
    if rows.sum() < 150:
        return None
    cb = _humidex_basis(h[rows], L, 3, float(w["humidex_knot_pct"]))
    CB = cb(h)
    ev = I.daily_events(g, thr["thr_day"], thr["thr_night"])
    ST = I.daily_strata(ev)
    rows &= np.isfinite(CB).all(axis=1)
    yrs = sorted(g.loc[rows, "year"].unique())
    YF = np.column_stack([(g["year"] == y).to_numpy(float) for y in yrs[1:]]) if len(yrs) > 1 else np.zeros((len(g), 0))
    doy = splines.ns_df(g.loc[rows, "doy"].to_numpy(float), 3)(g["doy"].to_numpy(float))
    X = np.column_stack([np.ones(len(g)), CB, ST.to_numpy(float), YF, doy, D.dow_dummies(g["dow"].to_numpy()),
                         g["holiday"].fillna(0).to_numpy(float)])
    names = ["int"] + [f"cb{i}" for i in range(cb.ncol)] + list(ST.columns) + [f"y{y}" for y in yrs[1:]] + \
        [f"doy{i}" for i in range(doy.shape[1])] + [f"dow{i}" for i in range(6)] + ["hol"]
    Xr = X[rows]
    keep = Xr.std(axis=0) > 0
    keep[0] = True
    f = glm.fit_quasipoisson(Xr[:, keep], g.loc[rows, "deaths"].to_numpy(float), ridge=1e-8)
    coef = np.zeros(X.shape[1])
    coef[keep] = f.coef
    V = np.zeros((X.shape[1], X.shape[1]))
    V[np.ix_(keep, keep)] = f.vcov
    V[~keep, ~keep] = 1e6                       # absent strata: uninformative for pooling
    ic = slice(1, 1 + cb.ncol)
    M = cb.reduce_overall()
    s_idx = [names.index(c) for c in ST.columns]
    return {"prov": int(g["prov"].iloc[0]), "red": M @ coef[ic], "red_v": M @ V[ic, ic] @ M.T, "cb": cb,
            "strata": coef[s_idx], "strata_v": np.diag(V)[s_idx], "strata_names": list(ST.columns),
            "phi": f.phi, "rows": rows, "h_pcts": np.percentile(h[rows], np.arange(101)),
            "vif": _vif(Xr[:, 1:], names[1:], list(ST.columns)),
            "events": {c: int(ST.loc[rows, c].sum()) for c in ST.columns}, "ST": ST, "X": X, "coef": coef}


# --------------------------------------------------------------------------------------------- weekly
def to_weekly(g: pd.DataFrame, thr: dict) -> pd.DataFrame:
    """Complete ISO weeks: deaths sum, mean Humidex, Wu strata, population, use flag (all 7 days usable)."""
    ev = I.daily_events(g, thr["thr_day"], thr["thr_night"])
    wk = g.assign(u=g["use"].astype(int)).groupby(["iso_year", "iso_week"], sort=True).agg(
        deaths=("deaths", "sum"), humidex=("humidex_mean", "mean"), n=("date", "size"), n_use=("u", "sum"),
        pop=("pop", "mean"), date=("date", "min"), year=("year", "max"))
    st = I.weekly_strata(ev, g["iso_year"], g["iso_week"]).set_index(["iso_year", "iso_week"])
    wk = wk.join(st).reset_index()
    wk["use"] = (wk["n"] == 7) & (wk["n_use"] == 7)
    wk["prov"] = int(g["prov"].iloc[0])
    return wk


def _weekly_X(wk: pd.DataFrame, cb: splines.CrossBasis, rows: np.ndarray, pooled: bool = False):
    CB = cb(wk["humidex"].to_numpy(float))
    cols, names = [np.ones(len(wk))], ["int"]
    cols.append(CB)
    names += [f"cb{i}" for i in range(cb.ncol)]
    for s in STRATA_W:
        dm, nm = _dummies(wk[s].fillna(0).to_numpy(), prefix=f"{s}_")
        cols.append(dm)
        names += nm
    ny = splines.ns_df(wk.loc[rows, "iso_year"].to_numpy(float), min(4, max(1, wk.loc[rows, "iso_year"].nunique() - 1)))
    cols.append(ny(wk["iso_year"].to_numpy(float)))
    names += [f"ny{i}" for i in range(ny.df)]
    nw = splines.ns_df(wk.loc[rows, "iso_week"].to_numpy(float), 3)
    cols.append(nw(wk["iso_week"].to_numpy(float)))
    names += [f"nw{i}" for i in range(3)]
    if pooled:
        provs = sorted(wk["prov"].unique())
        for p in provs[1:]:
            cols.append((wk["prov"] == p).to_numpy(float)[:, None])
            names.append(f"prov{p}")
    X = np.column_stack(cols)
    return X, names, CB


def fit_weekly(wk: pd.DataFrame, cfg, pooled: bool = False, rows_extra: np.ndarray | None = None) -> dict | None:
    w = cfg["wu"]
    summer = wk["iso_week"].between(*w["summer_weeks"]).to_numpy()
    rows = wk["use"].to_numpy(bool) & summer
    if rows_extra is not None:
        rows &= rows_extra
    if rows.sum() < 20:
        return None
    L = int(w["weekly_lags"])
    h = wk["humidex"].to_numpy(float)
    cb = _humidex_basis(h[rows], L, 2, float(w["humidex_knot_pct"]))
    if pooled:   # lags must not cross province boundaries: build the cross-basis per province
        CB = np.vstack([cb(gg["humidex"].to_numpy(float)) for _, gg in wk.groupby("prov", sort=False)])
        X, names, _ = _weekly_X(wk, cb, rows, pooled=True)
        X[:, 1:1 + cb.ncol] = CB
    else:
        X, names, CB = _weekly_X(wk, cb, rows)
    rows &= np.isfinite(X).all(axis=1)
    off = np.log(wk["pop"].to_numpy(float)) if pooled else None
    Xr = X[rows]
    keep = Xr.std(axis=0) > 0
    keep[0] = True
    f = glm.fit_quasipoisson(Xr[:, keep], wk.loc[rows, "deaths"].to_numpy(float), offset=None if off is None else off[rows], ridge=1e-8)
    coef = np.zeros(X.shape[1])
    coef[keep] = f.coef
    V = np.zeros((X.shape[1], X.shape[1]))
    V[np.ix_(keep, keep)] = f.vcov
    V[~keep, ~keep] = 1e6
    ic = slice(1, 1 + cb.ncol)
    M = cb.reduce_overall()
    s_names = [n for n in names if n.split("_")[0] in STRATA_W]
    s_idx = [names.index(n) for n in s_names]
    return {"red": M @ coef[ic], "red_v": M @ V[ic, ic] @ M.T, "cb": cb, "strata": coef[s_idx],
            "strata_v": np.diag(V)[s_idx], "strata_names": s_names, "phi": f.phi, "rows": rows, "coef": coef,
            "X": X, "names": names, "offset": off, "h_pcts": np.percentile(h[rows], np.arange(101)),
            "vif": _vif(Xr[:, 1:], names[1:], [n for n in s_names if Xr[:, names.index(n)].std() > 0]),
            "corr_humidex_strata": {s: float(np.corrcoef(h[rows], wk.loc[rows, s].fillna(0))[0, 1])
                                    if wk.loc[rows, s].std() > 0 else np.nan for s in STRATA_W}}


# --------------------------------------------------------------------------------------------- pooling + attribution
def _usable_cov(S: np.ndarray) -> bool:
    """Finite and positive definite (a province whose fit is near-singular can return a covariance that is not)."""
    if not np.all(np.isfinite(S)):
        return False
    try:
        np.linalg.cholesky(0.5 * (S + S.T))
        return True
    except np.linalg.LinAlgError:
        return False


def pool_curve(fits: list[dict]) -> tuple[np.ndarray, list[np.ndarray]]:
    """Multivariate meta-analysis of the provinces' reduced curves -> (pooled coefficients, one BLUP per fit).
    Provinces with a non-finite or non-positive-definite covariance are left out of the pooling and get the pooled
    curve (logged)."""
    y = np.array([f["red"] for f in fits])
    S = np.array([f["red_v"] for f in fits])
    ok = np.array([bool(np.all(np.isfinite(y[i]))) and _usable_cov(S[i]) for i in range(len(fits))])
    if not ok.any():
        raise ValueError("Wu pooling: no province with a usable curve covariance")
    if (~ok).any():
        log.warning("Wu pooling: %d of %d provinces left out of the curve meta-analysis (covariance not positive "
                    "definite): %s", int((~ok).sum()), len(fits), [fits[i].get("prov") for i in np.flatnonzero(~ok)])
    m, k = int(ok.sum()), y.shape[1]
    method, struct = ("fixed", "unstructured") if m < 3 else (("reml", "diag") if m < 2 * k + 2 else ("reml", "unstructured"))
    mf = meta.mvmeta(y[ok], S[ok], None, method=method, struct=struct)
    it = iter(mf.blup)
    return mf.beta, [next(it) if ok[i] else np.asarray(mf.beta, float).copy() for i in range(len(fits))]


def pool_strata(fits: list[dict]) -> pd.DataFrame:
    names = fits[0]["strata_names"]
    rows = []
    for j, n in enumerate(names):
        b = np.array([f["strata"][j] for f in fits])
        v = np.array([f["strata_v"][j] for f in fits])
        # estimable only: finite, positive variance (a near-singular fit can return v <= 0, which made the REML
        # pooling fail with "Matrix is not positive definite" on Hyperion), not the 1e6 placeholder of absent strata
        ok = np.isfinite(b) & np.isfinite(v) & (v > 0) & (v < 1e5)
        if ok.sum() == 0:
            rows.append({"term": n, "est": np.nan, "se": np.nan, "n_prov": 0})
            continue
        if ok.sum() >= 3:
            mf = meta.mvmeta(b[ok, None], v[ok, None, None], None, method="reml", struct="diag")
            est, se = float(mf.beta[0]), float(np.sqrt(mf.vcov_beta[0, 0]))
        else:
            w = 1 / v[ok]
            est, se = float((w * b[ok]).sum() / w.sum()), float(np.sqrt(1 / w.sum()))
        rows.append({"term": n, "est": est, "se": se, "n_prov": int(ok.sum())})
    df = pd.DataFrame(rows)
    df["rr"], df["rr_lo"], df["rr_hi"] = np.exp(df["est"]), np.exp(df["est"] - 1.96 * df["se"]), np.exp(df["est"] + 1.96 * df["se"])
    return df


def mmh(cb: splines.CrossBasis, coef: np.ndarray, pcts: np.ndarray) -> float:
    grid = np.linspace(pcts[1], pcts[99], 300)
    return float(grid[np.argmin(cb.var(grid) @ coef)])


def heat_an(values: np.ndarray, deaths: np.ndarray, cb, coef, mh: float, strata_lp: np.ndarray, L: int) -> np.ndarray:
    """Forward-perspective attributable deaths above the minimum-mortality Humidex + strata effects."""
    lp = (cb.var(values) - cb.var(np.array([mh]))) @ coef
    lp = np.where(values > mh, lp, 0.0) + strata_lp
    fwd = D.forward_mean(deaths, L)
    return (1 - np.exp(-lp)) * fwd


# --------------------------------------------------------------------------------------------- main
def run(cfg, part: str = "all") -> None:
    out = cfg.path("outputs") / "wu"
    out.mkdir(parents=True, exist_ok=True)
    df = PN.load(cfg, "all")
    frames = D.province_frames(df)
    w = cfg["wu"]
    method = w["threshold_method"]
    thr_all = I.thresholds(frames, cfg).set_index("prov")
    thr_rows = [thr_all.assign(method="montero_insample").reset_index()]
    folds = F.load(cfg)
    loyo = []
    yrs = sorted(df.loc[df["use"], "year"].unique())
    for y in yrs:                                   # threshold stability: leave-one-year-out
        t = I.thresholds(frames, cfg, train_years=[v for v in yrs if v != y])
        loyo.append(t.assign(left_out=y))
    loyo = pd.concat(loyo, ignore_index=True) if loyo else pd.DataFrame()
    if len(loyo):
        stab = loyo.groupby("prov")[["thr_day", "thr_night"]].agg(["mean", "std", "min", "max"])
        stab.columns = ["_".join(c) for c in stab.columns]
        thr_rows.append(stab.reset_index().assign(method="loyo_stability"))
    atomic_write_parquet(pd.concat(thr_rows, ignore_index=True), out / "thresholds.parquet")

    effects, attrib, coll = [], [], {}
    daily_fits, weekly_fits, wks = [], [], []
    for prov, g in frames.items():
        if prov not in thr_all.index:
            continue
        th = thr_all.loc[prov].to_dict()
        fd = fit_daily(g, th, cfg)
        if fd is not None:
            daily_fits.append(fd)
        wk = to_weekly(g, th)
        wks.append(wk)
        fw = fit_weekly(wk, cfg)
        if fw is not None:
            fw["prov"] = prov
            weekly_fits.append(fw)
    if not daily_fits or not weekly_fits:
        log.warning("Wu replication: not enough data")
        return
    # pooled curves (BLUPs) and strata
    for design, fits in (("daily_2stage", daily_fits), ("weekly_2stage", weekly_fits)):
        beta, blups = pool_curve(fits)
        st = pool_strata(fits).assign(design=design)
        effects.append(st)
        coll[design] = {"vif_median": {k: float(np.nanmedian([f["vif"].get(k, np.nan) for f in fits]))
                                       for k in fits[0]["strata_names"]}}
        Lh = int(w["daily_lag_max"]) if design.startswith("daily") else int(w["weekly_lags"])
        for f, b in zip(fits, blups):
            mh = mmh(f["cb"], b, f["h_pcts"])
            p99 = f["h_pcts"][99]
            rr99 = float(np.exp((f["cb"].var(np.array([p99])) - f["cb"].var(np.array([mh]))) @ b)[0])
            prov = f["prov"]
            if design.startswith("daily"):
                g = frames[prov]
                rows = f["rows"]
                s_coef = np.array([e for e in pool_strata([f])["est"]])
                strata_lp = f["ST"].to_numpy(float) @ np.nan_to_num(s_coef)
                an = heat_an(g["humidex_mean"].to_numpy(float), np.where(rows, g["deaths"].to_numpy(float), np.nan),
                             f["cb"], b, mh, strata_lp, Lh)
                an_curve = heat_an(g["humidex_mean"].to_numpy(float), np.where(rows, g["deaths"].to_numpy(float), np.nan),
                                   f["cb"], b, mh, 0 * strata_lp, Lh)
                deaths = g["deaths"].to_numpy(float)[rows].sum()
                attrib.append({"design": design, "prov": prov, "an": float(np.nansum(an[rows])), "an_curve_only": float(np.nansum(an_curve[rows])),
                               "deaths": float(deaths), "mmh": mh, "rr_p99": rr99})
            else:
                wk = wks[[int(x["prov"].iloc[0]) for x in wks].index(prov)]
                rows = f["rows"]
                sidx = [f["names"].index(n) for n in f["strata_names"]]
                strata_lp = f["X"][:, sidx] @ f["coef"][sidx]
                an = heat_an(wk["humidex"].to_numpy(float), np.where(rows, wk["deaths"].to_numpy(float), np.nan),
                             f["cb"], b, mh, strata_lp, Lh)
                an_curve = heat_an(wk["humidex"].to_numpy(float), np.where(rows, wk["deaths"].to_numpy(float), np.nan),
                                   f["cb"], b, mh, 0 * strata_lp, Lh)
                attrib.append({"design": design, "prov": prov, "an": float(np.nansum(an[rows])), "an_curve_only": float(np.nansum(an_curve[rows])),
                               "deaths": float(wk.loc[rows, "deaths"].sum()), "mmh": mh, "rr_p99": rr99})
    # Wu's pooled weekly design (one curve for all provinces)
    W = pd.concat(wks, ignore_index=True).sort_values(["prov", "iso_year", "iso_week"]).reset_index(drop=True)
    fp = fit_weekly(W, cfg, pooled=True)
    if fp is not None:
        ic = slice(1, 1 + fp["cb"].ncol)
        mh = mmh(fp["cb"], fp["red"], fp["h_pcts"])
        sidx = [fp["names"].index(n) for n in fp["strata_names"]]
        st = pd.DataFrame({"term": fp["strata_names"], "est": fp["strata"], "se": np.sqrt(fp["strata_v"])})
        st["rr"], st["rr_lo"], st["rr_hi"] = np.exp(st["est"]), np.exp(st["est"] - 1.96 * st["se"]), np.exp(st["est"] + 1.96 * st["se"])
        effects.append(st.assign(design="weekly_pooled", n_prov=W["prov"].nunique()))
        coll["weekly_pooled"] = {"vif": fp["vif"], "corr_humidex_strata": fp["corr_humidex_strata"],
                                 "condition_number": float(np.linalg.cond(fp["X"][fp["rows"]][:, fp["X"][fp["rows"]].std(0) > 0]))}
        strata_lp = fp["X"][:, sidx] @ fp["coef"][sidx]
        for prov, gw in W.groupby("prov"):
            idx = gw.index.to_numpy()
            rows = fp["rows"][idx]
            an = heat_an(gw["humidex"].to_numpy(float), np.where(rows, gw["deaths"].to_numpy(float), np.nan),
                         fp["cb"], fp["red"], mh, strata_lp[idx], int(w["weekly_lags"]))
            attrib.append({"design": "weekly_pooled", "prov": prov, "an": float(np.nansum(an[rows])), "an_curve_only": np.nan,
                           "deaths": float(gw.loc[rows, "deaths"].sum()), "mmh": mh,
                           "rr_p99": float(np.exp((fp["cb"].var(np.array([fp["h_pcts"][99]])) - fp["cb"].var(np.array([mh]))) @ fp["red"])[0])})
    eff = pd.concat(effects, ignore_index=True)
    att = pd.DataFrame(attrib)
    att["af"] = att["an"] / att["deaths"]
    atomic_write_parquet(eff, out / "effects.parquet")
    atomic_write_parquet(att, out / "attributable.parquet")
    # daily vs weekly comparison = weekly aggregation bias (relative to the daily two-stage design)
    piv = att.pivot_table(index="prov", columns="design", values="an")
    comp = {}
    for d in [c for c in piv.columns if c != "daily_2stage"]:
        tot_d, tot_w = piv["daily_2stage"].sum(), piv[d].sum()
        comp[d] = {"an_daily": float(tot_d), "an_weekly": float(tot_w), "rel_diff": float((tot_w - tot_d) / tot_d) if tot_d else np.nan,
                   "median_prov_rel_diff": float(((piv[d] - piv["daily_2stage"]) / piv["daily_2stage"]).median())}
    # CH vs DH contrast in each design
    def contrast(design, a, b):
        e = eff[eff["design"] == design].set_index("term")
        if a in e.index and b in e.index:
            d_ = e.loc[a, "est"] - e.loc[b, "est"]
            se = np.sqrt(e.loc[a, "se"] ** 2 + e.loc[b, "se"] ** 2)
            return {"ratio": float(np.exp(d_)), "lo": float(np.exp(d_ - 1.96 * se)), "hi": float(np.exp(d_ + 1.96 * se))}
        return None
    comp["CH_vs_DH"] = {"daily_2stage(2d+)": contrast("daily_2stage", "CH_2d+", "DH_2d+"),
                        "weekly_2stage(CCH3 vs CDH3)": contrast("weekly_2stage", "CCH_3", "CDH_3"),
                        "weekly_pooled(CCH3 vs CDH3)": contrast("weekly_pooled", "CCH_3", "CDH_3")}
    # weekly out-of-sample deviance (Wu evaluated against other studies, never on held-out observations)
    cvrows = []
    for fold in folds:
        tr_years, te_year = fold["train_years"], fold["test_year"]
        for pooled in (True, False):
            if pooled:
                trm = W["iso_year"].isin(tr_years).to_numpy()
                # the year spline cannot extrapolate: the test year is held at the last training year's level
                f = fit_weekly(W.assign(iso_year=np.minimum(W["iso_year"], max(tr_years))), cfg, pooled=True, rows_extra=trm)
                if f is None:
                    continue
                te = W["use"].to_numpy(bool) & W["iso_week"].between(*w["summer_weeks"]).to_numpy() & (W["iso_year"] == te_year).to_numpy()
                mu = np.exp(np.clip(f["X"] @ f["coef"] + f["offset"], -30, 30))
                from ..metrics import poisson_deviance
                for p_, gg in W[te].groupby("prov"):
                    cvrows.append({"design": "weekly_pooled", "fold": fold["fold"], "prov": p_,
                                   "dev": float(poisson_deviance(gg["deaths"], mu[gg.index]).mean()), "n": len(gg)})
            else:
                for wk in wks:
                    trm = wk["iso_year"].isin(tr_years).to_numpy()
                    f = fit_weekly(wk.assign(iso_year=np.minimum(wk["iso_year"], max(tr_years))), cfg, rows_extra=trm)
                    if f is None:
                        continue
                    te = wk["use"].to_numpy(bool) & wk["iso_week"].between(*w["summer_weeks"]).to_numpy() & (wk["iso_year"] == te_year).to_numpy()
                    if te.sum() == 0:
                        continue
                    X = f["X"].copy()
                    mu = np.exp(np.clip(X @ f["coef"], -30, 30))
                    from ..metrics import poisson_deviance
                    cvrows.append({"design": "weekly_2stage", "fold": fold["fold"], "prov": int(wk["prov"].iloc[0]),
                                   "dev": float(poisson_deviance(wk.loc[te, "deaths"], mu[te]).mean()), "n": int(te.sum())})
    if cvrows:
        atomic_write_parquet(pd.DataFrame(cvrows), out / "weekly_cv.parquet")
    write_json({"comparison": comp, "collinearity": coll, "threshold_method_main": method,
                "n_provinces": len(daily_fits)}, out / "summary.json")
    log.info("Wu replication done: %s", {k: v for k, v in comp.items() if k != "CH_vs_DH"})
