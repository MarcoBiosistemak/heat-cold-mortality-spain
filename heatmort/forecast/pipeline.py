"""Forecasting daily deaths and emergency days 1–15 days ahead, on the shared folds.

Step 1 ("perfect"): ERA5 observed exposures stand in for a perfect weather forecast.
Step 2 ("ecmwf"):   bias-corrected ECMWF ensembles (TIGGE for past seasons; open data in real time).

Forecasters (trained on each fold's training years only)
  clim        seasonal/trend/dow baseline without temperature, re-levelled by the last 28 days' O/E ratio
  dlnm_fc     predictive DLNM (BLUP-shrunk cross-basis) × recent O/E ratio — the EARLY-ADAPT-style system
  gbm_direct  LightGBM, one direct model per lead h: recent deaths at the origin + temperatures of the target
              day and its 21 lags (observed up to the origin, forecast after it) + calendar
  nhits, tft  neuralforecast (step 1 only; produced by `heatmort deep`)

Emergency-day definitions (summer = forecast.season_months, per province, evaluation period = test years)
  E1 Janoš:   top 25% of the DLNM heat-attributable deaths computed with OBSERVED temperatures; forecast
              probability = share of (member × coefficient-draw) samples above the threshold, mortality term
              treated as known (as in the paper). Model-defined → with a perfect forecast it is ~trivial (≈1).
  E2 excess:  observed deaths − MoMo's baseline (an INDEPENDENT model) in the top 25% of summer days.
  E3 alarm:   observed deaths above MoMo's own q99 band.
  E2op:       as E2 but the top-25% threshold is set on the TRAINING years' summer days of the fold (what an
              operational service knows in advance); E1/E2 follow Janoš et al. and set it on the evaluation period
              (the same threshold for every model, so model comparisons stay fair, but the event rate is known).
  E2/E2op/E3 probabilities come from each model's predictive distribution (NB, mixed over ensemble members).
  Cases: the canonical masks of heatmort.folds (training cases for every fit; test cases in the season).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import folds as FO
from .. import metrics as M
from .. import panel as PN
from ..models import dlnm as D
from ..models import glm, meta
from ..utils import atomic_write_parquet, get_logger, write_json
from . import ecmwf

log = get_logger("forecast")
RATIO_WINDOW = 28


# ------------------------------------------------------------------------------------------------ helpers
def recent_ratio(y: np.ndarray, mu: np.ndarray, use: np.ndarray, window: int = RATIO_WINDOW) -> np.ndarray:
    """O/E ratio over the last ``window`` usable days up to and including t (known at origin t)."""
    yy = pd.Series(np.where(use, y, np.nan))
    mm = pd.Series(np.where(use & np.isfinite(y), mu, np.nan))
    r = yy.rolling(window, min_periods=window // 2).sum() / mm.rolling(window, min_periods=window // 2).sum()
    return r.fillna(1.0).clip(0.5, 2.0).to_numpy()


def daynight_downscale(g: pd.DataFrame, rows: np.ndarray) -> dict:
    """tday/tnight as linear functions of (tmean, tmax, tmin) per province (for forecast days)."""
    X = np.column_stack([np.ones(len(g)), g["tmean"], g["tmax"], g["tmin"]])
    out = {}
    for v in ("tday", "tnight"):
        ok = rows & np.isfinite(X).all(1) & np.isfinite(g[v].to_numpy(float))
        out[v] = np.linalg.lstsq(X[ok], g.loc[ok, v].to_numpy(float), rcond=None)[0] if ok.sum() > 50 else np.array([0, 1, 0, 0.0])
    return out


class FoldModels:
    """Everything trained on one fold's training years."""

    def __init__(self, cfg, fold: dict, frames: dict[int, pd.DataFrame]):
        self.cfg, self.fold, self.frames = cfg, fold, frames
        self.spec = D.Spec.from_cfg(cfg)
        self.pm, self.shrunk, self.base_coef, self.base_glm, self.dn = {}, {}, {}, {}, {}
        self.red_blup, self.mmt = {}, {}
        provs = []
        Lc = FO.lag_max(cfg)
        self.thr_e2_train = {}
        for p, g in frames.items():
            tr = FO.masks(g, fold, Lc)[0]
            pm = D.fit_predictive(g, self.spec, tr)
            if pm is None:
                continue
            self.pm[p] = (pm, tr)
            provs.append(p)
            t0 = float(g.loc[tr, "time"].mean())
            X = np.column_stack([np.ones(len(g)), D._baseline_pred(g, self.spec, t0)])
            ok = tr & g["deaths"].notna().to_numpy()
            self.base_glm[p] = (glm.fit_quasipoisson(X[ok], g.loc[ok, "deaths"].to_numpy(float), ridge=1e-8), X)
            self.dn[p] = daynight_downscale(g, tr)
            if "base" in g:
                summer = tr & _season(g, cfg)
                exc = (g["deaths"] - g["base"]).to_numpy(float)[summer]
                self.thr_e2_train[p] = float(np.nanquantile(exc, cfg["forecast"]["emergency_quantile"])) if np.isfinite(exc).any() else np.nan
        # shrink full cross-basis coefficients (diag Psi) and the reduced curves (for E1 / MMT)
        if len(provs) >= 3:
            y = np.array([self.pm[p][0].coef[1:1 + self.pm[p][0].ncb] for p in provs])
            S = np.array([self.pm[p][0].s1.vcov for p in provs])
            mf = meta.mvmeta(y, S, None, method="reml", struct="diag")
            if np.isfinite(mf.blup).all():
                for i, p in enumerate(provs):
                    self.shrunk[p] = mf.blup[i]
            s1 = [self.pm[p][0].s1 for p in provs]
            fit, _ = D.run_meta(s1, list(cfg["dlnm"]["meta_predictors"]))
            for i, p in enumerate(provs):
                self.red_blup[p] = (fit.blup[i], fit.vcov_blup[i])
        else:
            for p in provs:
                s = self.pm[p][0].s1
                self.red_blup[p] = (s.red_coef, s.red_vcov)
        for p in provs:
            pm, tr = self.pm[p]
            g = frames[p]
            if p in self.shrunk:
                self.base_coef[p] = D.refit_baseline(pm, g, self.spec, tr, self.shrunk[p])
            self.mmt[p] = D.find_mmt(pm.s1, self.red_blup[p][0], self.spec)

    def dlnm_mu(self, p: int, x_override: np.ndarray | None = None, lagged: np.ndarray | None = None) -> np.ndarray:
        pm, _ = self.pm[p]
        g = self.frames[p]
        cbc = self.shrunk.get(p)
        bc = self.base_coef.get(p)
        if lagged is None:
            return D.predict_predictive(pm, g, self.spec, cb_coef=cbc, baseline_coef=bc, exposure_override=x_override)
        cb = pm.s1.basis(self.spec)
        CB = cb(None, lagged=lagged)
        c = pm.coef.copy()
        if cbc is not None:
            c[1:1 + pm.ncb] = cbc
        return CB @ c[1:1 + pm.ncb]

    def baseline_mu(self, p: int) -> np.ndarray:
        f, X = self.base_glm[p]
        return f.predict(X)


# ------------------------------------------------------------------------------------------------ gbm direct
def _lagmat(x: np.ndarray, L: int) -> np.ndarray:
    from ..models.splines import lag_matrix

    return lag_matrix(x, L)


def direct_features(g: pd.DataFrame, h: int, L: int, refs: dict, exp_override: dict | None = None) -> pd.DataFrame:
    """Rows = target days d (origin t = d − h). exp_override: arrays (n, L+1) of tmean lags for d and target-day
    values for the other variables, when forecasts replace observations."""
    y = np.where(g["use"].to_numpy(bool), g["deaths"].to_numpy(float), np.nan)
    pop = g["pop"].to_numpy(float)
    rate = pd.Series(y / pop * 1e5)
    ys = {"y_l0": rate, "y_ma0_6": rate.rolling(7, min_periods=4).mean(), "y_ma7_27": rate.shift(7).rolling(21, min_periods=10).mean(),
          "y_ma0_27": rate.rolling(28, min_periods=14).mean()}
    F = pd.DataFrame({k: v.shift(h).to_numpy() for k, v in ys.items()})
    T = _lagmat(g["tmean"].to_numpy(float), L) if exp_override is None else exp_override["tmean_lags"]
    for l in range(L + 1):
        F[f"tl{l}"] = T[:, l]
    for v in ("tmax", "tmin", "tnight", "humidex_mean"):
        F[f"{v}_d"] = g[v].to_numpy(float) if exp_override is None else exp_override[v]
    F["tpct_d"] = np.interp(F["tl0"], refs["pcts"], np.arange(101))
    w = 2 * np.pi * g["doy"].to_numpy(float) / 365.25
    F["doy_sin"], F["doy_cos"] = np.sin(w), np.cos(w)
    F["dow"] = g["dow"].to_numpy(float)
    F["holiday"] = g["holiday"].fillna(0).to_numpy(float)
    F["prov_tavg"], F["prov_tiqr"] = refs["avg"], refs["iqr"]
    F["prov"] = int(g["prov"].iloc[0])
    return F


def train_direct(cfg, fm: FoldModels, h: int):
    import lightgbm as lgb

    from .. import features as FE

    L = int(cfg["dlnm"]["lag_max"])
    Xs, ys, offs = [], [], []
    fm.refs = getattr(fm, "refs", {})
    for p, g in fm.frames.items():
        if p not in fm.pm:
            continue
        tr = fm.pm[p][1] & g["deaths"].notna().to_numpy()
        fm.refs[p] = FE.province_refs(g, tr)
        F = direct_features(g, h, L, fm.refs[p])
        Xs.append(F[tr])
        ys.append(g.loc[tr, "deaths"].to_numpy(float))
        offs.append(np.log(g.loc[tr, "pop"].to_numpy(float) / 1e5))
    X = pd.concat(Xs, ignore_index=True)
    X["prov"] = X["prov"].astype("category")
    p = cfg["models"]["gbm"]
    m = lgb.LGBMRegressor(objective="poisson", n_estimators=int(min(int(p["n_estimators"]), 600)), learning_rate=0.05,
                          num_leaves=31, min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                          verbose=-1, random_state=int(cfg.get("seed", 1)) % 10000)
    y = np.concatenate(ys)
    off = np.concatenate(offs)
    m.fit(X, y, init_score=off, categorical_feature=["prov"])
    mu = np.exp(m.predict(X, raw_score=True) + off)
    phi = float(max(1.0, np.mean((y - mu) ** 2 / mu)))
    return m, phi, list(X.columns)


def predict_direct(m, cols, F: pd.DataFrame, pop: np.ndarray) -> np.ndarray:
    X = F[cols].copy()
    X["prov"] = pd.Categorical(X["prov"], categories=m.booster_.pandas_categorical[0] if m.booster_.pandas_categorical else None)
    return np.exp(m.predict(X, raw_score=True) + np.log(pop / 1e5))


# ------------------------------------------------------------------------------------------------ thresholds / events
def e1_heat_an(fm: FoldModels, p: int, x: np.ndarray, deaths_fwd: np.ndarray, coef: np.ndarray | None = None) -> np.ndarray:
    pm, _ = fm.pm[p]
    from ..models import splines

    var = splines.NS(pm.s1.knots, pm.s1.boundary)
    b = fm.red_blup[p][0] if coef is None else coef
    mmt = fm.mmt[p]
    lp = (var(x) - var(np.array([mmt]))) @ (b if b.ndim == 1 else b.T)
    lp = np.where((x > mmt)[:, None] if lp.ndim == 2 else x > mmt, lp, 0.0)
    af = 1 - np.exp(-lp)
    return af * (deaths_fwd[:, None] if af.ndim == 2 else deaths_fwd)


def _season(g: pd.DataFrame, cfg) -> np.ndarray:
    return g["month"].isin(cfg["forecast"]["season_months"]).to_numpy()


def ensemble_arrays(ens: pd.DataFrame, p: int, dates: pd.Series, max_lead: int = 15) -> dict | None:
    """Ensemble of one province as arrays A[var][member, origin_position, lead] aligned on the province frame."""
    e = ens[ens["prov"] == p]
    if not len(e):
        return None
    pos = pd.Series(np.arange(len(dates)), index=pd.to_datetime(dates.to_numpy()))
    members = np.sort(e["member"].unique())
    mpos = {m: i for i, m in enumerate(members)}
    oi = pos.reindex(pd.to_datetime(e["origin"])).to_numpy()
    ok = np.isfinite(oi) & (e["lead"].to_numpy() <= max_lead)
    out = {"members": members}
    for v in ("tmean", "tmax", "tmin", "humidex_mean"):
        A = np.full((len(members), len(dates), max_lead + 1), np.nan)
        if v in e:
            A[e["member"].map(mpos).to_numpy()[ok], oi[ok].astype(int), e["lead"].to_numpy()[ok]] = e[v].to_numpy(float)[ok]
        out[v] = A
    return out


# ------------------------------------------------------------------------------------------------ main loops
def _rows_for_fold(cfg, fm: FoldModels, source: str, ens: pd.DataFrame | None) -> list[pd.DataFrame]:
    rng = np.random.default_rng(int(cfg.get("seed", 1)) + fm.fold["fold"])
    H = list(cfg["forecast"]["horizons"])
    L = int(cfg["dlnm"]["lag_max"])
    nsim = int(cfg["forecast"]["n_sim"])
    out = []
    direct = {h: train_direct(cfg, fm, h) for h in H}
    for p, g in fm.frames.items():
        if p not in fm.pm:
            continue
        te = FO.masks(g, fm.fold, FO.lag_max(cfg))[1] & _season(g, cfg)
        if te.sum() == 0:
            continue
        y = g["deaths"].to_numpy(float)
        use = g["use"].to_numpy(bool)
        mu_dl = fm.dlnm_mu(p)
        mu_bs = fm.baseline_mu(p)
        r_dl, r_bs = recent_ratio(y, mu_dl, use), recent_ratio(y, mu_bs, use)
        lag = int(cfg.get_path("forecast.ratio_lag_days", 0) or 0)
        if lag > 0:
            # final-data test: the re-levelling ratio uses only deaths at least ``lag`` days old (MoMo revises the
            # last ~60 days), i.e. the ratio known at t is the one computed at t - lag
            r_dl = np.r_[np.ones(lag), r_dl[:-lag]]
            r_bs = np.r_[np.ones(lag), r_bs[:-lag]]
        phi_dl, phi_bs = fm.pm[p][0].phi, fm.base_glm[p][0].phi
        fwd = D.forward_mean(np.where(use, y, np.nan), L)
        x_obs = g["tmean"].to_numpy(float)
        coef_sims = rng.multivariate_normal(*fm.red_blup[p], size=nsim, method="svd")
        base = g["base"].to_numpy(float) if "base" in g else np.full(len(g), np.nan)
        q99 = g["base_q99"].to_numpy(float) if "base_q99" in g else np.full(len(g), np.nan)
        an_obs = e1_heat_an(fm, p, x_obs, fwd)
        idx_te = np.flatnonzero(te)
        dates = g["date"].to_numpy()
        lagX = _lagmat(x_obs, L)
        Aens = ensemble_arrays(ens, p, g["date"]) if source != "perfect" else None
        for h in H:
            d_idx = idx_te[idx_te - h >= 0]
            t_idx = d_idx - h
            rec = {"model": None, "source": source, "fold": fm.fold["fold"], "test_year": fm.fold["test_year"], "prov": p,
                   "origin": dates[t_idx], "date": dates[d_idx], "lead": h, "y": y[d_idx], "base": base[d_idx],
                   "q99": q99[d_idx], "an_heat_obs": an_obs[d_idx],
                   "thr_e2_train": np.full(len(d_idx), fm.thr_e2_train.get(p, np.nan))}
            m_dir, phi_dir, cols = direct[h]
            if source == "perfect":
                members = None
                mu_d = {"clim": (mu_bs[d_idx] * r_bs[t_idx])[None], "dlnm_fc": (mu_dl[d_idx] * r_dl[t_idx])[None]}
                Fd = direct_features(g, h, L, fm.refs[p])
                mu_d["gbm_direct"] = predict_direct(m_dir, cols, Fd.iloc[d_idx], g["pop"].to_numpy(float)[d_idx])[None]
                x_members = x_obs[d_idx][None]
            else:
                if Aens is None:
                    continue
                members = Aens["members"]
                mu_list = {"clim": [], "dlnm_fc": [], "gbm_direct": []}
                x_members = []
                ok_rows = np.isfinite(Aens["tmean"][:, t_idx, h]).all(axis=0)
                eta_obs_cb = fm.dlnm_mu(p, lagged=lagX[d_idx])
                Fd0 = direct_features(g, h, L, fm.refs[p]).iloc[d_idx].reset_index(drop=True)
                popd = g["pop"].to_numpy(float)[d_idx]
                for mi in range(len(members)):
                    # lag matrix for target d: lags < h are forecasts (days t+1..d, leads h-l), the rest observed
                    Lm = lagX[d_idx].copy()
                    for l in range(min(h, L + 1)):
                        Lm[:, l] = Aens["tmean"][mi, t_idx, h - l]
                    Lm = np.where(np.isfinite(Lm), Lm, lagX[d_idx])
                    eta_cb = fm.dlnm_mu(p, lagged=Lm)
                    mu_list["dlnm_fc"].append(mu_dl[d_idx] * np.exp(eta_cb - eta_obs_cb) * r_dl[t_idx])
                    mu_list["clim"].append(mu_bs[d_idx] * r_bs[t_idx])
                    tmax, tmin = Aens["tmax"][mi, t_idx, h], Aens["tmin"][mi, t_idx, h]
                    tnight = fm.dn[p]["tnight"] @ np.vstack([np.ones(len(t_idx)), Lm[:, 0], tmax, tmin])
                    Fd = Fd0.copy()
                    for c_, val in (("tmax", tmax), ("tmin", tmin), ("tnight", tnight), ("humidex_mean", Aens["humidex_mean"][mi, t_idx, h])):
                        Fd[f"{c_}_d"] = np.where(np.isfinite(val), val, Fd[f"{c_}_d"])
                    for l in range(L + 1):
                        Fd[f"tl{l}"] = Lm[:, l]
                    Fd["tpct_d"] = np.interp(Fd["tl0"], fm.refs[p]["pcts"], np.arange(101))
                    mu_list["gbm_direct"].append(predict_direct(m_dir, cols, Fd, popd))
                    x_members.append(Lm[:, 0])
                mu_d = {k: np.array(v)[:, ok_rows] for k, v in mu_list.items()}
                x_members = np.array(x_members)[:, ok_rows]
                for k in list(rec):
                    if isinstance(rec[k], np.ndarray) and len(rec[k]) == len(d_idx):
                        rec[k] = rec[k][ok_rows]
                d_idx, t_idx = d_idx[ok_rows], t_idx[ok_rows]
                if len(d_idx) == 0:
                    continue
            phis = {"clim": phi_bs, "dlnm_fc": phi_dl, "gbm_direct": phi_dir}
            # E1 (Janoš): samples over members × coefficient draws, mortality term known
            e1_samples = np.concatenate([e1_heat_an(fm, p, xm, fwd[d_idx], coef_sims) for xm in x_members], axis=1)
            for name, mus in mu_d.items():
                r = dict(rec)
                r["model"] = name
                size = M.size_from_phi(mus, phis[name])
                r["mu"] = mus.mean(axis=0)
                r["n_members"] = mus.shape[0]
                # mixture predictive: CRPS by sampling, exceedance probabilities by averaging member NB tails
                ns = max(1, 400 // mus.shape[0])
                samp = M.nb_sample(rng, mus, size, ns)                      # (ns, members, n)
                samp = samp.reshape(-1, samp.shape[-1]).T
                r["crps"] = M.crps_ensemble(np.rint(r["y"]), samp)
                r["dev"] = M.poisson_deviance(r["y"], r["mu"])
                r["pit"] = (samp < np.rint(r["y"])[:, None]).mean(1) + rng.uniform(size=len(r["y"])) * (samp == np.rint(r["y"])[:, None]).mean(1)
                r["samp_q05"], r["samp_q95"] = np.quantile(samp, 0.05, axis=1), np.quantile(samp, 0.95, axis=1)
                r["_samples"] = samp
                out.append((r, e1_samples))
    return out


def _finalise(rows: list, cfg) -> pd.DataFrame:
    """Province thresholds over the evaluation period, then exceedance probabilities per row."""
    frames = []
    for r, e1 in rows:
        d = pd.DataFrame({k: v for k, v in r.items() if k not in ("_samples",)})
        d["_i"] = np.arange(len(d))
        frames.append((d, r["_samples"], e1))
    allr = pd.concat([f[0] for f in frames], ignore_index=True)
    thr = {}
    for p, g in allr[(allr["model"] == "clim")].groupby("prov"):
        gg = g.drop_duplicates("date")
        exc = gg["y"] - gg["base"]
        thr[p] = {"e1": float(np.nanquantile(gg["an_heat_obs"], cfg["forecast"]["emergency_quantile"])) if gg["an_heat_obs"].notna().any() else np.nan,
                  "e2": float(np.nanquantile(exc, cfg["forecast"]["emergency_quantile"])) if exc.notna().any() else np.nan}
    out = []
    for d, samp, e1 in frames:
        p = int(d["prov"].iloc[0])
        t = thr.get(p, {"e1": np.nan, "e2": np.nan})
        d["event_e1"] = d["an_heat_obs"] > t["e1"]
        d["event_e2"] = (d["y"] - d["base"]) > t["e2"]
        d["event_e3"] = d["y"] > d["q99"]
        d["event_e2op"] = ((d["y"] - d["base"]) > d["thr_e2_train"]).where(d["thr_e2_train"].notna())
        d["p_e2op"] = (samp > (d["base"].to_numpy() + d["thr_e2_train"].to_numpy())[:, None]).mean(1)
        d["p_e2"] = (samp > (d["base"].to_numpy() + t["e2"])[:, None]).mean(1)
        d["p_e3"] = (samp > d["q99"].to_numpy()[:, None]).mean(1)
        d["p_e1"] = (e1 > t["e1"]).mean(1) if d["model"].iloc[0] == "dlnm_fc" else np.nan
        out.append(d.drop(columns=["_i"]))
    return pd.concat(out, ignore_index=True)


def run_source(cfg, source: str) -> None:
    df = PN.load(cfg, "all")
    frames = D.province_frames(df)
    ens = None
    if source == "tigge":
        ens = ecmwf.load_ensemble(cfg, "tigge")
        if not len(ens):
            if cfg.synthetic:
                tests = [f["test_year"] for f in FO.load(cfg)]
                origins = [d for d in pd.date_range(f"{min(tests)}-01-01", f"{max(tests)}-12-31")
                           if d.month in cfg["forecast"]["season_months"] or (d + pd.Timedelta(days=15)).month in cfg["forecast"]["season_months"]]
                ens = ecmwf.synthetic_ensemble(cfg, origins[::1], members=int(cfg["sources"]["tigge"]["members"]))
            else:
                log.warning("no TIGGE ensembles yet: run `heatmort forecast --step tigge-download` (needs ECDS access)")
                return
        obs = df[df["use"] | df["deaths"].isna()][["prov", "date"] + [v for v in ecmwf.VARS if v in df]].drop_duplicates(["prov", "date"])
        ens = ecmwf.bias_correct(ens, obs, cfg["forecast"]["bias_correction"])
    rows = []
    for fold in FO.load(cfg):
        if source == "tigge" and fold["test_year"] not in set(pd.to_datetime(ens["date"]).dt.year):
            continue
        fm = FoldModels(cfg, fold, frames)
        rows += _rows_for_fold(cfg, fm, source, ens)
        log.info("forecast %s fold %d done", source, fold["fold"])
    if not rows:
        return
    res = _finalise(rows, cfg)
    suffix = str(cfg.get_path("forecast.rows_suffix", "") or "")
    atomic_write_parquet(res, cfg.path("outputs") / "forecast" / f"rows_{source}{suffix}.parquet")


def deep_rows(cfg) -> pd.DataFrame:
    """N-HiTS / TFT lead predictions (perfect forecast) in the same row format."""
    parts = cfg.path("outputs") / "forecast" / "_parts"
    dest = cfg.path("outputs") / "forecast" / "deep_predictions.parquet"
    files = sorted(parts.glob("deep_*.parquet")) if parts.exists() else []
    if files:
        new = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        if dest.exists():
            old = pd.read_parquet(dest)
            key = set(zip(new["model"], new["fold"]))
            old = old[~pd.Series(list(zip(old["model"], old["fold"])), index=old.index).isin(key)]
            new = pd.concat([old, new], ignore_index=True)
        atomic_write_parquet(new, dest)
        for f in files:
            f.unlink()
    return pd.read_parquet(dest) if dest.exists() else pd.DataFrame()


def attach_deep(cfg, base_rows: pd.DataFrame) -> pd.DataFrame:
    dp = deep_rows(cfg)
    if not len(dp) or not len(base_rows):
        return base_rows
    ref = base_rows[base_rows["model"] == "clim"][[c for c in ["prov", "date", "lead", "base", "q99", "an_heat_obs", "event_e1", "event_e2",
                                                               "event_e3", "event_e2op", "thr_e2_train", "origin"] if c in base_rows]]
    m = dp.merge(ref, on=["prov", "date", "lead"], how="inner", suffixes=("_dl", ""))
    if not len(m):
        return base_rows
    rng = np.random.default_rng(5)
    size = m["size"].to_numpy(float) if "size" in m else np.full(len(m), np.inf)
    samp = M.nb_sample(rng, m["mu"].to_numpy(float), size, 400).T
    thr2 = base_rows[base_rows["model"] == "clim"].groupby("prov").apply(
        lambda g: np.nanquantile(g["y"] - g["base"], cfg["forecast"]["emergency_quantile"])).to_dict()
    m["crps"] = M.crps_nb(m["y"], m["mu"], size)
    m["dev"] = M.poisson_deviance(m["y"], m["mu"])
    m["pit"] = M.pit_nb(m["y"], m["mu"], size)
    m["p_e2"] = (samp > (m["base"].to_numpy() + m["prov"].map(thr2).to_numpy())[:, None]).mean(1)
    m["p_e3"] = (samp > m["q99"].to_numpy()[:, None]).mean(1)
    if "thr_e2_train" in m:
        m["p_e2op"] = (samp > (m["base"].to_numpy() + m["thr_e2_train"].to_numpy())[:, None]).mean(1)
    m["p_e1"] = np.nan
    m["source"] = "perfect"
    m["n_members"] = 1
    keep = [c for c in base_rows.columns if c in m.columns]
    return pd.concat([base_rows, m[keep]], ignore_index=True)


def evaluate(cfg) -> pd.DataFrame:
    """Scores by model × source × lead × definition: AUC (DeLong CI), Brier skill vs clim, CRPS, deviance, PIT."""
    out = []
    fdir = cfg.path("outputs") / "forecast"
    for source in ("perfect", "tigge"):
        f = fdir / f"rows_{source}.parquet"
        if not f.exists():
            continue
        rows = pd.read_parquet(f)
        if source == "perfect":
            rows = attach_deep(cfg, rows)
        for (model, lead), g in rows.groupby(["model", "lead"]):
            rec = {"source": source, "model": model, "lead": int(lead), "n": len(g), "crps": float(g["crps"].mean()),
                   "dev": float(g["dev"].mean()), "pit_dev_from_uniform": float(np.abs(M.pit_hist(g["pit"].dropna()) - 0.1).sum())}
            clim = rows[(rows["model"] == "clim") & (rows["lead"] == lead)].set_index(["prov", "date"])
            for e in ("e1", "e2", "e2op", "e3"):
                pcol, ecol = f"p_{e}", f"event_{e}"
                if pcol not in g or ecol not in g:
                    continue
                gg = g[g[pcol].notna() & g[ecol].notna()]
                if len(gg) < 20 or gg[ecol].nunique() < 2:
                    continue
                a = M.auc_delong(gg[ecol].astype(bool), gg[pcol])
                pref = clim[f"p_{e}"].reindex(pd.MultiIndex.from_frame(gg[["prov", "date"]])).to_numpy() if e != "e1" else None
                rec.update({f"auc_{e}": a["auc"], f"auc_{e}_lo": a["lo"], f"auc_{e}_hi": a["hi"], f"npos_{e}": a["n_pos"],
                            f"brier_{e}": M.brier(gg[ecol], gg[pcol])})
                if pref is not None and np.isfinite(pref).all():
                    rec[f"bss_{e}"] = M.brier_skill(gg[ecol], gg[pcol], pref)
            out.append(rec)
        # paired DeLong tests vs the EARLY-ADAPT-style reference (dlnm_fc), outcome-based E2
        ref = rows[rows["model"] == "dlnm_fc"].set_index(["prov", "date", "lead"])
        for (model, lead), g in rows.groupby(["model", "lead"]):
            if model == "dlnm_fc":
                continue
            j = g.set_index(["prov", "date", "lead"]).join(ref[["p_e2"]], rsuffix="_ref", how="inner").dropna(subset=["p_e2", "p_e2_ref"])
            if len(j) > 50 and j["event_e2"].nunique() == 2:
                t = M.auc_delong_paired(j["event_e2"].astype(bool), j["p_e2"], j["p_e2_ref"])
                out.append({"source": source, "model": model, "lead": int(lead), "test": "delong_vs_dlnm_fc_e2", **t})
            dm = M.diebold_mariano(g.set_index(["prov", "date"])["crps"].groupby("date").mean().sort_index().to_numpy(),
                                   ref.xs(lead, level="lead")["crps"].groupby("date").mean().reindex(
                                       g.set_index(["prov", "date"])["crps"].groupby("date").mean().sort_index().index).to_numpy(),
                                   lag=int(cfg["validation"]["dm_lag"]))
            out.append({"source": source, "model": model, "lead": int(lead), "test": "dm_crps_vs_dlnm_fc", **dm})
    res = pd.DataFrame(out)
    atomic_write_parquet(res, fdir / "scores.parquet")
    return res


def run_live(cfg) -> None:
    """Real-time bulletin: today's open-data ENS -> bias-corrected province forecasts -> emergency probabilities."""
    path = ecmwf.download_opendata(cfg)
    ens = pd.read_parquet(path)
    df = PN.load(cfg, "all")
    obs = df[["prov", "date"] + [v for v in ecmwf.VARS if v in df]].drop_duplicates(["prov", "date"])
    hist = ecmwf.load_ensemble(cfg, "tigge")
    if len(hist):
        ens = ecmwf.bias_correct(pd.concat([hist, ens]), obs, cfg["forecast"]["bias_correction"])
        ens = ens[ens["origin"] == ens["origin"].max()]
    frames = D.province_frames(df)
    yrs = sorted(df.loc[df["use"], "year"].unique())
    fm = FoldModels(cfg, {"fold": -1, "train_years": yrs, "test_year": max(yrs) + 1}, frames)
    rows = []
    rng = np.random.default_rng(0)
    for p, g in frames.items():
        if p not in fm.pm:
            continue
        e = ens[ens["prov"] == p]
        coef_sims = rng.multivariate_normal(*fm.red_blup[p], size=int(cfg["forecast"]["n_sim"]), method="svd")
        recent = np.nanmean(g["deaths"].where(g["use"]).tail(28))
        for lead, el in e.groupby("lead"):
            s = e1_heat_an(fm, p, el["tmean"].to_numpy(float), np.full(len(el), recent), coef_sims)
            rows.append({"prov": p, "lead": int(lead), "date": el["date"].iloc[0], "tmean_ens_mean": float(el["tmean"].mean()),
                         "heat_an_median": float(np.median(s)), "heat_an_p90": float(np.quantile(s, 0.9)), "mmt": fm.mmt[p]})
    atomic_write_parquet(pd.DataFrame(rows), cfg.path("outputs") / "forecast" / f"live_{pd.Timestamp.today():%Y%m%d}.parquet")


def run(cfg, step: str = "perfect", array_index: int | None = None) -> None:
    if step == "perfect":
        run_source(cfg, "perfect")
    elif step == "tigge-download":
        ecmwf.download_tigge(cfg, array_index)
    elif step == "ecmwf":
        run_source(cfg, "tigge")
    elif step == "live":
        run_live(cfg)
    elif step == "evaluate":
        print(evaluate(cfg).to_string())
