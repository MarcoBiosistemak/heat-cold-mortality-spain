"""Grouped permutation importance on the TEST years, for every cross-validated model.

Why this design (and how it differs from Boudreault et al. 2023/2024, who used model-specific measures or
permutation on the TRAINING data):
- out of sample: importance is measured on each fold's canonical test cases (the same cases every model is scored
  on), so it says what a variable is worth for prediction, not for memorising the training years;
- grouped: all the columns of a theme are permuted together (every lag and metric of temperature at once, etc.),
  so correlated features do not hide each other (permuting tmean lag 3 alone changes little when lags 2 and 4
  carry the same information — the problem Boudreault et al. 2024 point out);
- within province × calendar month: rows are shuffled only among days of the same province and month of the test
  year, keeping each day's lag history coherent and its weather plausible for the season: the measure is what the
  actual day-to-day weather adds BEYOND the time of year (shuffling across the year would put January weather into
  July and confound temperature with season);
- one metric for every model, the DLNM included: increase of the mean Poisson deviance (and of the CRPS) on the test
  cases, averaged over ``repeats`` shuffles, reported per fold and pooled with a 95% interval across folds.
Importance measures predictive reliance, not causal effect or burden: temperature can rank modestly on daily counts
(most day-to-day variance is chance and season) while causing thousands of deaths.
Array tasks: one per (model, fold): ``heatmort validate --part importance --array-index i`` (job 32).
Outputs: outputs/validation/_parts/importance_<model>_f<fold>.parquet -> importance.parquet, importance_summary.parquet.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import features as FE
from .. import folds as FO
from .. import metrics as M
from ..utils import atomic_write_parquet, consolidate_parts, get_logger

log = get_logger("importance")
EXCLUDE = {"prov", "date", "prov_cat"}


def strata_permutation(prov: np.ndarray, month: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Indices that shuffle rows within (province, month) blocks."""
    idx = np.arange(len(prov))
    out = idx.copy()
    key = pd.Series(prov.astype(np.int64) * 100 + month.astype(np.int64))
    for _, ii in key.groupby(key).indices.items():
        out[ii] = ii[rng.permutation(len(ii))]
    return out


def column_groups(cols) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for c in cols:
        if c in EXCLUDE:
            continue
        groups.setdefault(FE.feature_group(c), []).append(c)
    return groups


def _loss(y, mu, phi) -> tuple[float, float]:
    mu = np.clip(np.asarray(mu, float), 1e-9, None)
    dev = float(np.mean(M.poisson_deviance(y, mu)))
    crps = float(np.mean(M.crps_nb(np.asarray(y, float), mu, M.size_from_phi(mu, np.full(len(mu), phi)))))
    return dev, crps


def grouped_importance(X: pd.DataFrame, y: np.ndarray, predict, groups: dict[str, list[str]], prov: np.ndarray,
                       month: np.ndarray, phi: float, repeats: int, seed: int) -> pd.DataFrame:
    """``predict(X) -> mu`` on the test rows ``X``; returns one row per group with the mean loss increase."""
    rng = np.random.default_rng(seed)
    dev0, crps0 = _loss(y, predict(X), phi)
    rows = []
    for g, cols in groups.items():
        cols = [c for c in cols if c in X.columns]
        if not cols:
            continue
        inc_d, inc_c = [], []
        for _ in range(repeats):
            perm = strata_permutation(prov, month, rng)
            Xp = X.copy()
            Xp[cols] = X[cols].to_numpy()[perm]
            d, c = _loss(y, predict(Xp), phi)
            inc_d.append(d - dev0)
            inc_c.append(c - crps0)
        rows.append({"group": g, "n_cols": len(cols), "dev_base": dev0, "crps_base": crps0,
                     "dev_increase": float(np.mean(inc_d)), "dev_increase_sd": float(np.std(inc_d)),
                     "dev_increase_pct": 100 * float(np.mean(inc_d)) / dev0 if dev0 > 0 else np.nan,
                     "crps_increase": float(np.mean(inc_c)), "crps_increase_pct": 100 * float(np.mean(inc_c)) / crps0 if crps0 > 0 else np.nan})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ tasks
def models(cfg) -> list[str]:
    from ..models import ml_runner

    return ["dlnm"] + [m for m in ml_runner.model_list(cfg, "cv") if m != "baseline"]


def tasks(cfg) -> list[dict]:
    return [{"model": m, "fold": f["fold"]} for m in models(cfg) for f in FO.load(cfg)]


def _dlnm_importance(cfg, fold: dict, repeats: int, seed: int) -> pd.DataFrame:
    """DLNM (province fits, and BLUP-shrunk temperature coefficients): the design matrix [1, cross-basis, baseline]
    of the test rows is permuted by group — temperature = the cross-basis columns, season/calendar = the baseline."""
    from .. import panel as PN
    from ..models import dlnm as D
    from ..models import meta

    spec = D.Spec.from_cfg(cfg)
    L = FO.lag_max(cfg)
    frames = D.province_frames(PN.load(cfg, "all"))
    fits = {}
    for p, g in frames.items():
        tr, te = FO.masks(g, fold, L)
        if te.sum() == 0:
            continue
        pm = D.fit_predictive(g, spec, tr)
        if pm is not None:
            fits[p] = (pm, tr, te)
    provs = list(fits)
    shrink = None
    if len(provs) >= 3:
        try:
            mf = meta.mvmeta(np.array([fits[p][0].coef[1:1 + fits[p][0].ncb] for p in provs]),
                             np.array([fits[p][0].s1.vcov for p in provs]), None, method="reml", struct="diag")
            shrink = mf.blup if np.isfinite(mf.blup).all() else None
        except Exception as e:  # noqa: BLE001
            log.warning("meta-analysis failed in fold %s: %s", fold["fold"], e)
    out = []
    for name in ("dlnm_prov", "dlnm_blup"):
        if name == "dlnm_blup" and shrink is None:
            continue
        Xs, cs, ys, pr, mo, phis = [], [], [], [], [], []
        for i, p in enumerate(provs):
            pm, tr, te = fits[p]
            g = frames[p]
            cb = pm.s1.basis(spec)
            X = np.column_stack([np.ones(len(g)), cb(g[spec.exposure].to_numpy(float)), D._baseline_pred(g, spec, pm.t0)])
            c = pm.coef.copy()
            if name == "dlnm_blup":
                bc = D.refit_baseline(pm, g, spec, tr, shrink[i])
                c[1:1 + pm.ncb] = shrink[i]
                c[0], c[1 + pm.ncb:] = bc[0], bc[1:]
            Xs.append(X[te]), cs.append(np.repeat(c[None, :], te.sum(), axis=0))
            ys.append(g["deaths"].to_numpy(float)[te]), pr.append(np.full(te.sum(), p))
            mo.append(g["date"].dt.month.to_numpy()[te]), phis.append(np.full(te.sum(), pm.phi))
        nb = fits[provs[0]][0].ncb
        X = np.vstack(Xs)
        C = np.vstack(cs)
        cols = ["intercept"] + [f"cb_{k}" for k in range(nb)] + [f"base_{k}" for k in range(X.shape[1] - 1 - nb)]
        Xd = pd.DataFrame(X, columns=cols)
        groups = {"temperature": cols[1:1 + nb], "season / calendar": cols[1 + nb:]}
        phi = float(np.mean(np.concatenate(phis)))
        res = grouped_importance(Xd, np.concatenate(ys), lambda Z: np.exp(np.clip((Z.to_numpy() * C).sum(1), -30, 30)),
                                 groups, np.concatenate(pr), np.concatenate(mo), phi, repeats, seed)
        out.append(res.assign(model=name))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def run_task(cfg, array_index: int) -> None:
    from ..models import ml_runner

    t = tasks(cfg)[array_index]
    fold = [f for f in FO.load(cfg) if f["fold"] == t["fold"]][0]
    repeats = int(cfg.get_path("validation.importance.repeats", 5))
    seed = int(cfg.get("seed", 1)) + 7919 * t["fold"]
    if t["model"] == "dlnm":
        res = _dlnm_importance(cfg, fold, repeats, seed)
    else:
        ff = ml_runner.fit_fold(cfg, t["model"], t["fold"])
        te = ff["test"]
        X = ff["F"][te].reset_index(drop=True)
        G = ff["G"][te].reset_index(drop=True)
        res = grouped_importance(X, G["deaths"].to_numpy(float), lambda Z: ff["predict"](Z, te), column_groups(X.columns),
                                 G["prov"].to_numpy(), G["date"].dt.month.to_numpy(), float(ff["m"].phi), repeats, seed)
        res = res.assign(model=t["model"])
    if len(res):
        res = res.assign(fold=fold["fold"], test_year=fold["test_year"])
        atomic_write_parquet(res, cfg.path("outputs") / "validation" / "_parts" / f"importance_{t['model']}_f{t['fold']}.parquet")
        log.info("importance %s fold %d: %s", t["model"], t["fold"],
                 res.sort_values("dev_increase_pct", ascending=False)[["group", "dev_increase_pct"]].head(4).to_dict("records"))


def summarise(cfg) -> pd.DataFrame | None:
    d = cfg.path("outputs") / "validation"
    imp = consolidate_parts(d / "_parts", d / "importance.parquet", pattern="importance_*.parquet")
    if imp is None or not len(imp):
        return None
    imp = imp.drop_duplicates(["model", "group", "fold"], keep="last")
    atomic_write_parquet(imp, d / "importance.parquet")
    rows = []
    for (m, g), s in imp.groupby(["model", "group"]):
        v = s["dev_increase_pct"].to_numpy(float)
        k = len(v)
        se = float(np.std(v, ddof=1) / np.sqrt(k)) if k > 1 else np.nan
        from scipy import stats

        tq = float(stats.t.ppf(0.975, k - 1)) if k > 1 else np.nan
        rows.append({"model": m, "group": g, "n_folds": k, "dev_increase_pct": float(np.mean(v)),
                     "lo": float(np.mean(v) - tq * se) if k > 1 else np.nan, "hi": float(np.mean(v) + tq * se) if k > 1 else np.nan,
                     "crps_increase_pct": float(s["crps_increase_pct"].mean())})
    out = pd.DataFrame(rows)
    out["rank"] = out.groupby("model")["dev_increase_pct"].rank(ascending=False).astype(int)
    atomic_write_parquet(out, d / "importance_summary.parquet")
    return out
