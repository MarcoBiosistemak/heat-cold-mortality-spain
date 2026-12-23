"""Falsification checks.

negative_control: FUTURE temperature (mean of days t+1..t+7) cannot cause deaths on day t. It is added to the
  stage-1 DLNM (natural spline, 3 df) and to the GBM as a feature; its pooled association / attributable
  share must be ~0. A clear non-null signal flags residual confounding (season, epidemics) or leakage.
transfer: leave-one-province-out on the last fold — the temperature response is learned WITHOUT the province
  (DLNM: pooled cross-basis from the other provinces' meta-analysis; GBM: model trained on the others) and the
  baseline only from the province's own training years. Scored like every CV model ("*_lopo").
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import folds as FO
from .. import panel as PN
from .. import provinces as P
from ..models import dlnm as D
from ..models import glm, meta, splines
from ..predstore import save_predictions
from ..utils import atomic_write_parquet, get_logger

log = get_logger("checks")


def future_mean(x: np.ndarray, k: int = 7) -> np.ndarray:
    s = pd.Series(x)
    return s[::-1].rolling(k, min_periods=k).mean()[::-1].shift(-1).to_numpy()


def negative_control(cfg) -> pd.DataFrame:
    spec = D.Spec.from_cfg(cfg)
    df = PN.load(cfg, "all")
    frames = D.province_frames(df)
    k = int(cfg["validation"]["negative_control_lead"])
    ys, Ss, rows = [], [], []
    for p, g in frames.items():
        x = g["tmean"].to_numpy(float)
        fut = future_mean(x, k)
        rows_ = g["use"].to_numpy(bool) & np.isfinite(g["deaths"].to_numpy(float)) & np.isfinite(fut)
        if rows_.sum() < 200:
            continue
        cb = splines.dlnm_temperature_basis(x[rows_], spec.knots_pct, spec.L, spec.lag_nk)
        CB = cb(x)
        rows_ &= np.isfinite(CB).all(1)
        fb = splines.NS(np.percentile(fut[rows_], [33, 67]), (np.nanmin(fut[rows_]), np.nanmax(fut[rows_])))
        FB = fb(fut)
        B = D._baseline_attr(g, rows_, spec)
        X = np.column_stack([np.ones(len(g)), CB, FB, B])[rows_]
        keep = X.std(0) > 0
        keep[0] = True
        f = glm.fit_quasipoisson(X[:, keep], g.loc[rows_, "deaths"].to_numpy(float), ridge=1e-8)
        coef = np.zeros(X.shape[1])
        coef[keep] = f.coef
        V = np.zeros((X.shape[1],) * 2)
        V[np.ix_(keep, keep)] = f.vcov
        idx = slice(1 + cb.ncol, 1 + cb.ncol + fb.df)
        b, Vb = coef[idx], V[idx, idx]
        p50, p99, p1 = np.percentile(fut[rows_], [50, 99, 1])
        dv99 = (fb(np.array([p99])) - fb(np.array([p50])))[0]
        dv1 = (fb(np.array([p1])) - fb(np.array([p50])))[0]
        rows.append({"prov": p, "rr_future_p99": float(np.exp(dv99 @ b)), "rr_future_p99_lo": float(np.exp(dv99 @ b - 1.96 * np.sqrt(dv99 @ Vb @ dv99))),
                     "rr_future_p99_hi": float(np.exp(dv99 @ b + 1.96 * np.sqrt(dv99 @ Vb @ dv99))),
                     "rr_future_p1": float(np.exp(dv1 @ b)), "wald_p": _wald_p(b, Vb)})
        ys.append(b)
        Ss.append(Vb)
    res = pd.DataFrame(rows)
    res["prov"] = res["prov"].astype(str)
    if len(ys) >= 3:
        mf = meta.mvmeta(np.array(ys), np.array(Ss), None, method="reml", struct="diag")
        w = float(mf.beta @ np.linalg.pinv(mf.vcov_beta) @ mf.beta)
        from scipy import stats

        res = pd.concat([res, pd.DataFrame([{"prov": "pooled", "wald_p": float(stats.chi2.sf(w, len(mf.beta)))}])], ignore_index=True)
    return res


def _wald_p(b, V) -> float:
    from scipy import stats

    try:
        w = float(b @ np.linalg.pinv(V) @ b)
        return float(stats.chi2.sf(w, len(b)))
    except Exception:  # noqa: BLE001
        return np.nan


def negative_control_gbm(cfg) -> pd.DataFrame:
    """GBM with the future-temperature feature: share of predicted variation attributable to it (should be ~0)."""
    from ..models import ml_runner as MR

    data = MR.Data(cfg)
    F, G, refs = data.build()
    F["tfut_ma1_7"] = G.groupby("prov")["tmean"].transform(lambda s: pd.Series(future_mean(s.to_numpy(float), int(cfg["validation"]["negative_control_lead"])), index=s.index))
    use = G["use"].to_numpy(bool) & G["deaths"].notna().to_numpy()
    m = MR.fit_model(cfg, "gbm", F, G, use)
    mu = m.predict(F, MR._offset(G))
    F2 = F.copy()
    F2["tfut_ma1_7"] = G.groupby("prov")["tmean"].transform("median")
    mu2 = m.predict(F2, MR._offset(G))
    rows = []
    for p, gi in G[use].groupby("prov"):
        i = gi.index
        rows.append({"prov": p, "an_future": float(np.nansum(mu[i] - mu2[i])), "deaths": float(G.loc[i, "deaths"].sum()),
                     "mean_abs_rel_change": float(np.nanmean(np.abs(mu[i] / mu2[i] - 1)))})
    out = pd.DataFrame(rows)
    out["af_future"] = out["an_future"] / out["deaths"]
    return out


def transfer(cfg, array_index: int | None = None) -> None:
    """Leave-one-province-out: can a model fitted elsewhere predict a province it has never seen?"""
    provs = sorted(int(p) for p in PN.load(cfg, "all", columns=["prov"])["prov"].unique())
    groups = [(f"p{p}", [p]) for p in provs]
    _transfer(cfg, [groups[array_index]] if array_index is not None else groups, "lopo")


def ccaa_groups(cfg) -> list[tuple[str, list[int]]]:
    provs = sorted(int(p) for p in PN.load(cfg, "all", columns=["prov"])["prov"].unique())
    cm = P.ccaa_map()
    out: dict[str, list[int]] = {}
    for p in provs:
        out.setdefault(cm.get(p, "NA"), []).append(p)
    return sorted(out.items())


def transfer_ccaa(cfg, array_index: int | None = None) -> None:
    """Leave-one-autonomous-community-out: a whole regional health system is held out (all its provinces), the
    models are fitted on the rest of Spain and predict it — the deployment question for a health service without
    its own model. The held-out provinces contribute only their own historical death level (as a service would)."""
    groups = ccaa_groups(cfg)
    _transfer(cfg, [groups[array_index]] if array_index is not None else groups, "loco")


def _transfer(cfg, holdouts: list[tuple[str, list[int]]], suffix: str) -> None:
    from ..models import ml_runner as MR

    fold = FO.load(cfg)[-1]
    spec = D.Spec.from_cfg(cfg)
    df = PN.load(cfg, "all")
    frames = D.province_frames(df)
    # DLNM: fit_predictive on the training years once per province
    L = FO.lag_max(cfg)
    pms = {}
    for p, g in frames.items():
        tr = FO.masks(g, fold, L)[0]
        pm = D.fit_predictive(g, spec, tr)
        if pm is not None:
            pms[p] = (pm, tr)
    data = MR.Data(cfg)
    rows_ref = {p: FO.masks(g, fold, L)[0] for p, g in frames.items()}
    F, G, refs = data.build(rows_for_refs=rows_ref)
    G_train, G_test = FO.masks(G, fold, L)
    for label, held in holdouts:
        others = [p for p in pms if p not in held]
        mr = None
        if len(others) >= 3:
            # pooled OVERALL cumulative curve from the other provinces (meta-analysis of reduced coefficients,
            # which live in each province's percentile-based basis), spread across lags: theta = red ⊗ w with
            # s·w = 1, so that the reduced (overall) curve of theta equals the pooled one exactly
            red_others = np.array([pms[p][0].s1.red_coef for p in others])
            S_red = np.array([pms[p][0].s1.red_vcov for p in others])
            mr = meta.mvmeta(red_others, S_red, None, method="reml", struct="diag")
        # GBM trained without the held-out provinces (their categories are unseen: LightGBM treats them as missing)
        train = G_train & ~G["prov"].isin(held).to_numpy()
        m = MR.fit_model(cfg, "gbm", F, G, train) if train.sum() > 0 else None
        for hold in held:
            if hold not in pms:
                continue
            g = frames[hold]
            pm, tr = pms[hold]
            te = FO.masks(g, fold, L)[1]
            rec = pd.DataFrame({"prov": hold, "date": g["date"].to_numpy()[te], "y": g["deaths"].to_numpy(float)[te],
                                "fold": fold["fold"], "test_year": fold["test_year"]})
            if mr is not None:
                cb_h = pm.s1.basis(spec)
                s_ = cb_h.lagbasis.sum(axis=0)
                w = s_ / (s_ @ s_)      # minimum-norm lag weights with s·w = 1 (stable; reproduces the pooled curve)
                cbc = np.outer(mr.beta, w).ravel()
                bc = D.refit_baseline(pm, g, spec, tr, cbc)
                mu = D.predict_predictive(pm, g, spec, cb_coef=cbc, baseline_coef=bc)
                save_predictions(cfg, rec.assign(mu=mu[te], phi=pm.phi), f"dlnm_{suffix}", tag=f"{label}_p{hold}")
            if m is None:
                continue
            hm = (G["prov"] == hold).to_numpy()
            own_tr = hm & G_train
            lvl = G.loc[own_tr, "deaths"].sum() / np.nansum(m.predict(F[own_tr], MR._offset(G)[own_tr]))
            idx_te = hm & G_test
            mu_te = m.predict(F[idx_te], MR._offset(G)[idx_te]) * lvl
            save_predictions(cfg, pd.DataFrame({"prov": hold, "date": G.loc[idx_te, "date"].to_numpy(), "y": G.loc[idx_te, "deaths"].to_numpy(float),
                                                "mu": mu_te, "phi": m.phi, "fold": fold["fold"], "test_year": fold["test_year"]}),
                             f"gbm_{suffix}", tag=f"{label}_p{hold}")
        log.info("transfer (%s): %s done", suffix, label)
