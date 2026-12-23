"""ML challengers on the shared panel and folds: CV predictions, counterfactual attribution with block-bootstrap
CIs, exposure–response (partial-dependence) curves and TreeSHAP summaries.

Array tasks (``heatmort ml --array-index i``; ``heatmort ml --count-tasks`` gives N for ``sbatch --array=0-(N-1)``):
  cv   tasks: one per (model, fold)
  attr tasks: one per (model, bootstrap chunk); chunk 0 also fits the point model, curves, daily AN and SHAP.
Outputs (consolidated by ``heatmort consolidate``): outputs/cv/predictions.parquet, outputs/ml/*.parquet.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .. import features as FE
from .. import folds as FO
from .. import panel as PN
from ..metrics import block_bootstrap_indices
from ..predstore import save_predictions
from ..utils import atomic_write_parquet, consolidate_parts, get_logger
from . import dlnm as D
from . import glm
from .ml import CountModel, monotone_features

log = get_logger("ml_runner")
CV_MODELS = ["baseline", "gbm", "gbm_monotone", "xgb", "ebm", "gbm_pollution", "gbm_cb", "hybrid", "automl", "gbm_dev"]
ATTR_MODELS = ["gbm", "gbm_monotone", "xgb", "ebm", "gbm_pollution", "gbm_cb", "automl"]
# gbm_cb  LightGBM whose temperature history is ALSO given as the DLNM cross-basis (the DLNM as feature maker)
# hybrid  DLNM (province, training years) as the offset + LightGBM learning only what the DLNM leaves (humidity,
#         pollution, wind, calendar, demography...): prediction-only; its SHAP shows what is added beyond temperature
# automl  FLAML search (LightGBM / XGBoost / random forest / extra trees) inside each fold; attribution = point only
# gbm_dev Boudreault et al. 2023 design (secondary): LightGBM on daily DEVIATIONS from a seasonal baseline fitted on
#         the training years (heatmort.models.deviation); prediction = baseline + predicted deviation


def model_list(cfg, kind: str) -> list[str]:
    base = CV_MODELS if kind == "cv" else ATTR_MODELS
    out = []
    for m in base:
        if m == "gbm_monotone" and not cfg.get_path("models.gbm_monotone.enabled", True):
            continue
        if m == "ebm" and not cfg.get_path("models.ebm.enabled", True):
            continue
        if m == "gbm_pollution" and not cfg.get_path("exposure.pollutants", True):
            continue
        if m == "gbm_cb" and not cfg.get_path("models.gbm_cb.enabled", True):
            continue
        if m == "hybrid" and not cfg.get_path("models.hybrid.enabled", True):
            continue
        if m == "automl" and not (cfg.get_path("models.automl.enabled", True) and _has_flaml()):
            continue
        if m == "gbm_dev" and not cfg.get_path("models.gbm_dev.enabled", True):
            continue
        out.append(m)
    return out


def _has_flaml() -> bool:
    try:
        import flaml  # noqa: F401
        return True
    except ImportError:
        return False


def tasks(cfg, models: list[str] | None = None, task: str = "all") -> list[dict]:
    folds = FO.load(cfg)
    out = []
    if task in ("all", "cv"):
        for m in model_list(cfg, "cv"):
            if models and m not in models:
                continue
            for f in folds:
                out.append({"kind": "cv", "model": m, "fold": f["fold"]})
    if task in ("all", "attribution", "shap"):
        nb = int(cfg["models"]["gbm"]["n_boot"])
        chunk = int(cfg.get_path("models.gbm.boot_chunk", 5))
        for m in model_list(cfg, "attr"):
            if models and m not in models:
                continue
            if m == "automl":          # one AutoML search per refit: point attribution only
                out.append({"kind": "attr", "model": m, "chunk": 0, "boots": [0]})
                continue
            for c in range(math.ceil((nb + 1) / chunk)):
                out.append({"kind": "attr", "model": m, "chunk": c, "boots": list(range(c * chunk, min((c + 1) * chunk, nb + 1)))})
    return out


# ------------------------------------------------------------------------------------------------ data
class Data:
    def __init__(self, cfg, subgroup: str = "all", pollution: bool = False, deaths_lags: bool = False, cross_basis: bool = False):
        self.cfg = cfg
        df = PN.load(cfg, subgroup)
        if pollution and not set(FE.POLL_VARS) & set(df.columns):
            pollution = False
        self.frames = D.province_frames(df)
        self.spec = FE.FeatureSpec.from_cfg(cfg, pollution=pollution, deaths_lags=deaths_lags, cross_basis=cross_basis)

    @classmethod
    def for_model(cls, cfg, model: str, subgroup: str = "all") -> "Data":
        return cls(cfg, subgroup, pollution=(model == "gbm_pollution"), cross_basis=model in ("gbm_cb", "automl"))

    def build(self, rows_for_refs: dict[int, np.ndarray] | None = None, frames: dict | None = None, refs=None):
        frames = frames or self.frames
        if refs is None:
            refs = {p: FE.province_refs(g, None if rows_for_refs is None else rows_for_refs[p]) for p, g in frames.items()}
        F = FE.build_panel(frames, self.spec, refs)
        G = pd.concat([g for g in frames.values()], axis=0)
        return F.reset_index(drop=True), G.reset_index(drop=True), refs


def _offset(G: pd.DataFrame) -> np.ndarray:
    return np.log(G["pop"].to_numpy(float) / 1e5)


def _transform(model: str, F: pd.DataFrame, refs, cfg) -> pd.DataFrame:
    if model == "gbm_monotone":
        return monotone_features(F, refs, int(cfg.get_path("models.gbm_monotone.ref_pct", 75)), int(cfg["models"]["features"]["temp_lags"]))
    return F


def _params(cfg, model: str) -> dict:
    p = dict(cfg["models"]["gbm"])
    if model == "ebm":
        p.update(cfg["models"]["ebm"])
    if model == "automl":
        p.update(cfg.get_path("models.automl", {}) or {})
    p["seed"] = int(cfg.get("seed", 1)) % 100000
    p["n_jobs"] = int(cfg.get_path("models.n_jobs", 0))
    return p


def holdout_rows(G: pd.DataFrame, train: np.ndarray) -> np.ndarray:
    """The temporal hold-out used for early stopping / AutoML ranking: the LAST training year (never the test year)."""
    years = sorted(G.loc[train, "year"].unique())
    if len(years) < 2:
        return np.zeros(len(G), bool)
    return train & (G["year"] == years[-1]).to_numpy()


def fit_model(cfg, model: str, F: pd.DataFrame, G: pd.DataFrame, train: np.ndarray, n_iter: int | None = None,
              offset: np.ndarray | None = None):
    """Fit one model on the rows ``train`` only. Early stopping (GBM/XGB) and the AutoML search use the last training
    year as hold-out, then the model is refitted on all training rows. ``offset`` (log scale) defaults to
    log(population / 100,000); the hybrid passes the DLNM's log expected deaths."""
    name = "gbm" if model in ("gbm_pollution", "gbm_cb", "hybrid") else model
    y = G["deaths"].to_numpy(float)
    off = _offset(G) if offset is None else offset
    if name == "automl":
        from .automl import AutoMLCount

        m = AutoMLCount(_params(cfg, model))
        val = holdout_rows(G, train)
        tr = train & ~val
        if val.any():
            m.fit(F[tr], y[tr], off[tr], F[val], y[val], off[val])
        else:
            m.fit(F[train], y[train], off[train])
        return m
    m = CountModel(name, _params(cfg, model))
    if n_iter is None and name != "ebm":
        val = holdout_rows(G, train)
        if val.any():
            tr = train & ~val
            m.fit(F[tr], y[tr], off[tr], F[val], y[val], off[val])
            n_iter = max(20, m.n_iter or 20)
            m = CountModel(name, _params(cfg, model), cols=m.cols)
    m.fit(F[train], y[train], off[train], n_iter=n_iter)
    return m


def dlnm_offset(cfg, data: "Data", G: pd.DataFrame, fold: dict) -> np.ndarray:
    """log expected deaths of the province predictive DLNM fitted on the fold's training cases (hybrid model)."""
    spec = D.Spec.from_cfg(cfg)
    L = FO.lag_max(cfg)
    out = np.full(len(G), np.nan)
    pos = 0
    for p, g in data.frames.items():
        tr, _ = FO.masks(g, fold, L)
        pm = D.fit_predictive(g, spec, tr)
        n = len(g)
        if pm is not None:
            out[pos:pos + n] = np.log(np.clip(D.predict_predictive(pm, g, spec), 1e-9, None))
        pos += n
    return out


# ------------------------------------------------------------------------------------------------ CV
def baseline_cv(cfg, data: Data, fold: dict) -> pd.DataFrame:
    """Province GLM with seasonality/trend/dow/holiday only (no temperature): the skill reference."""
    spec = D.Spec.from_cfg(cfg)
    L = FO.lag_max(cfg)
    out, ktr, kte, mtr = [], [], [], []
    for p, g in data.frames.items():
        tr, te = FO.masks(g, fold, L)
        if te.sum() == 0 or tr.sum() < 100:
            continue
        t0 = float(g.loc[tr, "time"].mean())
        X = np.column_stack([np.ones(len(g)), D._baseline_pred(g, spec, t0)])
        f = glm.fit_quasipoisson(X[tr], g.loc[tr, "deaths"].to_numpy(float), ridge=1e-8)
        out.append(pd.DataFrame({"prov": p, "date": g["date"].to_numpy()[te], "y": g["deaths"].to_numpy(float)[te],
                                 "mu": f.predict(X[te]), "phi": f.phi, "fold": fold["fold"], "test_year": fold["test_year"]}))
        ktr.append(FO.keys(g, tr)), kte.append(FO.keys(g, te)), mtr.append(pd.Series(f.predict(X[tr]), index=FO.keys(g, tr)))
    if out:
        from ..predstore import record_fit

        mu_tr = pd.concat(mtr).sort_index()
        record_fit(cfg, "baseline", fold, np.concatenate(ktr), np.concatenate(kte), mu_tr.to_numpy(), uses={"per_province_glm": True})
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def fit_fold(cfg, model: str, fold_id: int) -> dict:
    """Fit ``model`` on one fold's canonical training cases: everything run_cv and the importance job need."""
    fold = [f for f in FO.load(cfg) if f["fold"] == fold_id][0]
    data = Data.for_model(cfg, model)
    L = FO.lag_max(cfg)
    # province reference statistics (percentiles, climatology, cross-basis knots) from the TRAINING cases only
    rows = {p: FO.masks(g, fold, L)[0] for p, g in data.frames.items()}
    F, G, refs = data.build(rows_for_refs=rows)
    F = _transform(model, F, refs, cfg)
    train, test = FO.masks(G, fold, L)
    off = _offset(G)
    uses = {"holdout_last_training_year": FO.fingerprint(FO.keys(G, holdout_rows(G, train))),
            "reference_stats": "training cases"}
    if model == "hybrid":
        off = dlnm_offset(cfg, data, G, fold)
        ok = np.isfinite(off)
        train, test = train & ok, test & ok
        uses["offset"] = "province predictive DLNM fitted on the training cases"
    if model == "gbm_dev":
        from .deviation import deviation_fold

        return deviation_fold(cfg, data, F, G, train, test, fold, uses)
    m = fit_model(cfg, model, F, G, train, offset=off)
    return {"m": m, "F": F, "G": G, "train": train, "test": test, "off": off, "fold": fold, "uses": uses,
            "predict": lambda X, rows: m.predict(X, off[rows])}


def run_cv(cfg, model: str, fold_id: int) -> None:
    from ..predstore import record_fit

    fold = [f for f in FO.load(cfg) if f["fold"] == fold_id][0]
    if model == "baseline":
        pred = baseline_cv(cfg, Data.for_model(cfg, model), fold)
        if len(pred):
            save_predictions(cfg, pred, "baseline")
        return
    ff = fit_fold(cfg, model, fold_id)
    m, F, G, train, test, off, uses = ff["m"], ff["F"], ff["G"], ff["train"], ff["test"], ff["off"], ff["uses"]
    mu = ff["predict"](F[test], test)
    pred = pd.DataFrame({"prov": G.loc[test, "prov"].to_numpy(), "date": G.loc[test, "date"].to_numpy(),
                         "y": G.loc[test, "deaths"].to_numpy(float), "mu": mu, "phi": m.phi,
                         "fold": fold["fold"], "test_year": fold["test_year"]})
    save_predictions(cfg, pred, model)
    ktr = FO.keys(G, train)
    order = np.argsort(G["prov"].to_numpy(np.int64)[train] * 100000 + G["date"].to_numpy("datetime64[D]").astype(np.int64)[train], kind="stable")
    if model == "automl":
        uses["best_estimator"] = m.best_estimator
    record_fit(cfg, model, fold, ktr, FO.keys(G, test), ff["predict"](F[train], train)[order], uses=uses)
    if model == "automl":
        from ..utils import write_json

        write_json({"fold": fold["fold"], "best_estimator": m.best_estimator, "best_config": m.best_config},
                   cfg.path("outputs") / "ml" / "automl" / f"best_f{fold['fold']}.json")
    if model == "hybrid" and fold_id == max(f["fold"] for f in FO.load(cfg)):
        _hybrid_shap(cfg, m, F, G, train)
    log.info("cv %s fold %d: %d test rows, n_iter=%s, phi=%.2f", model, fold_id, len(pred), m.n_iter, m.phi)


def _hybrid_shap(cfg, m, F: pd.DataFrame, G: pd.DataFrame, train: np.ndarray) -> None:
    """What the GBM adds on top of the DLNM: mean |SHAP| of the residual model by feature theme."""
    rng = np.random.default_rng(int(cfg.get("seed", 1)))
    idx = np.flatnonzero(train)
    idx = np.sort(rng.choice(idx, min(len(idx), int(cfg["models"]["gbm"]["shap_sample"])), replace=False))
    C = m.contributions(F.iloc[idx])
    if C is None:
        return
    A = C.drop(columns=["bias"]).abs()
    imp = A.mean().rename("mean_abs_shap").reset_index().rename(columns={"index": "feature"})
    imp["theme"] = imp["feature"].map(FE.feature_group)
    imp["model"] = "hybrid"
    atomic_write_parquet(imp, cfg.path("outputs") / "ml" / "shap_hybrid.parquet")


# ------------------------------------------------------------------------------------------------ attribution
def _predict_frames(m: CountModel, model: str, data: Data, frames: dict, refs, cfg) -> np.ndarray:
    F, G, _ = data.build(frames=frames, refs=refs)
    F = _transform(model, F, refs, cfg)
    return m.predict(F, _offset(G))


def attribution(cfg, model: str, m: CountModel, data: Data, refs, boot: int, curve_step: int = 2) -> dict:
    """Per province: ML optimum (MMT) from counterfactual constant temperatures, then heat/cold/total AN."""
    tot_rows, mmt_rows, curve_rows, daily_rows = [], [], [], []
    for p, g in data.frames.items():
        use = g["use"].to_numpy(bool) & g["deaths"].notna().to_numpy()
        if use.sum() == 0:
            continue
        r = refs[p]
        grid = r["pcts"][np.arange(1, 100, curve_step)]
        comfort_cache = {}
        means = []
        for c in grid:
            comfort_cache[c] = FE.comfort_values(g, c, use)
            cf = FE.counterfactual_frame(g, c, comfort_cache[c], "total")
            mu = _predict_frames(m, model, data, {p: cf}, {p: r}, cfg)
            means.append(np.nanmean(mu[use]))
        means = np.array(means)
        mmt = float(grid[int(np.nanargmin(means))])
        mmt_rows.append({"model": model, "boot": boot, "prov": p, "mmt": mmt,
                         "mmt_pct": float(np.interp(mmt, r["pcts"], np.arange(101)))})
        if boot == 0:
            curve_rows.append(pd.DataFrame({"model": model, "prov": p, "temp": grid,
                                            "pct": np.interp(grid, r["pcts"], np.arange(101)), "rr": means / np.nanmin(means)}))
        comfort = FE.comfort_values(g, mmt, use)
        mu_obs = _predict_frames(m, model, data, {p: g}, {p: r}, cfg)
        an = {}
        for which in ("total", "heat", "cold"):
            mu_cf = _predict_frames(m, model, data, {p: FE.counterfactual_frame(g, mmt, comfort, which)}, {p: r}, cfg)
            an[which] = np.where(use, mu_obs - mu_cf, np.nan)
        dates = g["date"]
        deaths = np.where(use, g["deaths"].to_numpy(float), np.nan)
        if boot == 0:
            daily_rows.append(pd.DataFrame({"model": model, "prov": p, "date": dates.to_numpy(), "mu": mu_obs,
                                            "an": an["total"], "an_heat": an["heat"], "an_cold": an["cold"]})[use])
        pm = D.period_masks(dates)
        for per, mask in pm.items():
            if per.startswith("m") and boot > 0:
                continue          # monthly totals only for the point estimate
            mm = mask & use
            for comp, arr in an.items():
                tot_rows.append({"model": model, "boot": boot, "prov": str(p), "period": per, "component": comp,
                                 "an": float(np.nansum(arr[mm])), "deaths": float(np.nansum(deaths[mm]))})
    return {"totals": pd.DataFrame(tot_rows), "mmt": pd.DataFrame(mmt_rows),
            "curves": pd.concat(curve_rows, ignore_index=True) if curve_rows else pd.DataFrame(),
            "daily": pd.concat(daily_rows, ignore_index=True) if daily_rows else pd.DataFrame()}


def shap_summary(cfg, model: str, m: CountModel, F: pd.DataFrame, G: pd.DataFrame, use: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(int(cfg.get("seed", 1)))
    idx = np.flatnonzero(use)
    n = min(len(idx), int(cfg["models"]["gbm"]["shap_sample"]))
    idx = np.sort(rng.choice(idx, n, replace=False))
    C = m.contributions(F.iloc[idx])
    if C is None:
        return pd.DataFrame(), pd.DataFrame()
    temp_cols = [c for c in C.columns if c in FE.temperature_columns(list(C.columns)) or c.startswith(("hx_", "cx_"))]
    imp = C.drop(columns=["bias"]).abs().mean().sort_values(ascending=False).rename("mean_abs_shap").reset_index()
    imp = imp.rename(columns={"index": "feature"}).assign(model=model, group=lambda d: np.where(d["feature"].isin(temp_cols), "temperature", "other"))
    imp["theme"] = imp["feature"].map(FE.feature_group)
    # per province: mean |SHAP| summed within thematic groups (what drives the predictions where)
    A = C.drop(columns=["bias"]).abs()
    A.columns = [FE.feature_group(c) for c in A.columns]
    A = A.T.groupby(level=0).sum().T
    A["prov"] = G["prov"].to_numpy()[idx]
    byp = A.groupby("prov").mean().reset_index().melt(id_vars="prov", var_name="theme", value_name="mean_abs_shap")
    imp_prov = byp.assign(model=model)
    imp = pd.concat([imp, imp_prov.assign(feature="(province total)", group="by_province")], ignore_index=True)
    dep = pd.DataFrame({"model": model, "prov": G["prov"].to_numpy()[idx], "date": G["date"].to_numpy()[idx],
                        "tmean": G["tmean"].to_numpy(float)[idx], "shap_temperature": C[temp_cols].sum(axis=1).to_numpy(),
                        "shap_tmean_l0": C["tmean_l0"].to_numpy() if "tmean_l0" in C else np.nan})
    return imp, dep


def run_attr(cfg, model: str, boots: list[int], chunk: int) -> None:
    data = Data.for_model(cfg, model)
    F, G, refs = data.build()
    F = _transform(model, F, refs, cfg)
    use = G["use"].to_numpy(bool) & G["deaths"].notna().to_numpy()
    point = fit_model(cfg, model, F, G, use)
    parts = cfg.path("outputs") / "ml" / "_parts"
    acc = {"totals": [], "mmt": [], "curves": [], "daily": []}
    dates = np.sort(G.loc[use, "date"].unique())
    rng = np.random.default_rng(int(cfg.get("seed", 1)) + 1000 * chunk)
    block = int(cfg.get_path("validation.block_days", 28))
    for b in boots:
        if b == 0:
            m = point
            imp, dep = shap_summary(cfg, model, m, F, G, use)
            if len(imp):
                atomic_write_parquet(imp, parts / f"shap_importance_{model}.parquet")
                atomic_write_parquet(dep, parts / f"shap_dependence_{model}.parquet")
        else:
            sel_dates = dates[block_bootstrap_indices(len(dates), block, rng)]
            counts = pd.Series(sel_dates).value_counts()
            w = G["date"].map(counts).fillna(0).to_numpy()
            rows = np.repeat(np.flatnonzero(use & (w > 0)), w[use & (w > 0)].astype(int))
            Fb, Gb = F.iloc[rows].reset_index(drop=True), G.iloc[rows].reset_index(drop=True)
            m = fit_model(cfg, model, Fb, Gb, np.ones(len(rows), bool), n_iter=point.n_iter)
        res = attribution(cfg, model, m, data, refs, b, curve_step=2 if b == 0 else 5)
        for k in acc:
            if len(res[k]):
                acc[k].append(res[k])
        log.info("attribution %s boot %d done", model, b)
    for k, v in acc.items():
        if v:
            atomic_write_parquet(pd.concat(v, ignore_index=True), parts / f"{k}_{model}_c{chunk}.parquet")


def consolidate(cfg) -> None:
    out = cfg.path("outputs") / "ml"
    parts = out / "_parts"
    for k in ("totals", "mmt", "curves", "daily", "shap_importance", "shap_dependence"):
        files = sorted(parts.glob(f"{k}_*.parquet")) if parts.exists() else []
        if not files:
            continue
        new = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        dest = out / f"{k}.parquet"
        if dest.exists():
            old = pd.read_parquet(dest)
            if "boot" in new and "boot" in old:
                key = set(zip(new["model"], new["boot"]))
                old = old[~pd.Series(list(zip(old["model"], old["boot"])), index=old.index).isin(key)]
            else:
                old = old[~old["model"].isin(new["model"].unique())]
            new = pd.concat([old, new], ignore_index=True)
        atomic_write_parquet(new, dest)
        for f in files:
            f.unlink()
    if parts.exists():
        try:
            parts.rmdir()
        except OSError:
            pass


def run(cfg, models: list[str] | None = None, array_index: int | None = None, task: str = "all") -> None:
    tl = tasks(cfg, models, task)
    sel = [tl[array_index]] if array_index is not None else tl
    for t in sel:
        if t["kind"] == "cv":
            run_cv(cfg, t["model"], t["fold"])
        else:
            run_attr(cfg, t["model"], t["boots"], t["chunk"])
    if array_index is None:
        from ..predstore import consolidate as pc

        pc(cfg)
        consolidate(cfg)
