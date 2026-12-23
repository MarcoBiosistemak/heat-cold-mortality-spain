"""Proof that the test year is invisible to every model and that every model uses the same cases.

1. Same cases (``cases_audit``, cheap, runs with every comparison): each fit records the fingerprint of the
   prov × day cases it trained on and predicted (heatmort.predstore.record_fit); they must equal the canonical
   masks of heatmort.folds for that fold, and the stored predictions must cover exactly the canonical test cases.

2. Canary tests (``canary``, job 54): for one fold every model of the shared comparison is refitted in separate
   workspaces on altered copies of the panel:
      original            the real panel
      repeat              the real panel again             -> run-to-run determinism (control)
      outcomes_scrambled  deaths of the test year AND of every later year replaced by random values
      exposures_scrambled temperature, humidity, wind and pollutants of the test year and later replaced
   Pass:  outcomes_scrambled -> identical test-year predictions and identical fit fingerprints (in-sample
          predictions on the training cases): the models cannot have used test or future deaths;
          exposures_scrambled -> identical fit fingerprints: nothing learned (coefficients, knots, percentiles,
          climatologies, early stopping, AutoML search) used test-year or future exposures; the test-year
          predictions DO change, as they must (the day's exposure is the input of a hindcast).
   Positive control: a LightGBM deliberately trained on the test year too ("leaky_control") goes through the same
   variants and MUST be flagged — evidence that the tests have the power to detect a leak.
   Forecasting track (dlnm_fc, gbm_direct, clim; N-HiTS and TFT when PyTorch is installed, trained reproducibly
   on CPU and also run twice on identical data — "repeat" — so a difference can be told from non-reproducibility):
      after_cut_scrambled deaths after a cut date inside the test year replaced
   Pass:  every forecast issued at an origin <= the cut date is identical (no look-ahead). E1 / E2 probabilities
          follow Janoš et al. (the mortality term of E1 is known; the E2 threshold is set on the evaluation period)
          and are reported separately; E2op (threshold from the training years) must be identical.
Outputs: outputs/validation/leakage_canary.parquet, leakage_canary.json, cases_audit.parquet.
"""
from __future__ import annotations

import copy
import shutil

import numpy as np
import pandas as pd

from .. import folds as FO
from .. import panel as PN
from ..predstore import ledger, load as load_pred
from ..utils import atomic_write_parquet, get_logger, write_json

log = get_logger("leakage")
EXPOSURE_PREFIXES = ("tmean", "tmax", "tmin", "tday", "tnight", "humidex", "utci", "td_", "rh_", "ws_", "u10", "v10",
                     "o3", "pm25", "pm10", "no2")


# ------------------------------------------------------------------------------------------------ same cases
def canonical(cfg, df: pd.DataFrame | None = None) -> pd.DataFrame:
    df = PN.load(cfg, "all") if df is None else df
    L = FO.lag_max(cfg)
    rows = []
    for f in FO.load(cfg):
        tr, te = FO.masks(df, f, L)
        rows.append({"fold": f["fold"], "test_year": f["test_year"], "canon_n_train": int(tr.sum()),
                     "canon_train_fp": FO.fingerprint(FO.keys(df, tr)), "canon_n_test": int(te.sum()),
                     "canon_test_fp": FO.fingerprint(FO.keys(df, te)), "train_years": f["train_years"]})
    return pd.DataFrame(rows)


def cases_audit(cfg) -> pd.DataFrame | None:
    """Ledger of every fit vs the canonical cases, plus prediction coverage."""
    led = ledger(cfg)
    if led.empty:
        return None
    can = canonical(cfg).drop(columns=["train_years"])
    a = led.merge(can, on=["fold", "test_year"], how="left")
    a["train_cases_identical"] = (a["train_fp"] == a["canon_train_fp"]) & (a["n_train"] == a["canon_n_train"])
    a["test_cases_identical"] = (a["test_fp"] == a["canon_test_fp"]) & (a["n_test"] == a["canon_n_test"])
    pred = load_pred(cfg)
    if len(pred):
        pk = pred.assign(_k=pred["prov"].astype(np.int64) * 100000 + pd.to_datetime(pred["date"]).to_numpy("datetime64[D]").astype(np.int64))
        fp = pk.groupby(["model", "fold"])["_k"].apply(lambda k: FO.fingerprint(k.to_numpy())).rename("pred_fp").reset_index()
        a = a.merge(fp, on=["model", "fold"], how="left")
        a["predictions_cover_test_cases"] = a["pred_fp"] == a["canon_test_fp"]
    a["holdout"] = a["uses"].map(lambda u: "last training year" if isinstance(u, dict) and u.get("holdout_last_training_year") else "")
    a["verdict"] = np.where(a["train_cases_identical"] & a["test_cases_identical"]
                            & a.get("predictions_cover_test_cases", pd.Series(True, index=a.index)).fillna(False), "PASS", "CHECK")
    cols = ["model", "fold", "test_year", "n_train", "canon_n_train", "train_cases_identical", "n_test", "canon_n_test",
            "test_cases_identical", "predictions_cover_test_cases", "holdout", "train_years", "verdict"]
    out = a[[c for c in cols if c in a]].sort_values(["fold", "model"]).reset_index(drop=True)
    atomic_write_parquet(out.assign(train_years=out["train_years"].astype(str)), cfg.path("outputs") / "validation" / "cases_audit.parquet")
    bad = out[out["verdict"] != "PASS"]
    if len(bad):
        log.warning("cases audit: %d fits not on the canonical cases:\n%s", len(bad), bad.to_string())
    else:
        log.info("cases audit: all %d fits trained and were scored on the canonical cases", len(out))
    return out


# ------------------------------------------------------------------------------------------------ canary
def _exposure_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith(EXPOSURE_PREFIXES) and pd.api.types.is_numeric_dtype(df[c])]


def _alter(df: pd.DataFrame, variant: str, test_year: int, cut: pd.Timestamp, seed: int) -> pd.DataFrame:
    d = df.copy()
    rng = np.random.default_rng(seed)
    if variant == "outcomes_scrambled":
        m = (d["year"] >= test_year).to_numpy() & d["deaths"].notna().to_numpy()
        v = d.loc[m, "deaths"].to_numpy(float)
        d.loc[m, "deaths"] = rng.permutation(v) * rng.uniform(0.5, 1.5, m.sum())
    elif variant == "exposures_scrambled":
        m = (d["year"] >= test_year).to_numpy()
        for c in _exposure_cols(d):
            d[c] = d[c].astype("float64")
            x = d.loc[m, c].to_numpy(float)
            ok = np.isfinite(x)
            x[ok] = x[ok] + rng.normal(0, max(np.nanstd(x), 1e-6), ok.sum())
            d.loc[m, c] = x
    elif variant == "after_cut_scrambled":
        m = (pd.to_datetime(d["date"]) > cut).to_numpy() & d["deaths"].notna().to_numpy()
        v = d.loc[m, "deaths"].to_numpy(float)
        d.loc[m, "deaths"] = rng.permutation(v) * rng.uniform(0.5, 1.5, m.sum())
    return d


def _workspace(cfg, name: str, df: pd.DataFrame, fold: dict):
    root = cfg.path("outputs") / "validation" / "_leakage" / name
    if root.exists():
        shutil.rmtree(root)
    ws = copy.deepcopy(cfg)
    ws["paths"] = dict(cfg["paths"])
    ws["paths"]["panel"] = str(root / "panel")
    ws["paths"]["outputs"] = str(root / "outputs")
    ws["paths"]["logs"] = str(root / "logs")
    ws.setdefault("models", {})["n_jobs"] = 1                       # determinism
    if ws.get_path("models.automl") is not None:
        ws["models"]["automl"] = dict(ws["models"]["automl"], n_jobs=1)
    atomic_write_parquet(df, ws.path("panel") / "panel.parquet")
    write_json({"years_available": sorted(df.loc[df["use"], "year"].unique().tolist()), "folds": [fold]},
               ws.path("outputs") / "folds.json")
    return ws


CONTROL = "leaky_control"


def _leaky_control(ws, fold: dict) -> None:
    """POSITIVE CONTROL: a LightGBM deliberately trained on the training years AND the test year. The canary must
    flag it — this shows the tests can detect a leak, i.e. that a pass of the real models means something."""
    from ..models import ml_runner as MR
    from ..predstore import record_fit, save_predictions

    data = MR.Data.for_model(ws, "gbm")
    L = FO.lag_max(ws)
    rows = {p: np.logical_or(*FO.masks(g, fold, L)) for p, g in data.frames.items()}
    F, G, refs = data.build(rows_for_refs=rows)
    train, test = FO.masks(G, fold, L)
    leak = train | test
    m = MR.fit_model(ws, "gbm", F, G, leak, n_iter=int(ws["models"]["gbm"].get("n_estimators", 300)) // 3)
    off = MR._offset(G)
    save_predictions(ws, pd.DataFrame({"prov": G.loc[test, "prov"].to_numpy(), "date": G.loc[test, "date"].to_numpy(),
                                       "y": G.loc[test, "deaths"].to_numpy(float), "mu": m.predict(F[test], off[test]), "phi": m.phi,
                                       "fold": fold["fold"], "test_year": fold["test_year"]}), CONTROL)
    k = FO.keys(G, leak)
    order = np.argsort(G["prov"].to_numpy(np.int64)[leak] * 100000 + G["date"].to_numpy("datetime64[D]").astype(np.int64)[leak], kind="stable")
    record_fit(ws, CONTROL, fold, k, FO.keys(G, test), m.predict(F[leak], off[leak])[order], uses={"control": "trained on the test year"})


def _hindcast(ws, models: list[str], control: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    from ..models import dlnm, ml_runner

    fold = FO.load(ws)[0]
    if any(m.startswith("dlnm") for m in models):
        dlnm.run(ws, stage="cv", engine="python")
    for m in models:
        if not m.startswith("dlnm"):
            ml_runner.run_cv(ws, m, fold["fold"])
    if control:
        _leaky_control(ws, fold)
    pred = load_pred(ws)
    return pred[pred["model"].isin(models + [CONTROL])], ledger(ws)


DEEP_MODELS = ("nhits", "tft")


def _deep_rows(ws, deep_steps: int) -> pd.DataFrame:
    """N-HiTS and TFT on the workspace's fold, trained REPRODUCIBLY (CPU, one thread, deterministic algorithms,
    fixed seed), so that two runs on identical data give identical forecasts and any difference is due to data."""
    try:
        import neuralforecast  # noqa: F401
        import torch
    except ImportError:
        log.info("PyTorch/neuralforecast not installed: deep models left out of the forecasting canary")
        return pd.DataFrame()
    from ..models import deep as DP

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=True)
    w2 = copy.deepcopy(ws)
    w2["models"]["deep"] = dict(w2["models"]["deep"], max_steps=int(deep_steps), accelerator="cpu")
    out = []
    for m in DEEP_MODELS:
        r = DP.run_fold(w2, m, FO.load(ws)[0])
        if len(r):
            out.append(r.assign(source="perfect"))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def _forecast(ws, deep: bool, deep_steps: int) -> pd.DataFrame:
    from ..forecast import pipeline

    pipeline.run_source(ws, "perfect")
    f = ws.path("outputs") / "forecast" / "rows_perfect.parquet"
    rows = pd.read_parquet(f) if f.exists() else pd.DataFrame()
    if deep:
        r = _deep_rows(ws, deep_steps)
        if len(r):
            rows = pd.concat([rows, r], ignore_index=True)
    return rows


def _prob_diffs(g: pd.DataFrame) -> dict:
    """Largest change of the operational event probabilities between the two runs. A model without them (the deep
    rows enter the canary as mean/size only: all NaN) gets NaN = not applicable, not a failure (NaN was once
    read as a failure, so N-HiTS/TFT failed with identical forecasts)."""
    out = {}
    for pcol in ("p_e2op", "p_e3"):
        o, v = f"{pcol}_o", f"{pcol}_v"
        if o in g and v in g:
            d = np.abs(g[v].to_numpy(float) - g[o].to_numpy(float))
            both_nan = np.isnan(g[o].to_numpy(float)) & np.isnan(g[v].to_numpy(float))
            one_nan = np.isnan(d) & ~both_nan
            out[f"max_abs_diff_{pcol}"] = np.inf if one_nan.any() else (float(np.nanmax(d)) if (~np.isnan(d)).any() else np.nan)
    return out


def _forecast_pass(rec: dict, tol: float) -> bool:
    ok = rec["max_rel_diff_pred"] <= max(tol, 1e-7)
    for p in ("p_e2op", "p_e3"):
        v = rec.get(f"max_abs_diff_{p}", np.nan)
        ok = ok and (np.isnan(v) or v <= 1e-9)
    return bool(ok)


def _cmp_pred(a: pd.DataFrame, b: pd.DataFrame, keys=("model", "prov", "date")) -> pd.DataFrame:
    j = a.merge(b, on=list(keys), how="outer", suffixes=("_o", "_v"), indicator=True)
    out = []
    for m, g in j.groupby("model"):
        both = g[g["_merge"] == "both"]
        rel = np.abs(both["mu_v"].to_numpy(float) / np.maximum(both["mu_o"].to_numpy(float), 1e-12) - 1)
        out.append({"model": m, "rows_original": int((g["_merge"] != "right_only").sum()), "rows_variant": int((g["_merge"] != "left_only").sum()),
                    "same_rows": bool((g["_merge"] == "both").all()), "max_rel_diff_pred": float(np.nanmax(rel)) if len(rel) else np.nan})
    return pd.DataFrame(out)


def canary(cfg, fold_id: int | None = None, models: list[str] | None = None) -> pd.DataFrame:
    from ..models import ml_runner

    lc = cfg.get_path("validation.leakage", {}) or {}
    tol = float(lc.get("tolerance", 1e-9))
    folds = FO.load(cfg)
    fid = int(lc.get("fold", 0)) if fold_id is None else fold_id
    fold = [f for f in folds if f["fold"] == fid][0]
    ty = int(fold["test_year"])
    cut = pd.Timestamp(f"{ty}-{lc.get('cut_month_day', '07-15')}")
    if models is None:
        models = list(lc.get("models") or (["dlnm_prov", "dlnm_blup"] + ml_runner.model_list(cfg, "cv")))
    df = PN.load(cfg, "all")
    seed = int(cfg.get("seed", 1))
    res: dict[str, tuple] = {}
    for v in ("original", "repeat", "outcomes_scrambled", "exposures_scrambled"):
        ws = _workspace(cfg, v, _alter(df, v, ty, cut, seed + 17), fold)
        res[v] = _hindcast(ws, models)
        log.info("leakage canary: %s done", v)
    rows = []
    po, lo = res["original"]
    for v in ("repeat", "outcomes_scrambled", "exposures_scrambled"):
        pv, lv = res[v]
        c = _cmp_pred(po[["model", "prov", "date", "mu"]], pv[["model", "prov", "date", "mu"]])
        fo = lo.set_index("model")[["fit_fp", "train_fp", "n_train"]]
        fv = lv.set_index("model")[["fit_fp", "train_fp", "n_train"]]
        c["same_training_cases"] = c["model"].map(lambda m: bool(m in fo.index and m in fv.index and fo.loc[m, "train_fp"] == fv.loc[m, "train_fp"]))
        c["same_fit"] = c["model"].map(lambda m: bool(m in fo.index and m in fv.index and fo.loc[m, "fit_fp"] == fv.loc[m, "fit_fp"]))
        if v in ("repeat", "outcomes_scrambled"):
            c["expected"] = "identical predictions and fit"
            c["pass"] = c["same_rows"] & (c["max_rel_diff_pred"] <= tol) & c["same_fit"]
        else:
            c["expected"] = "identical fit (predictions change: exposures are the inputs)"
            c["pass"] = c["same_rows"] & c["same_fit"]
        ctl = c["model"] == CONTROL
        if ctl.any() and v != "repeat":
            # the control trained on the test year MUST be caught
            c.loc[ctl, "expected"] = "control trained on the test year: must be DETECTED (fit or predictions change)"
            c.loc[ctl, "pass"] = ~c.loc[ctl, "same_fit"] | (c.loc[ctl, "max_rel_diff_pred"] > tol)
        rows.append(c.assign(track="hindcast", variant=v, fold=fid, test_year=ty))
    # forecasting track
    if lc.get("forecast", True):
        fr = {}
        deep_on, steps = bool(lc.get("deep", True)), int(lc.get("deep_max_steps", 20))
        deep_rep = pd.DataFrame()
        for v in ("original", "after_cut_scrambled"):
            ws = _workspace(cfg, f"fc_{v}", _alter(df, v, ty, cut, seed + 29), fold)
            fr[v] = _forecast(ws, deep_on, steps)
            if v == "original" and deep_on:
                deep_rep = _deep_rows(ws, steps)          # the same data again: is deep training reproducible?
        a, b = fr["original"], fr["after_cut_scrambled"]
        reproducible = {}
        if len(deep_rep) and len(a):
            key = ["model", "prov", "date", "lead"]
            jr = a[a["model"].isin(DEEP_MODELS)].merge(deep_rep, on=key, suffixes=("_o", "_r"))
            for m, g in jr.groupby("model"):
                rel = float(np.abs(g["mu_r"] / np.maximum(g["mu_o"], 1e-12) - 1).max())
                reproducible[m] = rel <= max(tol, 1e-7)
                rows.append(pd.DataFrame([{"model": m, "rows_original": len(g), "rows_variant": len(g), "same_rows": True,
                                           "max_rel_diff_pred": rel, "track": "forecast", "variant": "repeat", "fold": fid,
                                           "test_year": ty, "expected": "identical forecasts from a second training run",
                                           "pass": reproducible[m]}]))
        if len(a) and len(b):
            for frame in (a, b):
                frame["origin"] = pd.to_datetime(frame["origin"]) if "origin" in frame else pd.to_datetime(frame["date"]) - pd.to_timedelta(frame["lead"], "D")
            key = ["model", "prov", "date", "lead"]
            j = a.merge(b, on=key, suffixes=("_o", "_v"))
            j = j[j["origin_o"] <= cut]
            for m, g in j.groupby("model"):
                rel = np.abs(g["mu_v"] / np.maximum(g["mu_o"], 1e-12) - 1)
                rec = {"model": m, "rows_original": len(g), "rows_variant": len(g), "same_rows": True,
                       "max_rel_diff_pred": float(rel.max()), "track": "forecast", "variant": "after_cut_scrambled",
                       "fold": fid, "test_year": ty, "expected": f"forecasts issued at origins <= {cut.date()} identical"}
                rec.update(_prob_diffs(g))
                for pcol in ("p_e1", "p_e2"):
                    if f"{pcol}_o" in g:
                        rec[f"by_design_diff_{pcol}"] = float(np.nanmax(np.abs(g[f"{pcol}_v"] - g[f"{pcol}_o"]))) if g[f"{pcol}_o"].notna().any() else np.nan
                rec["pass"] = _forecast_pass(rec, tol)
                if m in DEEP_MODELS and not reproducible.get(m, True):
                    rec["expected"] += " (INCONCLUSIVE: training not reproducible, see the repeat row)"
                rows.append(pd.DataFrame([rec]))
    out = pd.concat(rows, ignore_index=True)
    d = cfg.path("outputs") / "validation"
    atomic_write_parquet(out, d / "leakage_canary.parquet")
    summ = {"fold": fid, "test_year": ty, "train_years": fold["train_years"], "cut_date": str(cut.date()),
            "all_pass": bool(out["pass"].all()), "n_checks": int(len(out)),
            "positive_control_detected": bool(out.loc[(out["model"] == CONTROL) & (out["variant"] != "repeat"), "pass"].all())
            if (out["model"] == CONTROL).any() else None,
            "failed": out.loc[~out["pass"], ["track", "variant", "model"]].to_dict("records")}
    write_json(summ, d / "leakage_canary.json")
    (log.info if summ["all_pass"] else log.error)("leakage canary: %s (%d checks)", "ALL PASS" if summ["all_pass"] else "FAILURES", len(out))
    if not lc.get("keep_workspaces", False):
        shutil.rmtree(cfg.path("outputs") / "validation" / "_leakage", ignore_errors=True)
    return out
