"""Deep temporal challengers (GPU): N-HiTS and TFT from neuralforecast with a NEGATIVE-BINOMIAL output.

One global model across provinces (unique_id = province). Inputs: past deaths (masked with
``available_mask = 0`` on COVID/provisional/non-usable days so they never enter the loss), future-known
exogenous variables (temperatures, humidex, calendar — ERA5 as a perfect forecast; ECMWF ensembles in the
forecasting stage), static province descriptors. Targets are MoMo's corrected counts ROUNDED to integers
(the NB likelihood needs integers; rounding error < 0.5 death/day).

Evaluation: rolling origins over each test year (step 1 day, horizon H = forecast.horizons max), trained on
the fold's training years only (shared folds). Predictions at every lead go to outputs/forecast/_parts and
are scored with the other forecasters (AUC/CRPS by lead). The deep models are forecasters only: no
counterfactual attribution (their history channel already carries past heat, so a counterfactual on the
exogenous inputs alone would not be comparable with the DLNM/GBM attributable numbers).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import folds as FO
from .. import panel as PN
from ..utils import atomic_write_parquet, get_logger

log = get_logger("deep")
FUTR = ["tmean", "tmax", "tmin", "tnight", "humidex_mean", "doy_sin", "doy_cos", "dow", "holiday"]
STATIC = ["prov_tavg", "prov_tiqr", "lat"]


def long_frame(cfg, train_years: list[int] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Long input frame. No look-ahead: masked targets are filled with the TRAILING 56-day median of usable past
    deaths (never later days), and the static province descriptors come from the fold's training years only."""
    from .. import provinces as P

    df = PN.load(cfg, "all")
    df = df.sort_values(["prov", "date"]).reset_index(drop=True)
    w = 2 * np.pi * df["doy"] / 365.25
    out = pd.DataFrame({"unique_id": df["prov"].astype(str).to_numpy(), "ds": df["date"].to_numpy()})
    y = df["deaths"].to_numpy(float)
    use = df["use"].to_numpy(bool) & np.isfinite(y)
    # fill masked targets (excluded from the loss, but seen as history) with the trailing median of usable PAST days
    past = pd.Series(np.where(use, y, np.nan), index=df.index)
    med = past.groupby(df["prov"].to_numpy()).transform(lambda s: s.rolling(56, min_periods=1).median().ffill()).to_numpy()
    # days before any usable death (exposure spin-up): the province median over its TRAINING years (never test/future)
    trn = use & (df["year"].isin(train_years).to_numpy() if train_years is not None else True)
    pmed = pd.Series(np.where(trn, y, np.nan)).groupby(df["prov"].to_numpy()).transform("median").to_numpy()
    first = np.where(np.isfinite(pmed), pmed, 0.0)
    med = np.where(np.isfinite(med), med, first)
    out["y"] = np.rint(np.where(use, y, med))
    out["available_mask"] = use.astype(int)
    for c in ["tmean", "tmax", "tmin", "tnight", "humidex_mean"]:
        out[c] = df[c].interpolate(limit_direction="both").to_numpy(float)
    out["doy_sin"], out["doy_cos"] = np.sin(w).to_numpy(), np.cos(w).to_numpy()
    out["dow"] = df["dow"].to_numpy(float)
    out["holiday"] = df["holiday"].fillna(0).to_numpy(float)
    out["year"] = df["year"].to_numpy()
    tab = P.table().set_index("ine_code")
    ref = df[df["use"] & (df["year"].isin(train_years) if train_years is not None else True)]
    st = ref.groupby("prov")["tmean"].agg(prov_tavg="mean", prov_tiqr=lambda s: s.quantile(.75) - s.quantile(.25)).reset_index()
    st["lat"] = st["prov"].map(tab["lat"]).astype(float)
    st["unique_id"] = st["prov"].astype(str)
    return out, st[["unique_id"] + STATIC]


NB_PROBS_MAX = 1.0 - 1e-6


def safe_nb_scale_decouple(output, loc=None, scale=None):
    """neuralforecast's negative-binomial parameters with ``probs`` kept below 1. There probs = x / (1 + x) + 1e-8
    with x = mu * alpha; in float32 it rounds to exactly 1.0 once x > ~3e7 (a large network output, e.g. early in
    training), which torch rejects: "Expected parameter probs ... to satisfy the constraint HalfOpenInterval(0, 1)"
    (N-HiTS, test year 2026, on Hyperion). Identical to the original wherever probs < 1 - 1e-6; NaN still raises."""
    from neuralforecast.losses.pytorch import nbinomial_scale_decouple

    total_count, probs = nbinomial_scale_decouple(output, loc=loc, scale=scale)
    return total_count, probs.clamp(max=NB_PROBS_MAX)


def nb_loss():
    from neuralforecast.losses.pytorch import DistributionLoss

    loss = DistributionLoss(distribution="NegativeBinomial", level=[80, 90])
    loss.scale_decouple = safe_nb_scale_decouple          # module-level function: picklable
    return loss


def make_model(name: str, cfg, n_series: int, seed_offset: int = 0):
    from neuralforecast.models import NHITS, TFT

    d = cfg["models"]["deep"]
    H = int(max(cfg["forecast"]["horizons"]))
    common = dict(h=H, input_size=int(d["input_size"]), loss=nb_loss(),
                  futr_exog_list=FUTR, stat_exog_list=STATIC, scaler_type="robust", max_steps=int(d["max_steps"]),
                  batch_size=int(d["batch_size"]), random_seed=(int(cfg.get("seed", 1)) + seed_offset) % 10000,
                  accelerator=str(d.get("accelerator", "auto")), enable_progress_bar=False, logger=False,
                  enable_checkpointing=False)
    if name == "nhits":
        return NHITS(**common)
    if name == "tft":
        return TFT(hidden_size=32, **common)
    raise ValueError(name)


def run_fold(cfg, name: str, fold: dict, seed_offset: int = 0, nf_cls=None) -> pd.DataFrame:
    """Rolling-origin forecasts of one test year, LEAK-FREE BY CONSTRUCTION: the model is fitted once on the
    data up to the first origin, then every origin c is forecast from a frame that ENDS at c (the last 2 x input_size
    days) plus the known future exogenous variables of c+1..c+H (no deaths). An earlier version used neuralforecast's
    cross_validation over the whole test year and failed the canary: forecasts issued before a cut changed by up to
    16-19% when only later deaths were scrambled (training was reproducible), so the library path saw later deaths."""
    if nf_cls is None:
        from neuralforecast import NeuralForecast as nf_cls

    lf, st = long_frame(cfg, fold["train_years"])
    te_year = fold["test_year"]
    lf = lf[lf["year"] <= te_year].copy()
    # mask everything that is not a training year (the test year is predicted, never trained on)
    lf.loc[~lf["year"].isin(fold["train_years"] + [te_year]), "available_mask"] = 0
    lf["ds"] = pd.to_datetime(lf["ds"])
    test_days = lf.loc[(lf["year"] == te_year), "ds"].drop_duplicates().sort_values()
    if len(test_days) == 0:
        return pd.DataFrame()
    H = int(max(cfg["forecast"]["horizons"]))
    step = int(cfg.get_path("models.deep.step_size", 1))
    first = test_days.iloc[0] - pd.Timedelta(days=H)
    last_day = lf["ds"].max()
    model = make_model(name, cfg, lf["unique_id"].nunique(), seed_offset=seed_offset)
    nf = nf_cls(models=[model], freq="D")
    nf.fit(df=lf.loc[lf["ds"] <= first].drop(columns=["year"]), static_df=st, val_size=0)
    keep = 2 * int(cfg["models"]["deep"]["input_size"])
    by_ds = lf.drop(columns=["year"]).sort_values(["unique_id", "ds"])
    fut_cols = ["unique_id", "ds"] + FUTR
    frames = []
    for c in pd.date_range(first, test_days.iloc[-1] - pd.Timedelta(days=1), freq=f"{step}D"):
        hist = by_ds[(by_ds["ds"] <= c) & (by_ds["ds"] > c - pd.Timedelta(days=keep))]
        fdates = pd.date_range(c + pd.Timedelta(days=1), periods=H, freq="D")
        futr = by_ds.loc[by_ds["ds"].isin(fdates), fut_cols]
        if fdates[-1] > last_day:      # beyond the data: repeat the last known exogenous row (those targets are dropped)
            tail = futr.sort_values("ds").groupby("unique_id").tail(1)
            pad = [tail.assign(ds=d) for d in fdates[fdates > last_day]]
            futr = pd.concat([futr] + pad, ignore_index=True)
        fc = nf.predict(df=hist, static_df=st, futr_df=futr.sort_values(["unique_id", "ds"]).reset_index(drop=True))
        fc = fc.reset_index() if "unique_id" not in fc.columns else fc
        frames.append(fc.assign(cutoff=c))
    cv = pd.concat(frames, ignore_index=True)
    col = [c for c in cv.columns if c.lower().startswith(name.upper()) or c.startswith(type(model).__name__)]
    mean_col = [c for c in col if not ("-lo-" in c or "-hi-" in c)]
    mu_col = mean_col[0]
    cv["lead"] = (pd.to_datetime(cv["ds"]) - pd.to_datetime(cv["cutoff"])).dt.days
    out = cv[cv["lead"].isin(cfg["forecast"]["horizons"])].rename(columns={"ds": "date", mu_col: "mu"})
    out["prov"] = out["unique_id"].astype(int)
    out = out.merge(lf[["unique_id", "ds", "y", "available_mask"]].rename(columns={"ds": "date", "y": "y_obs"}),
                    on=["unique_id", "date"], how="left")
    out = out[out["available_mask"] == 1]
    lo = [c for c in col if "-lo-90" in c]
    hi = [c for c in col if "-hi-90" in c]
    res = pd.DataFrame({"model": name, "fold": fold["fold"], "test_year": te_year, "prov": out["prov"],
                        "origin": pd.to_datetime(out["cutoff"]), "date": pd.to_datetime(out["date"]), "lead": out["lead"],
                        "y": out["y_obs"], "mu": out["mu"]})
    if lo and hi:
        # moment-match an NB size from the 90% interval width (for CRPS / exceedance probabilities)
        sd = (out[hi[0]] - out[lo[0]]) / (2 * 1.645)
        var = np.maximum(sd.to_numpy(float) ** 2, res["mu"].to_numpy(float) * 1.0001)
        res["size"] = res["mu"].to_numpy(float) ** 2 / np.maximum(var - res["mu"].to_numpy(float), 1e-6)
    return res[res["date"].dt.year == te_year].reset_index(drop=True)


def fit_with_retry(cfg, name: str, fold: dict, fit=None) -> pd.DataFrame:
    """One fold; if training diverges (torch rejects the distribution parameters: "Expected parameter ..."), retry
    once with another random seed (same specification), logged. Any other error, or a second failure, raises."""
    fit = fit or run_fold
    try:
        return fit(cfg, name, fold)
    except ValueError as e:
        if "Expected parameter" not in str(e):
            raise
        log.warning("%s fold %d: training diverged (%s); retrying once with seed offset 1", name, fold["fold"],
                    str(e).splitlines()[0][:160])
        return fit(cfg, name, fold, seed_offset=1)


def run(cfg, models: list[str] | None = None, array_index: int | None = None) -> None:
    if not cfg.get_path("models.deep.enabled", True):
        log.info("deep models disabled")
        return
    try:
        import neuralforecast  # noqa: F401
        import torch
    except ImportError as e:
        log.error("neuralforecast/torch not installed (%s): install slurms/requirements-dl.txt", e)
        return
    log.info("torch %s, CUDA available: %s", torch.__version__, torch.cuda.is_available())
    names = models or list(cfg["models"]["deep"]["models"])
    tl = [(n, f) for n in names for f in FO.load(cfg)]
    sel = [tl[array_index]] if array_index is not None else tl
    parts = cfg.path("outputs") / "forecast" / "_parts"
    for n, f in sel:
        res = fit_with_retry(cfg, n, f)
        if len(res):
            atomic_write_parquet(res, parts / f"deep_{n}_f{f['fold']}.parquet")
            log.info("%s fold %d: %d lead-predictions", n, f["fold"], len(res))
