"""ONE shared rolling-origin fold definition (by calendar year) for every model.

Fold f: train on all usable years < test_year (COVID years excluded when covid.mode == exclude),
test on test_year. Written to outputs/folds.json; every model reads it from there.

``masks(df, fold, L)`` is THE definition of the cases, used by every model of the shared comparison:
  train = usable day (MoMo final, not COVID-excluded, exposure present) of a training year with deaths observed
          and the full 0..L-day temperature history available
  test  = the same conditions in the test year
Every model fits on exactly ``train`` and is scored on exactly ``test``; each fit records the fingerprint of the
rows it used (heatmort.predstore.record_fit) and ``heatmort validate --part leakage`` checks them against these
canonical masks and runs the canary tests (scrambled test-year and future data must not change any fit).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import read_json, write_json


def define(cfg, years_available: list[int]) -> list[dict]:
    covid = set(cfg.get_path("covid.years", [])) if cfg.get_path("covid.mode", "exclude") == "exclude" else set()
    usable = sorted(y for y in years_available if y not in covid)
    folds = []
    for y in cfg["folds"]["test_years"]:
        if y not in usable:
            continue
        train = [t for t in usable if t < y]
        if len(train) < int(cfg["folds"]["min_train_years"]):
            continue
        folds.append({"fold": len(folds), "test_year": int(y), "train_years": train})
    return folds


def write(cfg) -> Path:
    from . import panel

    p = panel.load(cfg, "all", columns=["prov", "date", "year", "use"])
    yrs = sorted(p.loc[p["use"], "year"].unique().tolist())
    folds = define(cfg, yrs)
    out = cfg.path("outputs") / "folds.json"
    write_json({"years_available": yrs, "folds": folds}, out)
    return out


def load(cfg) -> list[dict]:
    f = cfg.path("outputs") / "folds.json"
    if not f.exists():
        write(cfg)
    return read_json(f)["folds"]


def split(df: pd.DataFrame, fold: dict) -> tuple[pd.Series, pd.Series]:
    tr = df["use"] & df["year"].isin(fold["train_years"])
    te = df["use"] & (df["year"] == fold["test_year"])
    return tr, te


def lag_max(cfg) -> int:
    return max(int(cfg["dlnm"]["lag_max"]), int(cfg["models"]["features"]["temp_lags"]))


def lag_ok(df: pd.DataFrame, L: int) -> np.ndarray:
    """True where the daily mean temperature of the day and of the L previous days is available (per province,
    rows in date order within each province, as in every panel slice)."""
    fin = np.isfinite(pd.to_numeric(df["tmean"], errors="coerce").to_numpy(float)).astype(float)
    s = pd.Series(fin, index=df.index)
    cnt = s.groupby(df["prov"].to_numpy()).transform(lambda v: v.rolling(L + 1, min_periods=L + 1).sum())
    return (cnt.to_numpy() >= L + 1)


def masks(df: pd.DataFrame, fold: dict, L: int) -> tuple[np.ndarray, np.ndarray]:
    """Canonical (train, test) boolean arrays aligned with ``df`` (see the module docstring)."""
    base = df["use"].to_numpy(bool) & np.isfinite(pd.to_numeric(df["deaths"], errors="coerce").to_numpy(float)) & lag_ok(df, L)
    yr = df["year"].to_numpy()
    return base & np.isin(yr, fold["train_years"]), base & (yr == int(fold["test_year"]))


def keys(df: pd.DataFrame, mask: np.ndarray | None = None) -> np.ndarray:
    """Row identifiers prov * 100000 + days since 1970 (sorted, int64) — the 'cases' of a model."""
    d = df if mask is None else df.loc[np.asarray(mask, bool)]
    k = d["prov"].to_numpy(np.int64) * 100000 + pd.to_datetime(d["date"]).to_numpy("datetime64[D]").astype(np.int64)
    return np.sort(k)


def fingerprint(k: np.ndarray) -> str:
    import hashlib

    return hashlib.sha1(np.ascontiguousarray(np.sort(np.asarray(k, np.int64))).tobytes()).hexdigest()[:16]
