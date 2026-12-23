"""One prediction store for every model (shared folds): outputs/cv/predictions.parquet.

Columns: model, fold, test_year, prov, date, y, mu, phi (quasi-Poisson dispersion; NB size = mu/(phi-1))
and optionally size (explicit NB size) and q05..q95 for sample-based models. Array tasks write part files
outputs/cv/_parts/<model>__f<fold>.parquet, merged by ``consolidate``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .utils import atomic_write_parquet, get_logger

log = get_logger("predstore")
REQUIRED = ["model", "fold", "test_year", "prov", "date", "y", "mu"]


def save_predictions(cfg, df: pd.DataFrame, model: str, tag: str | None = None) -> Path:
    df = df.copy()
    df["model"] = model
    miss = [c for c in REQUIRED if c not in df]
    if miss:
        raise ValueError(f"predictions for {model} miss columns {miss}")
    if "phi" not in df and "size" not in df:
        df["phi"] = 1.0
    folds = "_".join(str(f) for f in sorted(df["fold"].unique()))
    p = cfg.path("outputs") / "cv" / "_parts" / f"{model}__f{folds}{'_' + tag if tag else ''}.parquet"
    atomic_write_parquet(df, p)
    return p


def fit_fingerprint(mu_train: np.ndarray) -> str:
    """Fingerprint of a fitted model = its in-sample predictions on the training cases (rounded log scale). Two fits
    with the same fingerprint learned the same function on those cases; the leakage canary compares them."""
    import hashlib

    v = np.round(np.log(np.clip(np.asarray(mu_train, float), 1e-12, None)), 7)
    return hashlib.sha1(np.ascontiguousarray(np.nan_to_num(v, nan=-999.0)).tobytes()).hexdigest()[:16]


def record_fit(cfg, model: str, fold: dict, train_keys: np.ndarray, test_keys: np.ndarray, mu_train: np.ndarray | None = None,
               uses: dict | None = None, tag: str | None = None) -> Path:
    """Ledger entry of one fit: which cases it trained on and which it predicted (fingerprints of the sorted
    prov×date keys), plus any other data use (e.g. the early-stopping hold-out) and the fit fingerprint.
    Checked by heatmort.validation.leakage against the canonical masks of heatmort.folds."""
    from .folds import fingerprint
    from .utils import write_json

    rec = {"model": model, "fold": int(fold["fold"]), "test_year": int(fold["test_year"]),
           "n_train": int(len(train_keys)), "train_fp": fingerprint(train_keys),
           "n_test": int(len(test_keys)), "test_fp": fingerprint(test_keys),
           "fit_fp": fit_fingerprint(mu_train) if mu_train is not None else None,
           "train_years": sorted({int(y) for y in pd.to_datetime((np.asarray(train_keys) % 100000).astype("datetime64[D]")).year}),
           "uses": uses or {}}
    p = cfg.path("outputs") / "cv" / "_ledger" / f"{model}__f{fold['fold']}{'_' + tag if tag else ''}.json"
    write_json(rec, p)
    return p


def ledger(cfg) -> pd.DataFrame:
    from .utils import read_json

    d = cfg.path("outputs") / "cv" / "_ledger"
    rows = [read_json(f) for f in sorted(d.glob("*.json"))] if d.exists() else []
    return pd.DataFrame(rows)


def consolidate(cfg) -> Path | None:
    parts = cfg.path("outputs") / "cv" / "_parts"
    out = cfg.path("outputs") / "cv" / "predictions.parquet"
    files = sorted(parts.glob("*.parquet")) if parts.exists() else []
    if not files:
        return out if out.exists() else None
    new = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    if out.exists():
        old = pd.read_parquet(out)
        key = set(zip(new["model"], new["fold"], new["prov"]))
        old = old[~pd.Series(list(zip(old["model"], old["fold"], old["prov"])), index=old.index).isin(key)]
        new = pd.concat([old, new], ignore_index=True)
    atomic_write_parquet(new.sort_values(["model", "fold", "prov", "date"]), out)
    for f in files:
        f.unlink()
    try:
        parts.rmdir()
    except OSError:
        pass
    return out


def load(cfg) -> pd.DataFrame:
    consolidate(cfg)
    p = cfg.path("outputs") / "cv" / "predictions.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame(columns=REQUIRED)


def nb_size(df: pd.DataFrame) -> np.ndarray:
    from .metrics import size_from_phi

    if "size" in df and df["size"].notna().any():
        s = df["size"].to_numpy(float)
        if "phi" in df:
            alt = size_from_phi(df["mu"].to_numpy(float), df["phi"].fillna(1.0).to_numpy(float))
            s = np.where(np.isfinite(s), s, alt)
        return s
    return size_from_phi(df["mu"].to_numpy(float), df["phi"].fillna(1.0).to_numpy(float))
