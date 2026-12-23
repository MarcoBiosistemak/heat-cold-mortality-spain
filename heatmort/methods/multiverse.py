"""Multiverse / specification curve of the heat and cold burden.

Every combination of reasonable modelling choices is fitted with the same two-stage machinery:
  lag_max            7, 14, 21, 28 days
  knots              (10, 75, 90) [main], (25, 50, 75), (10, 50, 90) percentiles of the exposure
  df_time_per_year   6, 8, 10
  exposure           tmean, tmax, tnight, humidex_mean
  mmt_range          (1, 99) [main], (10, 90) percentiles
  meta_predictors    [tmean_avg, tmean_iqr] [main], none
(576 specifications; methods.multiverse can restrict the grid). Per specification: national heat and cold
attributable fractions with 95% intervals (joint draws), the Basque Country's, the median MMT percentile and the
residual heterogeneity. A spec's index is stable, so array tasks can process chunks.
Outputs: outputs/methods/_parts -> outputs/methods/multiverse.parquet
"""
from __future__ import annotations

import itertools
from dataclasses import replace

import numpy as np
import pandas as pd

from .. import panel as PN
from ..models import dlnm as D
from ..utils import atomic_write_parquet, get_logger
from .mechanisms import mdir

log = get_logger("methods.multiverse")

GRID = {"lag_max": [7, 14, 21, 28], "knots": [(10, 75, 90), (25, 50, 75), (10, 50, 90)], "df_time": [6, 8, 10],
        "exposure": ["tmean", "tmax", "tnight", "humidex_mean"], "mmt_range": [(1, 99), (10, 90)],
        "meta": ["avg_iqr", "none"]}
MAIN = {"lag_max": 21, "knots": (10, 75, 90), "df_time": 8, "exposure": "tmean", "mmt_range": (1, 99), "meta": "avg_iqr"}


def specs(cfg) -> list[dict]:
    g = dict(GRID)
    for k, v in (cfg.get_path("methods.multiverse.grid", {}) or {}).items():
        g[k] = [tuple(x) if isinstance(x, list) else x for x in v]
    keys = list(g)
    out = []
    for i, combo in enumerate(itertools.product(*[g[k] for k in keys])):
        d = dict(zip(keys, combo))
        d["spec_id"] = i
        d["is_main"] = all(d[k] == MAIN[k] for k in MAIN)
        out.append(d)
    return out


def run_spec(cfg, df: pd.DataFrame, sp: dict) -> dict:
    base = D.Spec.from_cfg(cfg)
    spec = replace(base, L=int(sp["lag_max"]), knots_pct=tuple(sp["knots"]), df_time_per_year=int(sp["df_time"]),
                   exposure=sp["exposure"], mmt_range=tuple(sp["mmt_range"]))
    preds = list(cfg["dlnm"]["meta_predictors"]) if sp["meta"] == "avg_iqr" else []
    # rows with a missing exposure stay in place (lags must be contiguous); stage 1 drops them from the fit
    res = D.two_stage(df, spec, preds, np.random.default_rng(int(cfg.get("seed", 1)) + sp["spec_id"]),
                      n_sim=int(cfg.get_path("methods.multiverse.n_sim", 200)), with_periods=False)
    t = res["totals"]
    es = t[(t["prov"] == "ES") & (t["period"] == "all")].set_index("component")
    tc = res["totals_ccaa"]
    pv = tc[(tc["ccaa"] == "PV") & (tc["period"] == "all")].set_index("component")
    bl = res["blup"]
    out = {k: (str(v) if isinstance(v, tuple) else v) for k, v in sp.items()}
    for comp in ("heat", "cold"):
        for lab, tab in (("es", es), ("pv", pv)):
            if comp in tab.index:
                out.update({f"af_{comp}_{lab}": float(tab.loc[comp, "af"]), f"af_{comp}_{lab}_lo": float(tab.loc[comp, "af_lo"]),
                            f"af_{comp}_{lab}_hi": float(tab.loc[comp, "af_hi"]), f"an_{comp}_{lab}": float(tab.loc[comp, "an"])})
    out["mmt_pct_median"] = float(bl["mmt_pct"].median())
    m = res["meta"]
    out["i2"] = float(m.get("I2", np.nan)) if isinstance(m, dict) else np.nan
    out["n_prov"] = int(len(bl))
    return out


def run_task(cfg, chunk: int, n_chunks: int) -> None:
    all_specs = specs(cfg)
    mine = [s for s in all_specs if s["spec_id"] % n_chunks == chunk]
    df = PN.load(cfg, "all")
    rows = []
    for sp in mine:
        try:
            rows.append(run_spec(cfg, df, sp))
        except Exception as e:  # noqa: BLE001
            log.error("multiverse spec %d failed: %s", sp["spec_id"], e)
        log.info("multiverse spec %d done", sp["spec_id"])
    if rows:
        atomic_write_parquet(pd.DataFrame(rows), mdir(cfg) / "_parts" / f"multiverse_{chunk:03d}.parquet")


def consolidate(cfg) -> pd.DataFrame | None:
    files = sorted((mdir(cfg) / "_parts").glob("multiverse_*.parquet"))
    dest = mdir(cfg) / "multiverse.parquet"
    frames = [pd.read_parquet(f) for f in files]
    if dest.exists():
        old = pd.read_parquet(dest)
        ids = set(pd.concat(frames)["spec_id"]) if frames else set()
        frames = [old[~old["spec_id"].isin(ids)]] + frames
    if not frames:
        return None
    d = pd.concat(frames, ignore_index=True).sort_values("spec_id")
    atomic_write_parquet(d, dest)
    for f in files:
        f.unlink()
    return d
