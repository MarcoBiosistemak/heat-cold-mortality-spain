"""Validation entry point: ``heatmort validate --part {sim, sim-aggregate, compare, negative-control, transfer,
transfer-ccaa, covid, leakage, cases, all}``.

leakage = canary tests (scrambled test-year / future data must not change any fit; job 54); cases = ledger audit
(every model trained and scored on the canonical cases; also run by compare)."""
from __future__ import annotations

import pandas as pd

from ..utils import atomic_write_parquet, consolidate_parts, get_logger
from . import checks, compare, simulate

log = get_logger("validation")


def count_tasks(cfg, part: str) -> int:
    if part == "sim":
        return len(simulate.tasks(cfg))
    if part == "transfer":
        from .. import panel as PN

        return int(PN.load(cfg, "all", columns=["prov"])["prov"].nunique())
    if part == "transfer-ccaa":
        return len(checks.ccaa_groups(cfg))
    if part == "importance":
        from . import importance

        return len(importance.tasks(cfg))
    return 1


def sim_aggregate(cfg) -> pd.DataFrame | None:
    out = cfg.path("outputs") / "validation"
    df = consolidate_parts(out / "_parts", out / "sim_results.parquet", pattern="sim_*.parquet")
    if df is None or not len(df):
        return None
    s = simulate.summarise(df)
    atomic_write_parquet(s, out / "sim_summary.parquet")
    return s


def run(cfg, part: str = "all", array_index: int | None = None) -> None:
    out = cfg.path("outputs") / "validation"
    if part in ("sim", "all"):
        tl = simulate.tasks(cfg)
        for t in ([tl[array_index]] if (array_index is not None and part == "sim") else tl):
            simulate.run_task(cfg, t)
    if part in ("sim-aggregate", "all"):
        s = sim_aggregate(cfg)
        if s is not None:
            log.info("simulation summary:\n%s", s[s["level"] == "national"].round(3).to_string())
    if part in ("negative-control", "all"):
        nc = checks.negative_control(cfg)
        atomic_write_parquet(nc, out / "negative_control_dlnm.parquet")
        try:
            atomic_write_parquet(checks.negative_control_gbm(cfg), out / "negative_control_gbm.parquet")
        except ImportError as e:
            log.warning("GBM negative control skipped: %s", e)
    if part in ("transfer", "all"):
        checks.transfer(cfg, array_index if part == "transfer" else None)
    if part in ("transfer-ccaa", "all"):
        checks.transfer_ccaa(cfg, array_index if part == "transfer-ccaa" else None)
    if part in ("covid", "all"):
        from . import covid

        covid.run(cfg)
    if part in ("leakage", "all"):
        from . import leakage

        leakage.canary(cfg)
    if part == "importance":
        from . import importance

        if array_index is None:
            for i in range(len(importance.tasks(cfg))):
                importance.run_task(cfg, i)
        else:
            importance.run_task(cfg, array_index)
    if part in ("importance-summary", "compare"):
        from . import importance

        s_ = importance.summarise(cfg)
        if s_ is not None:
            log.info("permutation importance (test years):\n%s", s_.sort_values(["model", "rank"]).round(2).to_string())
    if part == "cases":
        from . import leakage

        leakage.cases_audit(cfg)
    if part in ("compare", "all"):
        compare.run(cfg)
