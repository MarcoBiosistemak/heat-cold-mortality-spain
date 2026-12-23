"""Heatmort projections --step download | climate | demography | impact | consolidate | all

  download    one array task per (GCM, SSP): CMIP6 monthly tas/tasmax for Spain -> province monthly series
  climate     merge the downloads -> interim/cmip6_monthly.parquet + cmip6_deltas.parquet (+ availability table)
  demography  Eurostat EUROPOP2025 regional projections -> interim/population_projections.parquet
  impact      one array task per experiment (task 0 = present + no_climate_change) -> outputs/projections/_parts
  consolidate -> outputs/projections/impacts.parquet, decomposition.parquet, warming.parquet
  all         everything sequentially (smoke / small runs)
"""
from __future__ import annotations

import sys

from ..utils import atomic_write_parquet, get_logger
from . import cmip6, demography, impact

log = get_logger("projections")


def count_tasks(cfg, step: str) -> int:
    if step == "download":
        return len(cmip6.tasks(cfg))
    if step == "impact":
        return len(impact.tasks(cfg))
    return 1


def run(cfg, step: str = "all", array_index: int | None = None, retry_unavailable: bool = False) -> None:
    if not cfg.get_path("projections.enabled", True):
        log.info("projections disabled (projections.enabled=false)")
        return
    if step in ("download", "all"):
        tl = cmip6.tasks(cfg)
        idx = range(len(tl)) if array_index is None else [array_index]
        fails = 0
        for i in idx:
            m, e = tl[i]
            fails += cmip6.run_task(cfg, m, e, retry_unavailable=retry_unavailable)
        if fails and step == "download":
            log.error("%d CMIP6 chunks failed transiently: resubmit the same array task(s)", fails)
            sys.exit(1)
    if step in ("climate", "all"):
        cmip6.consolidate(cfg)
        av = cmip6.availability(cfg)
        if len(av):
            atomic_write_parquet(av, cfg.path("outputs") / "projections" / "cmip6_availability.parquet")
            ok = av[av["status"] == "ok"].groupby("experiment")["model"].nunique().to_dict()
            log.info("GCMs available per experiment: %s", ok)
    if step in ("demography", "all"):
        demography.build(cfg, force=step == "demography")
    if step in ("impact", "all"):
        n = len(impact.tasks(cfg))
        idx = range(n) if array_index is None else [array_index]
        for i in idx:
            impact.run_task(cfg, i)
    if step in ("consolidate", "all"):
        impact.consolidate(cfg)
