"""`heatmort epi`: every analysis of the epidemiological layer -> outputs/epi/*.parquet + summary.json."""
from __future__ import annotations

import pandas as pd

from ..utils import atomic_write_parquet, get_logger, read_json, write_json
from . import associations, benchmark, descriptives, health_system, modifiers, risk, similarity, temporal

log = get_logger("epi")


def run(cfg, parts: list[str] | None = None) -> dict:
    out_dir = cfg.path("outputs") / "epi"
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = parts or ["descriptives", "risk", "associations", "similarity", "modifiers", "temporal", "benchmark", "health_system"]
    written: dict[str, int] = {}

    def save(tables: dict[str, pd.DataFrame]):
        for k, v in tables.items():
            if v is not None and len(v):
                atomic_write_parquet(v, out_dir / f"{k}.parquet")
                written[k] = len(v)

    def _risk():
        cur = risk.ccaa_curves(cfg, n_sim=int(cfg.get_path("epi.curve_n_sim", 300)))
        return {"risk_province": risk.indicators(cfg), "risk_ccaa": risk.ccaa_indicators(cfg, curves=cur), "curves_ccaa": cur}

    steps = {"descriptives": lambda: descriptives.run(cfg),
             "risk": _risk,
             "associations": lambda: associations.run(cfg),
             "similarity": lambda: similarity.run(cfg),
             "modifiers": lambda: modifiers.run(cfg),
             "temporal": lambda: temporal.run(cfg),
             "benchmark": lambda: benchmark.run(cfg),
             "health_system": lambda: health_system.run(cfg)}
    failed = []
    for name in todo:
        try:
            save(steps[name]())
            log.info("epi: %s done", name)
        except Exception as e:  # noqa: BLE001
            log.exception("epi step %s failed: %s", name, e)
            failed.append(name)
    summ = read_json(out_dir / "summary.json", {}) or {}
    summ.update(written)
    summ["failed_steps"] = failed
    write_json(summ, out_dir / "summary.json")
    if failed:
        raise RuntimeError(f"epi steps failed: {failed} (the others were written; see the log)")
    return written
