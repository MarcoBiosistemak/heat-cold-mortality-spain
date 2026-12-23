"""The whole chain on 2 provinces × 2 years (configs/smoke.yaml), each step timed, SMOKE_REPORT.md at the end.
Synthetic inputs by default (NetCDF/CSV with the real layouts); ``--real`` downloads the real data for the
two provinces instead (needs the credentials of docs/RUNNING.md)."""
from __future__ import annotations

import time
import traceback

from .utils import atomic_write_text, get_logger

log = get_logger("smoke")


def run(cfg, real: bool = False, skip: list[str] | None = None) -> bool:
    skip = set(skip or [])
    from . import folds, panel, storage, synthetic
    from .data import momo, static
    from .exposure import aggregate as A

    steps = []

    def step(name, fn):
        if name in skip:
            steps.append((name, "skipped", 0.0, ""))
            return
        t0 = time.time()
        try:
            fn()
            steps.append((name, "OK", time.time() - t0, ""))
        except Exception as e:  # noqa: BLE001
            steps.append((name, "FAIL", time.time() - t0, f"{type(e).__name__}: {e}"))
            log.error("smoke step %s failed:\n%s", name, traceback.format_exc())

    if real:
        from .data import covid

        step("download_static", lambda: (static.build_boundaries(cfg), static.build_population(cfg), static.build_popgrid(cfg),
                                         covid.build(cfg)))
        step("download_momo", lambda: momo.download(cfg))
        step("exposures", lambda: [A.run_year(cfg, y) for y in A.exposure_years(cfg)])
        step("daily", lambda: A.build_daily(cfg))
        step("momo_parse", lambda: momo.build(cfg))
    else:
        step("synthetic_inputs+exposures", lambda: synthetic.make_all(cfg))
        step("momo_parse", lambda: momo.build(cfg))
    step("panel", lambda: panel.build(cfg))
    step("folds", lambda: folds.write(cfg))
    from .exposure import quality

    step("exposure_check", lambda: quality.run(cfg))
    from .models import dlnm

    step("dlnm_two_stage", lambda: (dlnm.run(cfg, stage="subgroups"), dlnm.run(cfg, stage="cv")))   # every age/sex group
    step("dlnm_sensitivity", lambda: dlnm.run(cfg, stage="sensitivity"))
    from .wu import design

    step("wu_daily_weekly", lambda: design.run(cfg))
    from .models import ml_runner

    step("ml_challengers", lambda: ml_runner.run(cfg))
    from .models import deep

    step("deep_nhits_tft", lambda: deep.run(cfg))
    from .forecast import pipeline

    step("forecast_perfect", lambda: pipeline.run(cfg, "perfect"))
    if real:
        step("forecast_ecmwf", lambda: pipeline.run(cfg, "ecmwf"))
    else:
        step("forecast_ensemble_synthetic", lambda: pipeline.run(cfg, "ecmwf"))
    step("forecast_evaluate", lambda: pipeline.evaluate(cfg))
    from .validation import runner

    step("validation", lambda: runner.run(cfg, "all"))
    from .projections import run as PR

    step("projections", lambda: PR.run(cfg, "all"))
    from .epi import run as EPI

    step("epi_health_system", lambda: EPI.run(cfg))
    from .basque import analysis

    step("basque", lambda: analysis.run(cfg))
    from .report import build

    step("report", lambda: build.run(cfg))
    rep = storage.report(cfg)
    ok = all(s[1] != "FAIL" for s in steps)
    lines = ["# SMOKE REPORT", "", f"mode: {'real data' if real else 'synthetic inputs'}; provinces {cfg.provinces()}; "
             f"years {cfg['years']['start']}–{cfg['years']['end']}", "", "| step | status | seconds | error |", "|---|---|---:|---|"]
    lines += [f"| {n} | {s} | {t:.1f} | {e[:200]} |" for n, s, t, e in steps]
    lines += ["", f"**{'ALL STEPS PASSED' if ok else 'SOME STEPS FAILED'}**", "", rep]
    atomic_write_text("\n".join(lines), cfg.path("outputs") / "SMOKE_REPORT.md")
    print("\n".join(lines[:len(steps) + 8]))
    return ok
