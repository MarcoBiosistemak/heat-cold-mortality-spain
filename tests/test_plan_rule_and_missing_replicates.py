"""Corrections after the fourth round of reviews."""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_budget_keeps_seasons_where_an_extra_rule_is_missing():
    from heatmort.forecast import fboot as FB

    rows = []
    for p in (1, 20, 48):
        for s in (2023, 2024):
            for m in ("dlnm_fc", "gbm_direct", "clim", "rule_official") + (("rule_alert",) if p == 48 else ()):
                rows.append({"source": "tigge", "budget": "official_matched", "model": m, "prov": p, "season": s, "k": 4, "k_selected": 4,
                             "excess_selected": 10.0, "excess_best_possible": 30.0})
    r = FB.budget_boot(pd.DataFrame(rows), "tigge", 20, np.random.default_rng(0), {1, 20, 48})
    es = r[r["unit"] == "Spain"]
    assert (es["n_clusters"] == 6).all() and (es["alert_days"] == 24).all()


def test_official_files_match_and_add_up():
    rd = lambda f, **k: pd.read_csv(ROOT / "inputs" / f, sep=";", decimal=",", comment="#", **k)
    a, b, c = rd("official_annex_2026_percentiles.csv"), rd("official_annex_previous.csv"), rd("official_alerts_2025.csv")
    assert len(a) == len(b) == len(c) == 182
    assert c[["n1", "n2", "n3"]].sum().tolist() == [3228, 1080, 870]          # totals printed by the Ministry
    assert a["pct"].between(50, 100).all()


