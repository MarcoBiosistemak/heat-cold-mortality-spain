"""Reduced ECMWF track (twice-weekly start dates, perturbed members only) and a bias correction over the
last N START DATES with known verification, which works for sparse start dates (a calendar-day window
needed daily starts)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from heatmort import config
from heatmort.forecast import ecmwf as E


def test_start_dates_twice_weekly_with_warmup():
    cfg = config.load()
    d = pd.DatetimeIndex(E.start_dates(cfg))
    assert set(d.weekday) == {0, 3} and set(d.year) == {2023, 2024, 2025, 2026}
    for y in (2023, 2024, 2025, 2026):
        dy = d[d.year == y]
        assert dy.min() >= pd.Timestamp(f"{y}-06-01") - pd.Timedelta(days=35) and dy.max() <= pd.Timestamp(f"{y}-09-30")
    assert 160 <= len(d) <= 200                            # ~45 per year instead of ~650 daily start dates
    assert list(cfg["sources"]["tigge"]["types"]) == ["pf"]


def test_bcN_sparse_dates_no_lookahead():
    origins = pd.DatetimeIndex([x for x in pd.date_range("2024-04-01", "2024-09-30") if x.weekday() in (0, 3)])
    lead = 5
    obs = pd.DataFrame({"prov": 1, "date": pd.date_range("2024-03-01", "2024-10-31"), "tmean": 20.0})
    err = np.where(origins < pd.Timestamp("2024-07-01"), 2.0, -1.0)       # the bias changes on 1 July
    ens = pd.DataFrame({"origin": origins, "member": 0, "prov": 1, "lead": lead,
                        "date": origins + pd.Timedelta(days=lead), "tmean": 20.0 + err})
    bc = E.bias_correct(ens, obs, "bc10").set_index("origin")["tmean"]
    late_june = origins[(origins >= "2024-05-15") & (origins < "2024-07-01")]
    assert np.allclose(bc.loc[late_june], 20.0)             # +2 bias removed with twice-weekly starts
    # no look-ahead: the first origin after the change still uses only earlier (known) errors -> over-corrects
    first_july = origins[origins >= "2024-07-01"][0]
    assert np.isclose(bc.loc[first_july], 20.0 - 1.0 - 2.0)
    assert np.allclose(bc.loc[origins[origins >= "2024-08-20"]], 20.0)    # adapted after 10 known start dates
    # the first start dates have < 3 known errors: left uncorrected
    assert np.isclose(bc.iloc[0], 22.0)
