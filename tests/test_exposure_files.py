"""Downloads split into several files. The CDS serves UTCI as one file per DAY; in earlier versions the files were
merged with compat='override', which kept the first day of each month only (found on real data: 96.7% of the
2014 UTCI hours empty). Now files with the same variables are concatenated along time, files with different
variables are merged, and a month with hours missing everywhere is not accepted."""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest

from heatmort.exposure import aggregate as A

LAT = np.array([43.0, 42.75, 42.5])
LON = np.array([-3.0, -2.75])


def _day(var: str, day: int, value: float, tname: str = "time"):
    import xarray as xr

    t = pd.date_range(f"2014-11-{day:02d}", periods=24, freq="h")
    return xr.Dataset({var: ((tname, "lat", "lon"), np.full((24, 3, 2), value, dtype="float32"))},
                      coords={tname: t, "lat": LAT, "lon": LON})


def test_time_split_files_are_concatenated(tmp_path):
    import xarray as xr

    paths = []
    for d in (3, 1, 2):                                   # out of order on purpose
        p = tmp_path / f"ECMWF_utci_201411{d:02d}_v1.1_con.nc"
        _day("utci", d, 280.0 + d).to_netcdf(p)
        paths.append(p)
    ds = A.open_grid(paths)
    v = ds["utci"].values
    assert ds.sizes["time"] == 72 and np.isfinite(v).all()
    assert pd.DatetimeIndex(ds["time"].values).is_monotonic_increasing
    assert np.allclose(v[:24], 281.0) and np.allclose(v[48:], 283.0)
    # the wrong behaviour, for the record: only the first file's values survive
    old = xr.merge([xr.open_dataset(p) for p in paths], compat="override", join="outer")["utci"].values
    assert np.isfinite(old).any(axis=(1, 2)).sum() == 24


def test_variable_split_files_are_merged(tmp_path):
    p1, p2 = tmp_path / "instant_t2m.nc", tmp_path / "instant_d2m.nc"
    _day("t2m", 1, 290.0, "valid_time").to_netcdf(p1)
    _day("d2m", 1, 280.0, "valid_time").to_netcdf(p2)
    ds = A.open_grid([p1, p2])
    assert {"t2m", "d2m"} <= set(ds.data_vars) and ds.sizes["time"] == 24
    assert np.isfinite(ds["t2m"].values).all() and np.isfinite(ds["d2m"].values).all()


def test_split_by_variable_and_time_together(tmp_path):
    paths = []
    for d in (1, 2):
        for var, val in (("t2m", 290.0), ("d2m", 280.0)):
            p = tmp_path / f"{var}_{d}.nc"
            _day(var, d, val + d).to_netcdf(p)
            paths.append(p)
    ds = A.open_grid(paths)
    assert ds.sizes["time"] == 48 and np.isfinite(ds["t2m"].values).all() and np.isfinite(ds["d2m"].values).all()


def test_missing_hours_and_units():
    t = pd.date_range("2014-11-01", periods=24, freq="h")
    df = pd.DataFrame({"time": np.repeat(t, 2), "prov": np.tile([48, 20], 24), "utci": 1.0})
    assert A.missing_hours(df, 2014, 11) == {"utci": 29 * 24}
    full = pd.date_range("2014-11-01", "2014-11-30 23:00", freq="h")
    df = pd.DataFrame({"time": full, "prov": 48, "utci": 1.0})
    df.loc[5, "utci"] = np.nan
    assert A.missing_hours(df, 2014, 11) == {"utci": 1}
    da = _day("utci", 1, 290.0)["utci"]
    da[:12] = np.nan
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Mean of empty slice")
        assert A.is_kelvin(da)
    da.attrs["units"] = "degC"
    assert not A.is_kelvin(da)


def test_utci_month_through_the_real_reader(tmp_cfg):
    """Synthetic UTCI written as the CDS does (zip of daily files, kelvin) -> process_month: every hour present."""
    from heatmort import synthetic

    synthetic.write_static(tmp_cfg)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Mean of empty slice")
        assert A.process_month(tmp_cfg, "utci", 2018, 2)
    part = pd.read_parquet(tmp_cfg.path("interim") / "_parts" / "utci" / "utci_201802.parquet")
    assert A.missing_hours(part, 2018, 2) == {"utci": 0}
    assert part["time"].nunique() == 28 * 24 and part["utci"].between(-60, 60).all()
    man = json.loads((tmp_cfg.path("interim") / "manifest_utci.json").read_text())
    assert "2018-02" in json.dumps(man)


def test_incomplete_month_is_not_accepted(tmp_cfg, monkeypatch):
    from heatmort import synthetic

    if not (tmp_cfg.path("interim") / "pop_points.parquet").exists():
        synthetic.write_static(tmp_cfg)
    real = A.fetch_chunk

    def first_day_only(cfg, source, year, month, box_name, box):
        return sorted(real(cfg, source, year, month, box_name, box))[:1]

    monkeypatch.setattr(A, "fetch_chunk", first_day_only)
    with pytest.raises(RuntimeError, match="NOT marked as done"):
        A.process_month(tmp_cfg, "utci", 2018, 3)
    from heatmort.utils import Manifest

    assert not Manifest(tmp_cfg.path("interim") / "manifest_utci.json").done("2018-03")


def test_only_complete_months_are_requested():
    from heatmort import config

    cfg = config.load()                                   # years 2015-2026, 45-day spin-up
    assert A.months_for(cfg, 2014, pd.Timestamp("2026-10-24")) == [11, 12]
    assert A.months_for(cfg, 2025, pd.Timestamp("2026-10-24")) == list(range(1, 13))
    assert A.months_for(cfg, 2026, pd.Timestamp("2026-10-24")) == list(range(1, 10))     # October is incomplete
    assert A.months_for(cfg, 2026, pd.Timestamp("2026-10-05")) == list(range(1, 9))      # September not yet 6 days old
    assert A.months_for(cfg, 2026, pd.Timestamp("2026-10-06")) == list(range(1, 10))


def test_partial_edge_day_is_not_a_gap(tmp_cfg):
    """The last local day of the downloads holds 1-2 UTC hours (30 Sep 22:00-23:00 UTC = 1 Oct in Spain): the
    exposure check must not call it a missing day (found on real data: tmean 99.64% present -> FAIL)."""
    from heatmort.exposure import quality

    interim = tmp_cfg.path("interim")
    days = pd.date_range("2026-09-01", "2026-10-01")
    d = pd.DataFrame([(p, t) for p in (48, 41) for t in days], columns=["prov", "date"])
    d["n_hours"] = np.where(d["date"] == days[-1], 2, 24)
    for c in quality.DAILY_COLS:
        d[c] = np.where(d["n_hours"] < 20, np.nan, 1.0)
    d.to_parquet(interim / "exposures_2026.parquet")
    _, daily = quality.completeness(tmp_cfg)
    assert daily.set_index("column").loc["tmean", "present"] == 1.0
    d.loc[5, "tmean"] = np.nan                            # a real gap is still seen
    d.to_parquet(interim / "exposures_2026.parquet")
    _, daily = quality.completeness(tmp_cfg)
    assert daily.set_index("column").loc["tmean", "present"] < 1.0
