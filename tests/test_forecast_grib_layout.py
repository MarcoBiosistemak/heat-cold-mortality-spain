"""Every TIGGE task failed on Hyperion with "the new name 'time' conflicts". cfgrib opens a forecast with
``time`` = start and ``valid_time`` = time + step (a coordinate along ``step``); open_grid renamed valid_time onto the
existing time. Here the cfgrib layouts (perturbed members with a ``number`` axis, control with a scalar ``number``)
are written to files and read through open_grid + extract, as download_tigge does."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from heatmort.exposure import aggregate as A
from heatmort.exposure import weights
from heatmort.forecast import ecmwf as E

INIT = pd.Timestamp("2024-07-01")
STEPS = pd.to_timedelta(np.arange(6, 73, 6), unit="h")
LAT, LON = np.array([43.5, 43.0, 42.5]), np.array([-3.5, -3.0, -2.5])
VALUES = {"t2m": 295.0, "d2m": 285.0, "mx2t6": 298.0, "mn2t6": 290.0, "u10": 1.0, "v10": 2.0}


def _cfgrib_like(kind: str) -> xr.Dataset:
    dims, shape = ("step", "latitude", "longitude"), (len(STEPS), 3, 3)
    coords = {"time": INIT, "step": STEPS, "latitude": LAT, "longitude": LON, "surface": 0.0}
    if kind == "pf":
        dims, shape = ("number",) + dims, (2,) + shape
        coords["number"] = [1, 2]
    else:
        coords["number"] = 0
    ds = xr.Dataset({k: (dims, np.full(shape, v, "float32")) for k, v in VALUES.items()}, coords=coords)
    return ds.assign_coords(valid_time=ds["time"] + ds["step"])


def test_old_rename_conflicts():
    with pytest.raises(ValueError, match="conflicts"):
        _cfgrib_like("pf").rename({"valid_time": "time"})


@pytest.mark.parametrize("kind,members", [("pf", {1, 2}), ("cf", {0})])
def test_forecast_file_through_open_grid_and_extract(tmp_path, kind, members):
    path = tmp_path / f"tigge_2024-07-01_{kind}.nc"
    _cfgrib_like(kind).to_netcdf(path, encoding={"step": {"units": "hours", "dtype": "float64"}})
    ds = A.open_grid(path)
    assert {"lat", "lon", "step"} <= set(ds.dims) and "time" in ds.coords and "valid_time" in ds.coords
    pop = pd.DataFrame({"lat": [43.2, 43.0], "lon": [-2.9, -3.0], "pop": [1000.0, 500.0], "prov": [48, 48]})
    gw = weights.build(pop, ds["lat"].values, ds["lon"].values)
    out = E.extract(ds, gw, INIT, member_offset=0)
    assert set(out["member"]) == members and set(out["lead"]) == {1, 2}      # lead 3 has < 3 samples
    assert np.allclose(out["tmean"], 295.0 - 273.15) and np.allclose(out["tmax"], 298.0 - 273.15)
    assert np.allclose(out["tmin"], 290.0 - 273.15) and np.allclose(out["ws_mean"], np.hypot(1.0, 2.0))


def test_reanalysis_names_unchanged():
    t = pd.date_range("2024-07-01", periods=3, freq="h")
    era = xr.Dataset({"t2m": (("valid_time", "latitude", "longitude"), np.zeros((3, 3, 3)))},
                     coords={"valid_time": t, "latitude": LAT, "longitude": LON})
    assert set(A.standard_names(era).dims) == {"time", "lat", "lon"}
    both = era.assign_coords(time=pd.Timestamp("2024-06-30"))                 # a start time next to the valid axis
    s = A.standard_names(both)
    assert "init_time" in s.coords and list(s["time"].values) == list(t.values)
    utci = xr.Dataset({"utci": (("time", "lat", "lon"), np.zeros((3, 3, 3)))}, coords={"time": t, "lat": LAT, "lon": LON})
    assert A.standard_names(utci).equals(utci)
