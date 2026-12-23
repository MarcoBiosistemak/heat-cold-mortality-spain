import numpy as np
import pandas as pd
import pytest

from heatmort.exposure import meteo, weights


def test_humidex_known_value():
    # Ta=30 °C, Td=20 °C -> e≈23.4 hPa, humidex≈37.4
    h = meteo.humidex(30.0, 293.15)
    assert h == pytest.approx(37.4, abs=0.3)


def test_sun_times_madrid_solstice():
    r, s = meteo.sun_times_utc(pd.to_datetime(["2024-06-21"]), 40.4168, -3.7038)
    r = pd.Timestamp(r[0]); s = pd.Timestamp(s[0])
    assert abs((r - pd.Timestamp("2024-06-21 04:44")).total_seconds()) < 180     # 06:44 CEST
    assert abs((s - pd.Timestamp("2024-06-21 19:48")).total_seconds()) < 180     # 21:48 CEST


def test_wind_direction():
    assert meteo.wind_from_direction(0.0, 5.0) == pytest.approx(180.0)   # blowing north = from the south
    assert meteo.wind_from_direction(-5.0, 0.0) == pytest.approx(90.0)


def test_population_weights_and_nan_renormalisation():
    lat = np.array([41.0, 40.9, 40.8])
    lon = np.array([-3.0, -2.9])
    pop = pd.DataFrame({"lat": [41.0, 40.8, 40.8], "lon": [-3.0, -2.9, -2.9], "pop": [100.0, 300.0, 100.0], "prov": [28, 28, 19]})
    gw = weights.build(pop, lat, lon)
    X = np.zeros((1, 3, 2))
    X[0, 0, 0], X[0, 2, 1] = 10.0, 20.0
    m, cov = gw.mean(X)
    i28 = list(gw.provs).index(28)
    assert m[0, i28] == pytest.approx((100 * 10 + 300 * 20) / 400)
    X[0, 2, 1] = np.nan
    m, cov = gw.mean(X)
    assert m[0, i28] == pytest.approx(10.0) and cov[i28] == pytest.approx(0.25)


def test_local_day_and_day_night(quick_cfg):
    e = pd.read_parquet(quick_cfg.path("interim") / "exposures_2018.parquet")
    assert e.groupby("prov")["date"].nunique().eq(365).all()
    assert (e["tmax"] >= e["tmean"]).all() and (e["tmin"] <= e["tmean"]).all()
    summer = e[e["date"].dt.month == 7]
    assert (summer["tday"] > summer["tnight"]).mean() > 0.95
    assert {"utci_mean", "o3_mda8", "pm25", "humidex_day", "humidex_night", "wdir_mean", "dT3_min"} <= set(e.columns)
