"""Thermal indices and solar times (vectorised numpy, no extra dependencies)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def vapour_pressure_hpa(td_k):
    """Vapour pressure (hPa) from dew point in kelvin — Wu et al. Eq. (2) (Masterton & Richardson)."""
    td_k = np.asarray(td_k, dtype=float)
    return 6.11 * np.exp(5417.7530 * ((1.0 / 273.16) - (1.0 / td_k)))


def humidex(ta_c, td_k):
    """Humidex = Ta + 5/9 (e − 10), Ta in °C, e in hPa from the dew point (Wu et al. Eq. 1)."""
    return np.asarray(ta_c, dtype=float) + (5.0 / 9.0) * (vapour_pressure_hpa(td_k) - 10.0)


def rel_humidity(ta_c, td_c):
    """Relative humidity (%) with the Magnus formula (WMO coefficients)."""
    ta_c, td_c = np.asarray(ta_c, dtype=float), np.asarray(td_c, dtype=float)
    es = lambda t: 6.112 * np.exp(17.62 * t / (243.12 + t))  # noqa: E731
    return np.clip(100.0 * es(td_c) / es(ta_c), 0, 100)


def wind_speed(u, v):
    return np.hypot(np.asarray(u, dtype=float), np.asarray(v, dtype=float))


def wind_from_direction(u, v):
    """Meteorological direction the wind blows FROM (degrees, 0 = north, 90 = east)."""
    return (270.0 - np.degrees(np.arctan2(np.asarray(v, dtype=float), np.asarray(u, dtype=float)))) % 360.0


def sun_times_utc(dates, lat: float, lon: float) -> tuple[np.ndarray, np.ndarray]:
    """Sunrise and sunset (UTC, as numpy datetime64[s]) for each date — NOAA solar calculator algorithm
    (official sunrise: zenith 90.833°). Accurate to about a minute at Spanish latitudes."""
    d = pd.to_datetime(pd.Index(dates)).normalize()
    days = (d.values.astype("datetime64[s]").astype(np.int64) / 86400.0)
    jd = 2440587.5 + days + 0.5                       # Julian day at 12:00 UTC
    jc = (jd - 2451545.0) / 36525.0
    rad, deg = np.radians, np.degrees
    L = (280.46646 + jc * (36000.76983 + jc * 0.0003032)) % 360
    M = 357.52911 + jc * (35999.05029 - 0.0001537 * jc)
    e = 0.016708634 - jc * (0.000042037 + 0.0000001267 * jc)
    C = (np.sin(rad(M)) * (1.914602 - jc * (0.004817 + 0.000014 * jc)) + np.sin(rad(2 * M)) * (0.019993 - 0.000101 * jc)
         + np.sin(rad(3 * M)) * 0.000289)
    true_long = L + C
    omega = 125.04 - 1934.136 * jc
    app_long = true_long - 0.00569 - 0.00478 * np.sin(rad(omega))
    obliq0 = 23 + (26 + ((21.448 - jc * (46.815 + jc * (0.00059 - jc * 0.001813)))) / 60) / 60
    obliq = obliq0 + 0.00256 * np.cos(rad(omega))
    decl = deg(np.arcsin(np.sin(rad(obliq)) * np.sin(rad(app_long))))
    y = np.tan(rad(obliq / 2)) ** 2
    eq_time = 4 * deg(y * np.sin(2 * rad(L)) - 2 * e * np.sin(rad(M)) + 4 * e * y * np.sin(rad(M)) * np.cos(2 * rad(L))
                      - 0.5 * y * y * np.sin(4 * rad(L)) - 1.25 * e * e * np.sin(2 * rad(M)))
    cos_ha = np.cos(rad(90.833)) / (np.cos(rad(lat)) * np.cos(rad(decl))) - np.tan(rad(lat)) * np.tan(rad(decl))
    ha = deg(np.arccos(np.clip(cos_ha, -1, 1)))
    noon_min = 720 - 4 * lon - eq_time
    base = d.values.astype("datetime64[s]")
    rise = base + ((noon_min - 4 * ha) * 60).round().astype("timedelta64[s]")
    sset = base + ((noon_min + 4 * ha) * 60).round().astype("timedelta64[s]")
    return rise, sset


def doy_climatology(values: pd.Series, dates: pd.Series, df: int = 6) -> np.ndarray:
    """Smooth day-of-year climatology (harmonic regression with df/2 harmonics), as in Janoš et al.'s anomalies."""
    t = pd.to_datetime(dates).dt.dayofyear.values / 365.25 * 2 * np.pi
    X = [np.ones_like(t)]
    for k in range(1, df // 2 + 1):
        X += [np.sin(k * t), np.cos(k * t)]
    X = np.column_stack(X)
    ok = np.isfinite(values.values)
    beta, *_ = np.linalg.lstsq(X[ok], values.values[ok], rcond=None)
    return X @ beta
