"""ETRS89 / LAEA Europe (EPSG:3035) <-> geographic coordinates, ellipsoidal formulas (Snyder 1987, pp. 187-190;
IOGP Guidance Note 7-2, method 9820). Used to place the Eurostat Census 2021 1-km grid cells (GRD_ID
'CRS3035RES1000mN<northing>E<easting>', lower-left corner) without a pyproj dependency.
Accuracy: series inversion + Newton refinement, < 1e-9 degrees (sub-millimetre) over Europe and the Canaries.
"""
from __future__ import annotations

import re

import numpy as np

A = 6378137.0
F = 1 / 298.257222101            # GRS80
E2 = 2 * F - F * F
E = np.sqrt(E2)
LAT0, LON0 = np.radians(52.0), np.radians(10.0)
FE, FN = 4321000.0, 3210000.0


def _q(phi):
    s = np.sin(phi)
    return (1 - E2) * (s / (1 - E2 * s * s) - (1 / (2 * E)) * np.log((1 - E * s) / (1 + E * s)))


QP = _q(np.pi / 2)
RQ = A * np.sqrt(QP / 2)
BETA0 = np.arcsin(_q(LAT0) / QP)
D = A * np.cos(LAT0) / (np.sqrt(1 - E2 * np.sin(LAT0) ** 2) * RQ * np.cos(BETA0))


def forward(lon_deg, lat_deg):
    """(lon, lat) degrees -> (easting, northing) metres in EPSG:3035."""
    lam = np.radians(np.asarray(lon_deg, float))
    phi = np.radians(np.asarray(lat_deg, float))
    beta = np.arcsin(np.clip(_q(phi) / QP, -1, 1))
    dl = lam - LON0
    B = RQ * np.sqrt(2 / (1 + np.sin(BETA0) * np.sin(beta) + np.cos(BETA0) * np.cos(beta) * np.cos(dl)))
    x = FE + B * D * np.cos(beta) * np.sin(dl)
    y = FN + (B / D) * (np.cos(BETA0) * np.sin(beta) - np.sin(BETA0) * np.cos(beta) * np.cos(dl))
    return x, y


def inverse(x, y):
    """(easting, northing) metres in EPSG:3035 -> (lon, lat) degrees."""
    dx = (np.asarray(x, float) - FE) / D
    dy = D * (np.asarray(y, float) - FN)
    rho = np.hypot(dx, dy)
    rho = np.where(rho == 0, 1e-12, rho)
    C = 2 * np.arcsin(np.clip(rho / (2 * RQ), -1, 1))
    beta = np.arcsin(np.clip(np.cos(C) * np.sin(BETA0) + dy * np.sin(C) * np.cos(BETA0) / rho, -1, 1))
    lam = LON0 + np.arctan2(dx * D * np.sin(C), D * rho * np.cos(BETA0) * np.cos(C) - D * dy * np.sin(BETA0) * np.sin(C))
    e4, e6 = E2 * E2, E2 * E2 * E2
    phi = (beta + (E2 / 3 + 31 * e4 / 180 + 517 * e6 / 5040) * np.sin(2 * beta)
           + (23 * e4 / 360 + 251 * e6 / 3780) * np.sin(4 * beta) + (761 * e6 / 45360) * np.sin(6 * beta))
    q = QP * np.sin(beta)
    for _ in range(3):           # Newton refinement of q(phi) = q (Snyder eq. 3-16): machine precision
        s = np.sin(phi)
        phi = phi + (1 - E2 * s * s) ** 2 / (2 * np.cos(phi)) * (
            q / (1 - E2) - s / (1 - E2 * s * s) + (1 / (2 * E)) * np.log((1 - E * s) / (1 + E * s)))
    return np.degrees(lam), np.degrees(phi)


_GRD = re.compile(r"RES(\d+)m?N(\d+)E(\d+)")


def parse_grd_id(ids) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """GRD_ID strings -> (cell-centre lon, cell-centre lat, resolution m). Unparseable ids give NaN."""
    import pandas as pd

    s = pd.Series(ids, dtype="string")
    m = s.str.extract(_GRD)
    res = pd.to_numeric(m[0], errors="coerce").to_numpy(float)
    n = pd.to_numeric(m[1], errors="coerce").to_numpy(float)
    e = pd.to_numeric(m[2], errors="coerce").to_numpy(float)
    lon, lat = inverse(e + res / 2, n + res / 2)
    return lon, lat, res
