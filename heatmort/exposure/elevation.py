"""Elevation mismatch between where people live and the meteorological grid cells their exposure comes from.

ERA5-Land (0.1°, ~9 km) gives one temperature per cell, representative of the cell's mean orography. People
cluster in valleys and on coasts, so the residents of a cell often live lower (warmer) than its mean
elevation. With the ETOPO 2022 30" (~1 km) surface elevation we compute, per province and weighting
(all residents / 65+):

    z_pop  = population-weighted elevation of the 1-km cells where people live
    z_grid = population-weighted mean elevation of the ERA5-Land cells they are assigned to
    dz     = z_pop - z_grid           dT = -gamma * dz   (gamma = 6.5 K/km by default)

dT is constant in time, so it shifts absolute temperatures and the MMT in °C but leaves relative risks by
temperature percentile unchanged; it matters for pooled models on absolute temperature and for comparing
thresholds across provinces. Reported by `heatmort exposure-check`; applied only with
exposure.lapse_rate.apply=true (sensitivity run).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..utils import atomic_write_parquet, get_logger, http_download, remove_path
from .weights import _nearest_index

log = get_logger("elevation")
BOX = (27.2, 44.2, -18.7, 4.9)        # S, N, W, E (Spain incl. the Canaries, with a margin)


def synthetic_dem(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    return (300 + 500 * (np.sin(3 * LA) * np.cos(2 * LO)) ** 2 + 150 * np.sin(40 * LA) * np.cos(40 * LO)).astype("float32")


def download_dem(cfg) -> Path | None:
    """ETOPO 2022 30" surface elevation subset for Spain -> interim/dem_spain.npz (lat, lon ascending; z metres)."""
    out = cfg.path("interim") / "dem_spain.npz"
    if out.exists():
        return out
    s, n, w, e = BOX
    if cfg.synthetic:
        lat = np.arange(s, n, 1 / 120) + 1 / 240
        lon = np.arange(w, e, 1 / 120) + 1 / 240
        np.savez_compressed(out, lat=lat, lon=lon, z=synthetic_dem(lat, lon))
        return out
    import xarray as xr

    base = cfg["sources"]["dem"]["erddap"]
    pieces = []
    # ERDDAP longitudes are 0..360: the Atlantic part and the Mediterranean part are two requests
    for k, (l0, l1) in enumerate(((w % 360, 359.99583), (0.00417, e))):
        tmp = cfg.path("raw") / f"etopo_{k}.nc"
        from urllib.parse import quote

        url = f"{base}?" + quote(f"z[({s}):1:({n})][({l0}):1:({l1})]", safe="")
        try:
            http_download(url, tmp, min_bytes=100_000)
        except Exception as ex:  # noqa: BLE001
            log.warning("DEM download failed (%s): the lapse-rate diagnostic is skipped", ex)
            return None
        with xr.open_dataset(tmp) as ds:
            la = ds["latitude"].values
            lo = ds["longitude"].values
            lo = np.where(lo > 180, lo - 360, lo)
            pieces.append((la, lo, ds["z"].values.astype("float32")))
        remove_path(tmp)
    la = pieces[0][0]
    lon = np.concatenate([p[1] for p in pieces])
    z = np.concatenate([p[2] for p in pieces], axis=1)
    o = np.argsort(lon)
    oa = np.argsort(la)
    np.savez_compressed(out, lat=la[oa], lon=lon[o], z=z[np.ix_(oa, o)])
    return out


def load_dem(cfg) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    f = cfg.path("interim") / "dem_spain.npz"
    if not f.exists():
        return None
    z = np.load(f)
    return z["lat"], z["lon"], z["z"]


def sample(dem, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    dl, dn, dz = dem
    i = _nearest_index(dl, lat)
    j = _nearest_index(dn, lon)
    ok = (i >= 0) & (j >= 0)
    out = np.full(len(lat), np.nan)
    out[ok] = dz[i[ok], j[ok]]
    return np.maximum(out, 0.0)            # sea level for bathymetry at coastal points


def grid_cell_elevation(dem, glat: np.ndarray, glon: np.ndarray) -> np.ndarray:
    """Mean land elevation (z >= 0, sea counted as 0) of the DEM pixels nearest to each grid cell."""
    dl, dn, dz = dem
    i = _nearest_index(np.asarray(glat, float), dl)
    j = _nearest_index(np.asarray(glon, float), dn)
    ok_i, ok_j = i >= 0, j >= 0
    sub = np.maximum(dz[np.ix_(ok_i, ok_j)], 0.0).astype("float64")
    ii, jj = i[ok_i], j[ok_j]
    flat = ii[:, None] * len(glon) + jj[None, :]
    s = np.bincount(flat.ravel(), weights=sub.ravel(), minlength=len(glat) * len(glon))
    c = np.bincount(flat.ravel(), minlength=len(glat) * len(glon))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (s / c).reshape(len(glat), len(glon))


def offsets(cfg) -> pd.DataFrame | None:
    """Per province, source grid and weighting: z_pop, z_grid, dz and dT -> interim/elevation_offsets.parquet."""
    dem = load_dem(cfg)
    if dem is None:
        return None
    interim = Path(cfg.path("interim"))
    pts = pd.read_parquet(interim / "pop_points.parquet")
    pts = pts[pts["prov"].isin(cfg.provinces())].reset_index(drop=True)
    pts["z"] = sample(dem, pts["lat"].to_numpy(), pts["lon"].to_numpy())
    gamma = float(cfg.get_path("exposure.lapse_rate.gamma_k_per_km", 6.5)) / 1000.0
    rows = []
    for source in ("era5land", "era5"):
        for f in sorted(interim.glob(f"weights_{source}_*.npz")):
            if "_pop65_" in f.name:
                continue
            g = np.load(f)
            glat, glon = g["lat"], g["lon"]
            zc = grid_cell_elevation(dem, glat, glon)
            i = _nearest_index(glat, pts["lat"].to_numpy())
            j = _nearest_index(glon, pts["lon"].to_numpy())
            ok = (i >= 0) & (j >= 0)
            zcell = np.full(len(pts), np.nan)
            zcell[ok] = zc[i[ok], j[ok]]
            d = pts.assign(zcell=zcell)[ok & np.isfinite(zcell)]
            for kind in ("pop", "pop65"):
                if kind not in d:
                    continue
                w = d[kind].to_numpy(float)
                for p, idx in d.groupby("prov").indices.items():
                    ww = w[idx]
                    if ww.sum() <= 0:
                        continue
                    zp = float(np.average(d["z"].to_numpy()[idx], weights=ww))
                    zg = float(np.average(d["zcell"].to_numpy()[idx], weights=ww))
                    rows.append({"prov": int(p), "source": source, "grid": f.stem, "kind": kind, "z_pop": zp,
                                 "z_grid": zg, "dz": zp - zg, "dT": -gamma * (zp - zg)})
    if not rows:
        return None
    df = pd.DataFrame(rows)
    # a province can sit in two boxes (border): keep the grid holding most of its population (first is fine)
    df = df.drop_duplicates(["prov", "source", "kind"], keep="first").reset_index(drop=True)
    atomic_write_parquet(df, interim / "elevation_offsets.parquet")
    return df
