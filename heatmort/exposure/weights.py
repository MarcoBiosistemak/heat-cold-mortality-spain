"""Population-weighted province means on any regular lat/lon grid.

1-km populated cells (Eurostat Census 2021 grid, GHSL where needed; already assigned to their INE province by
point-in-polygon) are mapped to the nearest cell of the target grid; W[p, c] = population of province p living
in grid cell c. A province mean is sum_c W[p,c] x_c / sum_c W[p,c] over cells with valid data (NaNs, e.g. sea
cells in ERA5-Land, are dropped and the remaining weights renormalised; the covered population share is
reported). kind="pop" weights by all residents, kind="pop65" by residents aged 65+ (exposure of the age group
that carries most of the heat burden; used for the 65+ subgroups).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp


@dataclass
class GridWeights:
    lat: np.ndarray          # 1-D grid latitudes (as in the file)
    lon: np.ndarray          # 1-D grid longitudes (as in the file, -180..180)
    provs: np.ndarray        # INE codes, row order of W
    W: sp.csr_matrix         # (n_prov, n_lat*n_lon) population weights
    pop_total: np.ndarray    # total province population in the GHSL grid (for coverage)

    def mean(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """X: (n_time, n_lat, n_lon) -> (n_time, n_prov) weighted means and (n_prov,) valid-population share
        of the first time step."""
        nt = X.shape[0]
        flat = X.reshape(nt, -1)
        valid = np.isfinite(flat)
        num = (self.W @ np.where(valid, flat, 0.0).T).T
        den = (self.W @ valid.T.astype(float)).T
        with np.errstate(invalid="ignore", divide="ignore"):
            out = num / den
        cover = den[0] / np.maximum(self.pop_total, 1e-12)
        return out, cover


def _nearest_index(grid: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Index of the nearest grid coordinate; -1 when x lies more than half a step outside the grid."""
    asc = grid[0] <= grid[-1]
    g = grid if asc else grid[::-1]
    step = np.abs(np.median(np.diff(g))) if len(g) > 1 else 1.0
    i = np.clip(np.searchsorted(g, x), 1, len(g) - 1)
    left, right = g[i - 1], g[i]
    idx = np.where(np.abs(x - left) <= np.abs(x - right), i - 1, i)
    outside = (x < g[0] - step / 2) | (x > g[-1] + step / 2)
    idx = np.where(outside, -1, idx)
    if not asc:
        idx = np.where(idx >= 0, len(g) - 1 - idx, -1)
    return idx


def build(pop_points: pd.DataFrame, lat: np.ndarray, lon: np.ndarray, provs: list[int] | None = None,
          col: str = "pop") -> GridWeights:
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    lon = np.where(lon > 180, lon - 360, lon)
    provs = np.array(sorted(pop_points["prov"].unique()) if provs is None else sorted(provs))
    pp = pop_points[pop_points["prov"].isin(provs)]
    if len(lon) > 1 and not np.all(np.diff(lon) > 0):
        raise ValueError("grid longitudes must be ascending in -180..180 (sort the dataset by longitude first)")
    il = _nearest_index(lat, pp["lat"].values)
    jl = _nearest_index(lon, pp["lon"].values)
    ok = (il >= 0) & (jl >= 0)
    rowmap = {p: k for k, p in enumerate(provs)}
    rows = pp["prov"].map(rowmap).values[ok]
    cols = il[ok] * len(lon) + jl[ok]
    vals = pp[col].fillna(0).values if col in pp else pp["pop"].values
    W = sp.csr_matrix((vals[ok], (rows, cols)), shape=(len(provs), len(lat) * len(lon)))
    W.sum_duplicates()
    tot = pd.Series(vals, index=pp.index).groupby(pp["prov"]).sum().reindex(provs).fillna(0).values
    return GridWeights(lat=lat, lon=lon, provs=provs, W=W, pop_total=tot)


def grid_signature(lat, lon) -> str:
    h = hashlib.sha1()
    h.update(np.round(np.asarray(lat, float), 4).tobytes())
    h.update(np.round(np.asarray(lon, float), 4).tobytes())
    return h.hexdigest()[:10]


def cached(cfg, name: str, lat, lon, kind: str = "pop") -> GridWeights:
    """Weights for a grid, cached in interim/weights_<name>[_pop65]_<sig>.npz (one file per grid and kind)."""
    sig = grid_signature(lat, lon)
    tag = "" if kind == "pop" else f"_{kind}"
    f = Path(cfg.path("interim")) / f"weights_{name}{tag}_{sig}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=False)
        W = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
        return GridWeights(z["lat"], z["lon"], z["provs"], W, z["pop_total"])
    pop = pd.read_parquet(Path(cfg.path("interim")) / "pop_points.parquet")
    pop = pop[pop["prov"].isin(cfg.provinces())]
    if kind != "pop" and kind not in pop:
        raise KeyError(f"pop_points.parquet has no column {kind!r}: rebuild it (heatmort download static)")
    gw = build(pop, lat, lon, col=kind)
    np.savez(f, data=gw.W.data, indices=gw.W.indices, indptr=gw.W.indptr, shape=np.array(gw.W.shape),
             lat=gw.lat, lon=gw.lon, provs=gw.provs, pop_total=gw.pop_total)
    return gw
