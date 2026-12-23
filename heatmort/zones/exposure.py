"""Zone-level daily temperatures: population-weighted means over each Meteoalerta zone, from the hourly
ERA5-Land files kept on disk (storage.keep_raw_sources includes era5land) — the same fields, grid, weights (1-km
census residents) and local-day rules as the province series, only the spatial units change.

Outputs:
  interim/zones/zone_daily_<year>.parquet  zone_code, prov, date, tmean, tmax, tmin, n_hours (one per array task)
  outputs/zones/zone_daily.parquet         all years (consolidate)
  outputs/zones/zone_downscale.parquet     per zone: Tmax_zone = a + b * Tmax_province (+ residual SD), fitted on the
                                           training years; used to turn province ensemble forecasts into zone forecasts
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .. import provinces as P
from ..exposure import aggregate as AG
from ..exposure import weights as W
from ..utils import atomic_write_parquet, get_logger
from . import meteoalerta as MA

log = get_logger("zones.exposure")


def out_dir(cfg) -> Path:
    d = Path(cfg.path("outputs")) / "zones"
    d.mkdir(parents=True, exist_ok=True)
    return d


def raw_files(cfg, source: str, year: int, month: int) -> list[Path]:
    d = Path(cfg.path("raw")) / source
    return sorted(p for p in d.glob(f"{source}_*_{year}{month:02d}*") if p.suffix in (".nc", ".grib", ".zip") or p.is_dir())


def zone_weights(cfg, pts: pd.DataFrame, lat, lon, tag: str) -> W.GridWeights:
    sig = W.grid_signature(lat, lon)
    f = MA.zdir(cfg) / f"weights_{tag}_{sig}.npz"
    if f.exists():
        import scipy.sparse as sp

        z = np.load(f, allow_pickle=False)
        Wm = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
        return W.GridWeights(z["lat"], z["lon"], z["provs"], Wm, z["pop_total"])
    gw = W.build(pts.rename(columns={"prov": "_prov", "zone_code": "prov"}), lat, lon)
    np.savez(f, data=gw.W.data, indices=gw.W.indices, indptr=gw.W.indptr, shape=np.array(gw.W.shape),
             lat=gw.lat, lon=gw.lon, provs=gw.provs, pop_total=gw.pop_total)
    return gw


def hourly_zone_month(cfg, source: str, year: int, month: int, pts: pd.DataFrame) -> pd.DataFrame | None:
    paths = raw_files(cfg, source, year, month)
    if not paths:
        return None
    frames = []
    for path in paths:
        files = list(path.glob("*.nc")) if path.is_dir() else [path]
        ds = AG.open_grid(files)
        gw = zone_weights(cfg, pts, ds["lat"].values, ds["lon"].values, f"{source}_{path.stem.split('_')[1]}")
        times = AG._times_utc(ds)
        vn = AG._find_var(ds, "t2m", "2m_temperature")
        out = []
        for s in range(0, len(times), 168):
            x = ds[vn].isel(time=slice(s, s + 168)).values.astype("float64") - 273.15
            m, cov = gw.mean(x)
            nt = m.shape[0]
            out.append(pd.DataFrame({"time": np.repeat(times[s:s + nt].values, len(gw.provs)),
                                     "zone_code": np.tile(gw.provs, nt), "ta": m.reshape(-1).astype("float32")}))
        ds.close()
        d = pd.concat(out, ignore_index=True)
        cov_ok = gw.pop_total > 0
        frames.append(d[d["zone_code"].isin(gw.provs[cov_ok])])
    d = pd.concat(frames, ignore_index=True)
    return d.groupby(["time", "zone_code"], as_index=False)["ta"].mean()


def daily_year(cfg, year: int) -> Path:
    """Zone daily tmean/tmax/tmin for one year (local civil days of the zone's province)."""
    dest = MA.zdir(cfg) / f"zone_daily_{year}.parquet"
    if cfg.synthetic:
        return _synthetic_year(cfg, year, dest)
    pts = MA.build_zone_points(cfg)
    z2p = pts.drop_duplicates("zone_code").set_index("zone_code")["prov"]
    fb_provs = {51, 52}       # Ceuta, Melilla: ERA5 (as the province series)
    parts = []
    months = [(year - 1, 12)] + [(year, m) for m in range(1, 13)] + [(year + 1, 1)]
    for y, m in months:
        for source in ("era5land", "era5"):
            p_sub = pts[pts["prov"].isin(fb_provs)] if source == "era5" else pts[~pts["prov"].isin(fb_provs)]
            if not len(p_sub):
                continue
            h = hourly_zone_month(cfg, source, y, m, p_sub)
            if h is not None:
                parts.append(h)
            elif source == "era5land" and y == year:
                log.warning("no raw %s file for %d-%02d (storage.keep_raw_sources must include it)", source, y, m)
    if not parts:
        raise FileNotFoundError(f"no raw ERA5-Land files for {year} under {cfg.path('raw')}/era5land")
    h = pd.concat(parts, ignore_index=True)
    h["prov"] = h["zone_code"].map(z2p)
    tz = P.table().set_index("ine_code")["tz"]
    out = []
    for z, g in h.groupby(h["prov"].map(tz)):
        lt = pd.DatetimeIndex(g["time"]).tz_localize("UTC").tz_convert(z)
        g = g.assign(date=lt.tz_localize(None).normalize())
        out.append(g.groupby(["zone_code", "prov", "date"]).agg(tmean=("ta", "mean"), tmax=("ta", "max"), tmin=("ta", "min"),
                                                                n_hours=("ta", "count")).reset_index())
    d = pd.concat(out, ignore_index=True)
    d = d[d["date"].dt.year == year]
    min_h = int(cfg.get_path("exposure.min_hours_per_day", 20))
    d.loc[d["n_hours"] < min_h, ["tmean", "tmax", "tmin"]] = np.nan
    atomic_write_parquet(d.sort_values(["zone_code", "date"]), dest)
    return dest


def _synthetic_year(cfg, year: int, dest: Path) -> Path:
    """Test-only: zone series = province series + a fixed zone offset (coast cooler, interior warmer)."""
    zt = MA.zone_table(cfg)
    f = Path(cfg.path("interim")) / f"exposures_{year}.parquet"
    if not f.exists():
        return dest
    e = pd.read_parquet(f, columns=["prov", "date", "tmean", "tmax", "tmin"])
    rows = []
    for r in zt.itertuples():
        g = e[e["prov"] == r.prov].copy()
        off = -1.5 if str(r.zone_code).endswith("01") else 1.0
        g["tmax"] += off
        g["tmean"] += 0.6 * off
        g["tmin"] += 0.3 * off
        g["zone_code"] = int(r.zone_code)
        g["n_hours"] = 24
        rows.append(g)
    atomic_write_parquet(pd.concat(rows, ignore_index=True), dest)
    return dest


def consolidate(cfg) -> pd.DataFrame:
    files = sorted(MA.zdir(cfg).glob("zone_daily_*.parquet"))
    if not files:
        raise FileNotFoundError("no interim/zones/zone_daily_<year>.parquet: run `heatmort extend --part zones-exposure`")
    d = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True).drop_duplicates(["zone_code", "date"])
    atomic_write_parquet(d, out_dir(cfg) / "zone_daily.parquet")
    atomic_write_parquet(downscale_table(cfg, d), out_dir(cfg) / "zone_downscale.parquet")
    return d


def downscale_table(cfg, zd: pd.DataFrame) -> pd.DataFrame:
    """Per zone, warm season (May-Sep) of the training years: zone Tmax regressed on province Tmax."""
    from .. import panel as PN

    last = int(cfg.get_path("zones.train_last_year", 2019))
    pan = PN.load(cfg, "all", columns=["prov", "date", "tmax"]).rename(columns={"tmax": "tmax_prov"})
    j = zd.merge(pan, on=["prov", "date"], how="inner")
    j = j[j["date"].dt.month.isin([5, 6, 7, 8, 9]) & (j["date"].dt.year <= last)].dropna(subset=["tmax", "tmax_prov"])
    rows = []
    for z, g in j.groupby("zone_code"):
        if len(g) < 60:
            continue
        b, a = np.polyfit(g["tmax_prov"], g["tmax"], 1)
        res = g["tmax"] - (a + b * g["tmax_prov"])
        rows.append({"zone_code": int(z), "prov": int(g["prov"].iloc[0]), "a": float(a), "b": float(b),
                     "resid_sd": float(res.std()), "r2": float(1 - res.var() / g["tmax"].var()), "n": int(len(g))})
    return pd.DataFrame(rows)
