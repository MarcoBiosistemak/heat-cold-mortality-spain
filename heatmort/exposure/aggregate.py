"""Gridded hourly fields -> population-weighted hourly province series -> local-day exposures.

Per source and month: download (or synthesise) -> hourly province means -> one part parquet -> delete raw.
Per year: parts are consolidated into ONE hourly file per source and year, then daily exposures by LOCAL
civil day (Europe/Madrid, Atlantic/Canary) are written to ONE file per year: interim/exposures_<year>.parquet.
"""
from __future__ import annotations

import calendar
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import provinces as P
from ..data import copernicus as C
from ..utils import Manifest, atomic_write_parquet, consolidate_parts, get_logger, keep_raw, remove_path, write_json
from . import meteo, weights

log = get_logger("exposure")

SOURCES = ("era5land", "era5", "utci", "cams")


# ------------------------------------------------------------------------------------------- reading grids
def _time_dim(ds) -> str | None:
    for k in ("valid_time", "time"):
        if k in ds.dims:
            return k
    return None


def combine_files(dss: list):
    """One CDS/ADS request can come back as several files, split in two different ways: by variable (ERA5
    instantaneous vs accumulated streams, CAMS one file per species) and by time (UTCI: one file per DAY). Files
    holding the same variables are concatenated along time; the groups (different variables) are then merged.

    In earlier versions every file was merged with ``compat="override"``, which keeps the variable of the FIRST file
    only: a time-split download kept its first day and left the rest of the month empty (UTCI: 1 day per month).
    """
    import xarray as xr

    groups: dict[tuple, list] = {}
    for d in dss:
        groups.setdefault(tuple(sorted(d.data_vars)), []).append(d)
    parts = []
    for key, g in groups.items():
        if len(g) == 1:
            parts.append(g[0])
            continue
        tdim = _time_dim(g[0])
        if tdim is None or any(_time_dim(d) != tdim for d in g):
            raise ValueError(f"{len(g)} files hold the same variables {list(key)} but share no time dimension")
        g = sorted(g, key=lambda d: d[tdim].values.min())
        c = xr.concat(g, dim=tdim, data_vars="minimal", coords="minimal", compat="override", join="outer").load()
        for d in g:                     # values are in memory now: release the (possibly many) daily files
            d.close()
        dup = c.get_index(tdim).duplicated()
        if dup.any():
            c = c.isel({tdim: ~dup})
        parts.append(c.sortby(tdim))
    return xr.merge(parts, compat="override", join="outer") if len(parts) > 1 else parts[0]


def _open_one(p: Path):
    import xarray as xr

    if p.suffix in (".grib", ".grib2", ".grb"):
        try:
            return xr.open_dataset(p, engine="cfgrib", backend_kwargs={"indexpath": ""})
        except Exception as e:  # noqa: BLE001 — cfgrib: variables of different hypercubes (instant + max/min)
            import cfgrib

            parts = cfgrib.open_datasets(str(p), backend_kwargs={"indexpath": ""})
            if not parts:
                raise
            log.info("%s: %d GRIB hypercubes merged (%s)", p.name, len(parts), str(e).splitlines()[0][:120])
            return xr.merge(parts, compat="override", join="outer")
    return xr.open_dataset(p)


def standard_names(ds):
    """lat/lon, and ``time`` for the axis of valid times. Reanalyses: valid_time (dimension) -> time. Forecasts
    (cfgrib): ``time`` is the START and ``valid_time`` = time + step is a coordinate along ``step``: both are kept
    as they are (in earlier versions valid_time was renamed onto the existing ``time``: "the new name 'time' conflicts",
    every TIGGE task on Hyperion)."""
    ren = {k: v for k, v in {"latitude": "lat", "longitude": "lon"}.items() if k in ds.dims or k in ds.coords}
    has_time = "time" in ds.dims or "time" in ds.coords
    if "valid_time" in ds.dims:
        if has_time:                       # a start-time coordinate next to the valid-time axis
            ds = ds.rename({"time": "init_time"})
        ren["valid_time"] = "time"
    elif "valid_time" in ds.coords and not has_time:
        ren["valid_time"] = "time"
    return ds.rename(ren)


def open_grid(path: Path | list[Path]):
    paths = path if isinstance(path, list) else [path]
    dss = [_open_one(Path(p)) for p in paths]
    ds = combine_files(dss) if len(dss) > 1 else dss[0]
    ds = standard_names(ds)
    for d in [d for d in ds.dims if d not in ("time", "lat", "lon")]:
        if ds.sizes[d] == 1:
            ds = ds.isel({d: 0})
    if "expver" in ds.dims:     # ERA5T / ERA5 overlap: take the first non-missing
        ds = ds.max("expver")
    lon = ds["lon"].values
    if lon.max() > 180:
        ds = ds.assign_coords(lon=(((ds["lon"] + 180) % 360) - 180))
    ds = ds.sortby("lon")
    return ds


def _times_utc(ds) -> pd.DatetimeIndex:
    t = pd.to_datetime(ds["time"].values)
    return t.tz_localize(None) if getattr(t, "tz", None) is not None else t


def _find_var(ds, *keys) -> str | None:
    for v in ds.data_vars:
        lv = v.lower()
        if any(k in lv for k in keys):
            return v
    return None


AGE_FIELDS = ("ta", "humidex")      # meteorological fields also averaged with 65+ population weights


def is_kelvin(da) -> bool:
    """Units of a temperature-like field, decided once per file: from the units attribute, else from the data
    (every 24th hour). The CDS serves UTCI in K. (In earlier versions this was decided per 168-hour block, which warned
    'Mean of empty slice' on all-missing blocks.)"""
    u = str(da.attrs.get("units", "")).strip().lower()
    if u in ("k", "kelvin", "degk", "deg_k"):
        return True
    if u in ("c", "°c", "degc", "deg_c", "celsius", "degree_celsius", "degrees_celsius"):
        return False
    x = np.asarray(da.isel(time=slice(None, None, 24)).values, dtype="float64")
    x = x[np.isfinite(x)]
    return bool(x.size == 0 or x.mean() > 150)


def missing_hours(df: pd.DataFrame, year: int, month: int) -> dict[str, int]:
    """Hours of a calendar month (UTC) in which a field has no value for ANY province of ``df`` (0 = complete)."""
    start = pd.Timestamp(year=year, month=month, day=1)
    expected = pd.date_range(start, start + pd.offsets.MonthEnd(0) + pd.Timedelta(hours=23), freq="h")
    vals = [c for c in df.columns if c not in ("time", "prov")]
    if not len(df):
        return {c: len(expected) for c in vals}
    have = df[vals].notna().groupby(pd.DatetimeIndex(df["time"]).floor("h")).any()
    have = have.reindex(expected, fill_value=False)
    return {c: int((~have[c].astype(bool)).sum()) for c in vals}


def hourly_province(ds, gw: weights.GridWeights, kind: str, time_chunk: int = 168,
                    gw65: weights.GridWeights | None = None) -> tuple[pd.DataFrame, dict]:
    """Weighted province means for every hour in ``ds``. Returns long DataFrame and coverage per province.
    With ``gw65`` (65+ population weights on the same grid) the fields in AGE_FIELDS are also returned as
    <field>_65."""
    times = _times_utc(ds)
    out = []
    cover: dict[int, float] = {}
    utci_k = is_kelvin(ds[_find_var(ds, "utci", "thermal")]) if kind == "utci" else False
    for s in range(0, len(times), time_chunk):
        sl = slice(s, s + time_chunk)
        fields: dict[str, np.ndarray] = {}
        if kind in ("era5land", "era5"):
            t2m = ds[_find_var(ds, "t2m", "2m_temperature")].isel(time=sl).values.astype("float64")
            d2m = ds[_find_var(ds, "d2m", "dewpoint")].isel(time=sl).values.astype("float64")
            u = ds[_find_var(ds, "u10", "10m_u")].isel(time=sl).values.astype("float64")
            v = ds[_find_var(ds, "v10", "10m_v")].isel(time=sl).values.astype("float64")
            ta, td = t2m - 273.15, d2m - 273.15
            fields = {"ta": ta, "td": td, "humidex": meteo.humidex(ta, d2m), "rh": meteo.rel_humidity(ta, td),
                      "ws": meteo.wind_speed(u, v), "u10": u, "v10": v}
        elif kind == "utci":
            x = ds[_find_var(ds, "utci", "thermal")].isel(time=sl).values.astype("float64")
            fields = {"utci": x - 273.15 if utci_k else x}
        elif kind == "cams":
            for name, keys in {"o3": ("o3", "ozone"), "pm25": ("pm2p5", "pm25", "pm2.5", "2.5"),
                               "pm10": ("pm10", "10um"), "no2": ("no2", "nitrogen")}.items():
                vn = _find_var(ds, *keys)
                if vn is not None:
                    fields[name] = ds[vn].isel(time=sl).values.astype("float64")
        else:
            raise ValueError(kind)
        cols = {}
        for k, arr in fields.items():
            m, cov = gw.mean(arr)
            cols[k] = m
            if s == 0:
                for p, c in zip(gw.provs, cov):
                    cover[int(p)] = max(cover.get(int(p), 0.0), float(c))
            if gw65 is not None and k in AGE_FIELDS:
                if not np.array_equal(gw65.provs, gw.provs):
                    raise ValueError("65+ and total weights cover different provinces")
                cols[f"{k}_65"] = gw65.mean(arr)[0]
        nt = len(times[sl])
        df = pd.DataFrame({"time": np.repeat(times[sl].values, len(gw.provs)), "prov": np.tile(gw.provs, nt)})
        for k, m in cols.items():
            df[k] = m.reshape(-1).astype("float32")
        out.append(df)
    res = pd.concat(out, ignore_index=True)
    res = res[res["prov"].isin([p for p, c in cover.items() if c > 0])]
    return res, cover


# ------------------------------------------------------------------------------------------- monthly chunks
def _boxes(cfg, source: str) -> dict[str, list[float]]:
    if source in ("era5land", "era5"):
        return dict(cfg["sources"][source].get("boxes", {}) or {})
    if source == "utci":
        b = cfg["sources"]["era5land"]["boxes"]
        n = max(v[0] for v in b.values()) + 0.3
        w = min(v[1] for v in b.values()) - 0.3
        s = min(v[2] for v in b.values()) - 0.3
        e = max(v[3] for v in b.values()) + 0.3
        return {"spain": [round(n, 2), round(w, 2), round(s, 2), round(e, 2)]}
    if source == "cams":
        return {"spain": list(cfg["sources"]["cams"]["area"])}
    raise ValueError(source)


def _store(source: str) -> str:
    return "ads" if source == "cams" else "cds"


def fetch_chunk(cfg, source: str, year: int, month: int, box_name: str, box: list[float]) -> list[Path]:
    """Download one chunk (or write a synthetic one) and return the NetCDF paths."""
    raw = cfg.path("raw") / source
    raw.mkdir(parents=True, exist_ok=True)
    target = raw / f"{source}_{box_name}_{year}{month:02d}.nc"
    if cfg.synthetic:
        from ..synthetic import write_synthetic_grid

        write_synthetic_grid(cfg, source, year, month, box, target)
        return C.unpack_netcdfs(target)        # UTCI comes as a zip of daily files, like the CDS
    if source == "era5land":
        req, ds_name = C.era5land_request(cfg, year, month, box), cfg["sources"]["era5land"]["dataset"]
    elif source == "era5":
        req, ds_name = C.era5_request(cfg, year, month, box), cfg["sources"]["era5"]["dataset"]
    elif source == "utci":
        req, ds_name = C.utci_request(cfg, year, month, box), cfg["sources"]["utci"]["dataset"]
    else:
        ds_name = cfg["sources"]["cams"]["dataset"]
        req = C.cams_request(cfg, year, month, with_area=bool(cfg["sources"]["cams"].get("try_area", True)))
        try:
            C.retrieve(cfg, "ads", ds_name, req, target.with_suffix(".zip"))
        except RuntimeError as e:
            if "area" in req and "licence" not in str(e).lower():
                log.warning("CAMS with area failed (%s); retrying without area (full domain, cropped locally)", str(e)[:200])
                req.pop("area")
                C.retrieve(cfg, "ads", ds_name, req, target.with_suffix(".zip"))
            else:
                raise
        return C.unpack_netcdfs(target.with_suffix(".zip"))
    C.retrieve(cfg, _store(source), ds_name, req, target)
    return C.unpack_netcdfs(target)


def process_month(cfg, source: str, year: int, month: int) -> bool:
    """Download + aggregate one month of one source into a part file; idempotent via the manifest."""
    man = Manifest(cfg.path("interim") / f"manifest_{source}.json")
    key = f"{year}-{month:02d}"
    if man.done(key):
        return False
    parts_dir = cfg.path("interim") / "_parts" / source
    frames, covers = [], {}
    provs = set(cfg.provinces())
    for box_name, box in _boxes(cfg, source).items():
        paths = fetch_chunk(cfg, source, year, month, box_name, box)
        ds = open_grid(paths)
        lat_name = "lat"
        sub = ds
        if source == "cams":   # crop full-domain files to Spain before reading
            n, w, s, e = cfg["sources"]["cams"]["area"]
            lat = ds[lat_name].values
            sub = ds.sel(lat=slice(n, s) if lat[0] > lat[-1] else slice(s, n), lon=slice(w, e))
        gw = weights.cached(cfg, f"{source}_{box_name}", sub["lat"].values, sub["lon"].values)
        gw65 = None
        if source in ("era5land", "era5") and cfg.get_path("exposure.age_weights", True):
            gw65 = weights.cached(cfg, f"{source}_{box_name}", sub["lat"].values, sub["lon"].values, kind="pop65")
        df, cov = hourly_province(sub, gw, "era5land" if source == "era5" else source, gw65=gw65)
        df = df[df["prov"].isin(provs)]
        frames.append(df)
        for p, c in cov.items():
            covers[p] = max(covers.get(p, 0.0), c)
        ds.close()
        raw_dir = cfg.path("raw") / source
        if keep_raw(cfg, source):        # keep the downloaded file, drop only copies extracted from a zip
            for p in paths:
                if Path(p).parent != raw_dir:
                    remove_path(p)
            for d in raw_dir.glob(f"{source}_{box_name}_{year}{month:02d}"):
                if d.is_dir():
                    remove_path(d)
        else:
            for p in paths:
                remove_path(p)
            for p in raw_dir.glob(f"{source}_{box_name}_{year}{month:02d}*"):
                remove_path(p)
    df = pd.concat(frames, ignore_index=True)
    # a province can appear in two boxes only at a box border: keep the box with the larger coverage
    df = df.groupby(["time", "prov"], as_index=False).mean()
    miss = missing_hours(df, year, month) if len(df) else {}     # no configured province in these boxes: nothing expected
    tol = int(cfg.get_path("exposure.max_missing_hours", 6))
    bad = {k: v for k, v in miss.items() if v > tol}
    if bad:
        n_exp = calendar.monthrange(year, month)[1] * 24
        raise RuntimeError(f"{source} {key}: hours without any value {bad} of {n_exp} (tolerance {tol}); the month is "
                           f"NOT marked as done. If the downloaded file in {cfg.path('raw') / source} is incomplete, "
                           "delete it so that the next run downloads it again.")
    atomic_write_parquet(df, parts_dir / f"{source}_{year}{month:02d}.parquet")
    man.mark(key, rows=len(df), coverage={int(k): round(v, 4) for k, v in covers.items()},
             missing_hours={k: v for k, v in miss.items() if v})
    return True


def months_for(cfg, year: int, today: pd.Timestamp | None = None) -> list[int]:
    """Months to download for ``year``: COMPLETE months only, i.e. ending at least ``exposure.latency_days`` (6)
    before today (ERA5-Land and ERA5T appear ~5 days behind real time). In earlier versions the current month was
    included as soon as it was 6 days old: its download is incomplete, which the completeness guard rejects (an
    ERA5-Land rejection stops the year's task)."""
    first = pd.Timestamp(f"{cfg['years']['start']}-01-01") - pd.Timedelta(days=int(cfg["years"]["exposure_spinup_days"]))
    today = (today or pd.Timestamp.today()).normalize()
    lag = pd.Timedelta(days=int(cfg.get_path("exposure.latency_days", 6)))
    months = []
    for m in range(1, 13):
        start = pd.Timestamp(year=year, month=m, day=1)
        end = start + pd.offsets.MonthEnd(0)
        if end < first or start > pd.Timestamp(f"{cfg['years']['end']}-12-31") + pd.Timedelta(days=1):
            continue
        if end > today - lag:
            continue
        months.append(m)
    return months


def exposure_years(cfg) -> list[int]:
    first = pd.Timestamp(f"{cfg['years']['start']}-01-01") - pd.Timedelta(days=int(cfg["years"]["exposure_spinup_days"]))
    return list(range(first.year, int(cfg["years"]["end"]) + 1))


def enabled_sources(cfg) -> list[str]:
    out = ["era5land"]
    if cfg["sources"]["era5"].get("boxes"):
        out.append("era5")
    if cfg.get_path("sources.utci.enabled", True) and cfg.get_path("exposure.utci", True):
        out.append("utci")
    if cfg.get_path("sources.cams.enabled", True) and cfg.get_path("exposure.pollutants", True):
        out.append("cams")
    return out


def reset_aggregation(cfg, sources: list[str]) -> None:
    """Forget the province series of ``sources`` (manifests, weights, hourly files, parts) so that the next
    `heatmort exposures` recomputes them from the kept raw files (no new download when the raw files exist)."""
    interim = cfg.path("interim")
    for src in sources:
        for f in [interim / f"manifest_{src}.json", *interim.glob(f"weights_{src}_*.npz"),
                  *interim.glob(f"hourly_{src}_*.parquet")]:
            remove_path(f)
        remove_path(interim / "_parts" / src)
        n_raw = len(list((cfg.path("raw") / src).glob(f"{src}_*"))) if (cfg.path("raw") / src).exists() else 0
        log.info("%s: province series reset; %d raw files available for re-aggregation", src, n_raw)


def run_year(cfg, year: int, sources: list[str] | None = None) -> None:
    for src in sources or enabled_sources(cfg):
        for m in months_for(cfg, year):
            try:
                process_month(cfg, src, year, m)
            except Exception as e:  # noqa: BLE001
                if src == "era5land":
                    raise
                log.error("%s %d-%02d failed (%s); continuing — rerun later, completed months are skipped", src, year, m, e)
        consolidate_year(cfg, src, year)


def consolidate_year(cfg, source: str, year: int) -> Path | None:
    parts_dir = cfg.path("interim") / "_parts" / source
    out = cfg.path("interim") / f"hourly_{source}_{year}.parquet"
    if not parts_dir.exists():
        return out if out.exists() else None
    files = sorted(parts_dir.glob(f"{source}_{year}??.parquet"))
    if not files:
        return out if out.exists() else None
    frames = ([pd.read_parquet(out)] if out.exists() else []) + [pd.read_parquet(f) for f in files]
    df = pd.concat(frames, ignore_index=True).drop_duplicates(["time", "prov"], keep="last").sort_values(["prov", "time"])
    atomic_write_parquet(df, out)
    for f in files:
        f.unlink()
    return out


def coverage(cfg, source: str) -> dict[int, float]:
    man = Manifest(cfg.path("interim") / f"manifest_{source}.json")
    cov: dict[int, float] = {}
    for k in man.keys():
        for p, c in (man.get(k) or {}).get("coverage", {}).items():
            cov[int(p)] = max(cov.get(int(p), 0.0), float(c))
    return cov


# ------------------------------------------------------------------------------------------- daily, local time
def _read_hourly(cfg, source: str, years: list[int]) -> pd.DataFrame | None:
    frames = [pd.read_parquet(f) for y in years if (f := cfg.path("interim") / f"hourly_{source}_{y}.parquet").exists()]
    return pd.concat(frames, ignore_index=True) if frames else None


def _local(df: pd.DataFrame) -> pd.DataFrame:
    tz = P.table().set_index("ine_code")["tz"]
    parts = []
    for z, g in df.groupby(df["prov"].map(tz)):
        lt = pd.DatetimeIndex(g["time"]).tz_localize("UTC").tz_convert(z)
        g = g.copy()
        g["ldate"] = lt.tz_localize(None).normalize()
        parts.append(g)
    return pd.concat(parts)


def _day_night_labels(g: pd.DataFrame, lat: float, lon: float) -> tuple[np.ndarray, np.ndarray]:
    """For hourly rows of ONE province: (is_day, night_label_date). The night between sunset(d-1) and
    sunrise(d) is labelled d (it precedes the deaths of day d: no look-ahead)."""
    t = g["time"].values.astype("datetime64[s]")
    d_utc = pd.DatetimeIndex(g["time"]).normalize()
    uniq = d_utc.unique()
    rise, sset = meteo.sun_times_utc(uniq, lat, lon)
    rmap = pd.Series(rise, index=uniq)
    smap = pd.Series(sset, index=uniq)
    r = rmap.reindex(d_utc).values.astype("datetime64[s]")
    s = smap.reindex(d_utc).values.astype("datetime64[s]")
    is_day = (t >= r) & (t < s)
    label = d_utc.values.astype("datetime64[D]")
    label = np.where(t >= s, label + np.timedelta64(1, "D"), label)   # after sunset -> next day's night
    return is_day, label


def daily_from_hourly(cfg, year: int) -> Path:
    """Local-day exposures for ``year`` -> interim/exposures_<year>.parquet (one file per year)."""
    yrs = [year - 1, year, year + 1]
    met = _read_hourly(cfg, "era5land", yrs)
    if met is None:
        raise FileNotFoundError(f"no hourly ERA5-Land for {year}: run `heatmort exposures --year {year}`")
    fb = _read_hourly(cfg, "era5", yrs)
    use_fb: list = []
    if fb is not None:
        cov = coverage(cfg, "era5land")
        thr = float(cfg["sources"]["era5"].get("min_weight_coverage", 0.5))
        use_fb = [p for p in fb["prov"].unique() if cov.get(int(p), 0.0) < thr]
        if use_fb:
            log.info("using ERA5 0.25° for provinces %s (ERA5-Land population coverage < %.0f%%)", use_fb, 100 * thr)
            met = pd.concat([met[~met["prov"].isin(use_fb)], fb[fb["prov"].isin(use_fb)]], ignore_index=True)
    met = _local(met)
    tab = P.table().set_index("ine_code")
    out = []
    for prov, g in met.groupby("prov"):
        g = g.sort_values("time")
        is_day, nlab = _day_night_labels(g, float(tab.loc[prov, "lat"]), float(tab.loc[prov, "lon"]))
        g = g.assign(is_day=is_day)
        daily = g.groupby("ldate").agg(
            tmean=("ta", "mean"), tmax=("ta", "max"), tmin=("ta", "min"), td_mean=("td", "mean"),
            rh_mean=("rh", "mean"), rh_min=("rh", "min"), humidex_mean=("humidex", "mean"),
            humidex_max=("humidex", "max"), humidex_min=("humidex", "min"), ws_mean=("ws", "mean"),
            ws_max=("ws", "max"), u_mean=("u10", "mean"), v_mean=("v10", "mean"), n_hours=("ta", "count"))
        day = g[g["is_day"]].groupby("ldate").agg(tday=("ta", "mean"), humidex_day=("humidex", "mean"))
        night = g[~g["is_day"]].assign(nl=pd.to_datetime(nlab[~is_day])).groupby("nl").agg(
            tnight=("ta", "mean"), humidex_night=("humidex", "mean"))
        night.index.name = "ldate"
        d = daily.join(day).join(night)
        if "ta_65" in g and g["ta_65"].notna().any():
            # the same exposures weighted by where residents aged 65+ live (Census 2021 grid)
            d = d.join(g.groupby("ldate").agg(tmean_65=("ta_65", "mean"), tmax_65=("ta_65", "max"), tmin_65=("ta_65", "min"),
                                              humidex_mean_65=("humidex_65", "mean"), humidex_max_65=("humidex_65", "max")))
            d = d.join(g[g["is_day"]].groupby("ldate").agg(tday_65=("ta_65", "mean")))
            d = d.join(g[~g["is_day"]].assign(nl=pd.to_datetime(nlab[~is_day])).groupby("nl").agg(tnight_65=("ta_65", "mean")).rename_axis("ldate"))
        # largest 3-hour temperature drop and rise of the local day (galerna / foehn bursts)
        ta = g.set_index("time")["ta"]
        d3 = (ta.shift(-3) - ta).rename("dT3")
        g2 = g.assign(dT3=d3.values)
        d = d.join(g2.groupby("ldate").agg(dT3_min=("dT3", "min"), dT3_max=("dT3", "max")))
        d["prov"] = prov
        out.append(d.reset_index().rename(columns={"ldate": "date"}))
    daily = pd.concat(out, ignore_index=True)
    daily["met_source"] = np.where(daily["prov"].isin(use_fb), "era5", "era5land")
    daily["wdir_mean"] = meteo.wind_from_direction(daily["u_mean"], daily["v_mean"])
    min_h = int(cfg.get_path("exposure.min_hours_per_day", 20))     # a day needs >= 20 valid hourly values
    for src, aggs in (("utci", {"utci_mean": ("utci", "mean"), "utci_max": ("utci", "max"), "utci_min": ("utci", "min")}),
                      ("cams", None)):
        h = _read_hourly(cfg, src, yrs)
        if h is None:
            continue
        h = _local(h)
        if src == "cams":
            parts = []
            for prov, g in h.groupby("prov"):
                g = g.sort_values("time").set_index("time")
                r = pd.DataFrame(index=g["ldate"].unique())
                if "o3" in g:
                    mda8 = g["o3"].rolling(8, min_periods=6).mean()
                    ok = g["o3"].groupby(g["ldate"]).count() >= min_h
                    r["o3_mda8"] = mda8.groupby(g["ldate"]).max().where(ok)
                    r["o3_mean"] = g["o3"].groupby(g["ldate"]).mean().where(ok)
                for k in ("pm25", "pm10", "no2"):
                    if k in g:
                        r[k] = g[k].groupby(g["ldate"]).mean().where(g[k].groupby(g["ldate"]).count() >= min_h)
                r["prov"] = prov
                parts.append(r.reset_index().rename(columns={"index": "date"}))
            dd = pd.concat(parts, ignore_index=True)
        else:
            dd = h.groupby(["prov", "ldate"]).agg(**aggs, _n=("utci", "count")).reset_index().rename(columns={"ldate": "date"})
            dd.loc[dd["_n"] < min_h, list(aggs)] = np.nan
            dd = dd.drop(columns="_n")
        daily = daily.merge(dd, on=["prov", "date"], how="left")
    daily = daily[daily["date"].dt.year == year].sort_values(["prov", "date"]).reset_index(drop=True)
    incomplete = daily["n_hours"] < min_h
    if incomplete.any():
        log.warning("%d province-days with < %d hourly values in %d (set to NaN)", int(incomplete.sum()), min_h, year)
        daily.loc[incomplete, [c for c in daily.columns if c not in ("prov", "date", "n_hours", "met_source")]] = np.nan
    daily = apply_lapse_rate(cfg, daily)
    out_path = cfg.path("interim") / f"exposures_{year}.parquet"
    atomic_write_parquet(daily, out_path)
    return out_path


TEMP_COLS = ("tmean", "tmax", "tmin", "tday", "tnight", "humidex_mean", "humidex_max", "humidex_min",
             "humidex_day", "humidex_night", "td_mean")


def apply_lapse_rate(cfg, daily: pd.DataFrame) -> pd.DataFrame:
    """Optional (exposure.lapse_rate.apply): shift temperature-like columns by -gamma * dz, where dz is the
    population-weighted elevation of where people live minus that of the grid cells they are assigned to
    (interim/elevation_offsets.parquet, `heatmort exposure-check`). A constant shift per province: it moves
    absolute temperatures and the MMT in °C but not relative risks by percentile."""
    if not cfg.get_path("exposure.lapse_rate.apply", False):
        return daily
    f = cfg.path("interim") / "elevation_offsets.parquet"
    if not f.exists():
        log.warning("exposure.lapse_rate.apply=true but %s is missing: no correction", f.name)
        return daily
    off = pd.read_parquet(f).set_index(["prov", "source", "kind"])["dz"]
    gamma = float(cfg.get_path("exposure.lapse_rate.gamma_k_per_km", 6.5)) / 1000.0
    out = daily.copy()
    src = out["met_source"] if "met_source" in out else pd.Series("era5land", index=out.index)
    for kind, suffix in (("pop", ""), ("pop65", "_65")):
        keys = pd.MultiIndex.from_arrays([out["prov"], src, pd.Series(kind, index=out.index)])
        dz = pd.Series(off.reindex(keys).to_numpy(), index=out.index).fillna(0.0).to_numpy()
        for c in TEMP_COLS:
            col = c + suffix
            if col in out:
                out[col] = out[col] - gamma * dz
    out["lapse_rate_applied"] = True
    return out


def build_daily(cfg, years: list[int] | None = None) -> list[Path]:
    return [daily_from_hourly(cfg, y) for y in (years or exposure_years(cfg))
            if (cfg.path("interim") / f"hourly_era5land_{y}.parquet").exists()]
