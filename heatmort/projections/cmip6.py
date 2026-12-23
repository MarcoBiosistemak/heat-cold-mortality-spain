"""CMIP6 monthly near-surface air temperature (mean and daily maximum) for Spain from the Climate Data Store
(dataset ``projections-cmip6``, temporal_resolution monthly, area subset), aggregated to provinces with the
same 1-km population weights as the exposures -> interim/cmip6_monthly.parquet
(prov, model, experiment, variable, year, month, value in °C).

One array task per (model, experiment); requests are chunked by year blocks; finished chunks are recorded
in interim/manifest_cmip6.json (resumable). Combinations a model does not provide are skipped and logged
(the ensemble is whatever succeeded; at least projections.min_models are required downstream).
Calendars: CMIP6 models use noleap / 360_day calendars; times are read with cftime and only (year, month)
is kept.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .. import provinces as P
from ..data import copernicus as C
from ..exposure import weights
from ..utils import Manifest, atomic_write_parquet, consolidate_parts, get_logger, keep_raw, remove_path

log = get_logger("cmip6")


def tasks(cfg) -> list[tuple[str, str]]:
    pc = cfg["projections"]
    return [(m, e) for m in pc["models"] for e in pc["experiments"]]


def request(cfg, model: str, experiment: str, variable: str, y0: int, y1: int) -> dict:
    pc = cfg["projections"]
    return {"temporal_resolution": "monthly", "experiment": experiment, "variable": variable, "model": model,
            "year": [str(y) for y in range(y0, y1 + 1)], "month": [f"{m:02d}" for m in range(1, 13)],
            "area": list(pc["area"])}


def read_monthly(paths: list[Path]):
    """-> (year, month, lat, lon, data[time, lat, lon] in °C)."""
    import xarray as xr

    ds = xr.open_mfdataset([str(p) for p in paths], combine="by_coords", use_cftime=True) if len(paths) > 1 \
        else xr.open_dataset(paths[0], use_cftime=True)
    ren = {k: v for k, v in {"latitude": "lat", "longitude": "lon"}.items() if k in ds.coords or k in ds.dims}
    ds = ds.rename(ren)
    var = next((v for v in ("tas", "tasmax", "t2m") if v in ds.data_vars), None)
    if var is None:
        var = next(v for v in ds.data_vars if ds[v].ndim == 3)
    da = ds[var]
    if da["lat"].ndim != 1 or da["lon"].ndim != 1:
        raise ValueError("curvilinear grid (2-D lat/lon) not supported")
    lon = da["lon"].values
    if lon.max() > 180:
        da = da.assign_coords(lon=(((da["lon"] + 180) % 360) - 180))
    da = da.sortby("lon").sortby("lat", ascending=False)
    t = da["time"]
    year = np.array([int(v.year) for v in t.values])
    month = np.array([int(v.month) for v in t.values])
    x = da.transpose("time", "lat", "lon").values.astype("float64")
    if np.nanmean(x) > 150:
        x = x - 273.15
    out = (year, month, da["lat"].values, da["lon"].values, x)
    ds.close()
    return out


def grid_weights(cfg, name: str, lat, lon):
    """Population weights on the GCM grid (as for the exposures); without the 1-km population points (synthetic
    quick runs) each province is represented by its reference point."""
    try:
        return weights.cached(cfg, name, lat, lon)
    except FileNotFoundError:
        t = P.table().set_index("ine_code").loc[cfg.provinces()]
        pts = pd.DataFrame({"prov": t.index.astype(int), "lat": t["lat"].to_numpy(float), "lon": t["lon"].to_numpy(float), "pop": 1.0})
        return weights.build(pts, lat, lon)


def run_task(cfg, model: str, experiment: str, retry_unavailable: bool = False) -> int:
    """Download + aggregate one GCM x experiment; returns the number of transient failures."""
    pc = cfg["projections"]
    failures = 0
    man = Manifest(cfg.path("interim") / "manifest_cmip6.json")
    parts = cfg.path("interim") / "_parts" / "cmip6"
    raw = cfg.path("raw") / "cmip6"
    raw.mkdir(parents=True, exist_ok=True)
    for short, cds_var in pc["variables"].items():
        for y0, y1 in pc["year_chunks"]:
            key = f"{model}:{experiment}:{short}:{y0}"
            part = parts / f"{model}_{experiment}_{short}_{y0}.parquet"
            info = man.get(key)
            if info and (info.get("status") == "ok" or not retry_unavailable):
                continue
            target = raw / f"{model}_{experiment}_{short}_{y0}-{y1}.zip"
            try:
                if cfg.synthetic:
                    from ..synthetic import write_synthetic_cmip6

                    write_synthetic_cmip6(cfg, model, experiment, short, y0, y1, target)
                else:
                    C.retrieve(cfg, "cds", pc.get("dataset", "projections-cmip6"), request(cfg, model, experiment, cds_var, y0, y1), target)
                files = C.unpack_netcdfs(target)
                year, month, lat, lon, x = read_monthly(files)
            except Exception as e:  # noqa: BLE001
                msg = str(e)[:300]
                if C.is_invalid_request(msg):      # this GCM does not provide this experiment/variable/years
                    log.warning("CMIP6 %s %s %s %d-%d not provided: %s", model, experiment, short, y0, y1, msg)
                    man.mark(key, status="unavailable", error=msg)
                else:                              # transient (queue, network): left unmarked, retried on resubmission
                    log.error("CMIP6 %s %s %s %d-%d failed (will be retried on resubmission): %s", model, experiment, short, y0, y1, msg)
                    failures += 1
                continue
            gw = grid_weights(cfg, f"cmip6_{model}", lat, lon)
            m, _ = gw.mean(x)
            df = pd.DataFrame({"prov": np.tile(gw.provs, len(year)), "year": np.repeat(year, len(gw.provs)),
                               "month": np.repeat(month, len(gw.provs)), "value": m.reshape(-1)})
            df = df.assign(model=model, experiment=experiment, variable=short)
            atomic_write_parquet(df, part)
            man.mark(key, status="ok", rows=len(df))
            if not keep_raw(cfg, "cmip6"):
                for f in files:
                    remove_path(f)
                remove_path(target)
                remove_path(target.with_suffix(""))
    return failures


def consolidate(cfg) -> pd.DataFrame | None:
    out = cfg.path("interim") / "cmip6_monthly.parquet"
    df = consolidate_parts(cfg.path("interim") / "_parts" / "cmip6", out, pattern="*.parquet", delete=False)
    if df is None and out.exists():
        df = pd.read_parquet(out)
    if df is not None:
        df = df.drop_duplicates(["prov", "model", "experiment", "variable", "year", "month"], keep="last")
        atomic_write_parquet(df, out)
        ok = df.groupby(["experiment", "variable"])["model"].nunique().to_dict()
        log.info("CMIP6 monthly: models per (experiment, variable) %s", ok)
        d = deltas(cfg, df)
        if d is not None:
            atomic_write_parquet(d, cfg.path("interim") / "cmip6_deltas.parquet")
        for f in (cfg.path("interim") / "_parts" / "cmip6").glob("*.parquet"):
            f.unlink()
    return df


def load_deltas(cfg) -> pd.DataFrame | None:
    f = cfg.path("interim") / "cmip6_deltas.parquet"
    if f.exists():
        return pd.read_parquet(f)
    return deltas(cfg)


def availability(cfg) -> pd.DataFrame:
    """Which (model, experiment, variable) chunks were downloaded / unavailable (from the manifest)."""
    man = Manifest(cfg.path("interim") / "manifest_cmip6.json")
    rows = []
    for k in man.keys():
        m, e, v, y0 = k.split(":")
        info = man.get(k) or {}
        rows.append({"model": m, "experiment": e, "variable": v, "chunk": int(y0), "status": info.get("status"),
                     "error": info.get("error", "")})
    return pd.DataFrame(rows)


def warming_summary(cfg) -> pd.DataFrame | None:
    """Projected warming per province, GCM, SSP and period: annual, summer (JJA) and winter (DJF) mean change of
    daily mean temperature, and summer change of daily maximum; plus ensemble mean / min / max rows."""
    d = load_deltas(cfg)
    if d is None or d.empty:
        return None
    seas = {"annual": list(range(1, 13)), "jja": [6, 7, 8], "djf": [12, 1, 2]}
    rows = []
    for (p, m, e, v, per), g in d.groupby(["prov", "model", "experiment", "variable", "period"]):
        s = g.set_index("month")["delta"]
        for nm, mm in seas.items():
            if v == "tasmax" and nm != "jja":
                continue
            rows.append({"prov": p, "model": m, "experiment": e, "period": per, "metric": f"{v}_{nm}", "delta": float(s.reindex(mm).mean())})
    w = pd.DataFrame(rows)
    agg = w.groupby(["prov", "experiment", "period", "metric"])["delta"].agg(["mean", "min", "max", "count"]).reset_index()
    agg = agg.rename(columns={"mean": "delta", "min": "delta_min", "max": "delta_max", "count": "n_models"}).assign(model="ensemble")
    out = pd.concat([w, agg], ignore_index=True)
    out["ccaa"] = out["prov"].map(P.ccaa_map())
    return out


def deltas(cfg, df: pd.DataFrame | None = None) -> pd.DataFrame | None:
    """Monthly change of each period vs the base period, per province, model, experiment and variable."""
    pc = cfg["projections"]
    if df is None:
        f = cfg.path("interim") / "cmip6_monthly.parquet"
        if not f.exists():
            return None
        df = pd.read_parquet(f)
    b0, b1 = pc["base_period"]
    base = df[(df["year"] >= b0) & (df["year"] <= b1)].groupby(["prov", "model", "experiment", "variable", "month"])["value"].mean()
    rows = []
    for p0, p1 in pc["periods"]:
        fut = df[(df["year"] >= p0) & (df["year"] <= p1)].groupby(["prov", "model", "experiment", "variable", "month"])["value"].agg(["mean", "count"])
        fut = fut[fut["count"] >= 0.8 * (p1 - p0 + 1)]
        d = (fut["mean"] - base).dropna().rename("delta").reset_index()
        rows.append(d.assign(period=f"{p0}-{p1}"))
    return pd.concat(rows, ignore_index=True) if rows else None
