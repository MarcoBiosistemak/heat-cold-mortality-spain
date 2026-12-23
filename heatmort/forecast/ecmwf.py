"""ECMWF ensemble forecasts -> population-weighted province daily exposures per member and lead.

Sources
  TIGGE (past forecasts; ECDS dataset ``tigge-forecasts`` via cdsapi, url https://ecds.ecmwf.int/api — the old
         WebAPI was decommissioned on 27 May 2026). 00 UTC runs, 50 perturbed members + control, 6-hourly steps
         0–360 h, 0.5°. Parameters: 167 2t, 168 2d, 121/122 max/min 2t over the last 6 h, 165/166 10u/10v.
  ECMWF open data (real time; ``ecmwf-opendata``): today's 00 UTC ENS, 0.25°, 2t/2d/10u/10v.
One request per start date; the GRIB is reduced to ONE row per (origin, member, province, lead day) and
deleted; rows are consolidated into one parquet per year (outputs/forecast/ens_<source>_<year>.parquet).

Bias correction
  bc30: additive bias = mean(ensemble mean − ERA5) over the 30 most recent start dates whose verification
        is already known at the start date (Janoš et al., ref. 43), per province × lead × variable.
  qm:   empirical quantile mapping per province × lead × variable fitted on the training period.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .. import provinces as P
from ..exposure import meteo, weights
from ..utils import Manifest, atomic_write_parquet, get_logger, remove_path

log = get_logger("ecmwf")
PARAM_NAMES = {"t2m": ("t2m", "2t"), "d2m": ("d2m", "2d"), "tmax6": ("mx2t6", "tmax"), "tmin6": ("mn2t6", "tmin"),
               "u10": ("u10", "10u"), "v10": ("v10", "10v")}


def tigge_request(cfg, date: str, kind: str) -> dict:
    t = cfg["sources"]["tigge"]
    params = "/".join(str(k) for k in t["params"].keys())
    r = {"class": "ti", "date": date, "expver": "prod", "grid": t["grid"], "area": t["area"],
         "levtype": "sfc", "origin": "ecmf", "param": params, "step": t["steps"], "time": "00:00:00", "type": kind}
    if kind == "pf":
        r["number"] = "/".join(str(i) for i in range(1, int(t["members"]) + 1))
    return r


def start_dates(cfg) -> list[pd.Timestamp]:
    """Start dates of the TIGGE forecasts: the configured months of each year, optionally only some weekdays
    (``weekdays``, 0 = Monday), each season preceded by ``warmup_days`` of start dates on the same weekdays for the
    bias correction (which only uses forecasts whose verification is already observed)."""
    t = cfg["sources"]["tigge"]
    wd = t.get("weekdays")
    wd = None if wd in (None, "all") else {int(x) for x in wd}
    warm_days = int(t.get("warmup_days", 45))
    out = set()
    for y in t["years"]:
        season = [pd.Timestamp(year=int(y), month=int(m), day=1) for m in t["months"]]
        days = [d for s0 in season for d in pd.date_range(s0, s0 + pd.offsets.MonthEnd(0))]
        if not days:
            continue
        warm = list(pd.date_range(min(days) - pd.Timedelta(days=warm_days), min(days) - pd.Timedelta(days=1)))
        out.update(d for d in warm + days if wd is None or d.weekday() in wd)
    return sorted(out)


# ------------------------------------------------------------------------------------------------ extraction
def _var(ds, key):
    for name in PARAM_NAMES[key]:
        if name in ds.data_vars:
            return ds[name]
    return None


def extract(ds, gw: weights.GridWeights, init: pd.Timestamp, member_offset: int = 0) -> pd.DataFrame:
    """xarray dataset (dims [number,] step, lat, lon) of ONE start date -> long table of province daily values
    per member and lead (local days of the province time zone; leads with < 3 samples dropped)."""
    if "number" not in ds.dims:
        ds = ds.expand_dims(number=[0])
    steps = pd.to_timedelta(ds["step"].values)
    valid = pd.DatetimeIndex(init + steps)
    rows = []
    fields = {}
    for key in PARAM_NAMES:
        da = _var(ds, key)
        if da is None:
            continue
        arr = da.transpose("number", "step", "lat", "lon").values.astype("float64")
        nm, ns = arr.shape[:2]
        m, _ = gw.mean(arr.reshape(nm * ns, arr.shape[2], arr.shape[3]))
        fields[key] = m.reshape(nm, ns, -1)            # member, step, prov
    members = ds["number"].values
    tz = P.table().set_index("ine_code")["tz"]
    for j, prov in enumerate(gw.provs):
        loc = valid.tz_localize("UTC").tz_convert(tz.loc[int(prov)]).tz_localize(None)
        ldate = loc.normalize()
        init_local = pd.Timestamp(init).tz_localize("UTC").tz_convert(tz.loc[int(prov)]).tz_localize(None).normalize()
        lead = (ldate - init_local).days
        for i, mem in enumerate(members):
            d = pd.DataFrame({"ldate": ldate, "lead": lead})
            for key, arr in fields.items():
                d[key] = arr[i, :, j]
            g = d[d["lead"] >= 1].groupby(["ldate", "lead"])
            agg = g.agg(n=("lead", "size"), **{k: (k, "mean") for k in fields if k in ("t2m", "d2m", "u10", "v10")})
            if "tmax6" in fields:
                agg["tmax"] = g["tmax6"].max() - 273.15
            if "tmin6" in fields:
                agg["tmin"] = g["tmin6"].min() - 273.15
            agg = agg[agg["n"] >= 3].reset_index()
            agg["member"] = int(mem) + member_offset
            agg["prov"] = int(prov)
            rows.append(agg)
    out = pd.concat(rows, ignore_index=True)
    out["origin"] = pd.Timestamp(init).normalize()
    out = out.rename(columns={"ldate": "date"})
    out["tmean"] = out["t2m"] - 273.15
    if "d2m" in out:
        out["td_mean"] = out["d2m"] - 273.15
        out["humidex_mean"] = meteo.humidex(out["tmean"], out["d2m"])
    if "u10" in out:
        out["ws_mean"] = meteo.wind_speed(out["u10"], out["v10"])
    if "tmax" not in out:   # open data without max/min: use the extremes of the 6-hourly samples (biased; corrected later)
        out["tmax"] = out["tmean"] + 4.0
        out["tmin"] = out["tmean"] - 4.0
    keep = ["origin", "member", "prov", "date", "lead", "tmean", "tmax", "tmin", "td_mean", "humidex_mean", "ws_mean"]
    return out[[c for c in keep if c in out]]


def download_tigge(cfg, array_index: int | None = None) -> None:
    """One array task per (year, month) of start dates; each start date: pf + cf GRIB -> province rows -> part."""
    from ..data import copernicus as C
    from ..exposure.aggregate import open_grid

    dates = start_dates(cfg)
    groups = sorted({(d.year, d.month) for d in dates})
    sel = [groups[array_index]] if array_index is not None else groups
    man = Manifest(cfg.path("outputs") / "forecast" / "manifest_tigge.json")
    raw = cfg.path("raw") / "tigge"
    parts = cfg.path("outputs") / "forecast" / "_ens_parts"
    for (y, m) in sel:
        for d in [x for x in dates if x.year == y and x.month == m]:
            key = d.strftime("%Y-%m-%d")
            if man.done(key):
                continue
            frames = []
            for kind in list(cfg["sources"]["tigge"].get("types", ["pf", "cf"])):
                target = raw / f"tigge_{key}_{kind}.grib"
                if cfg.synthetic:
                    continue
                C.retrieve(cfg, "ecds", cfg["sources"]["tigge"]["dataset"], tigge_request(cfg, key, kind), target)
                ds = open_grid(target)
                gw = weights.cached(cfg, "tigge", ds["lat"].values, ds["lon"].values)
                frames.append(extract(ds, gw, d, member_offset=0))
                ds.close()
                if not cfg.get_path("storage.keep_raw", False):
                    remove_path(target)
            if cfg.synthetic:
                frames.append(synthetic_ensemble(cfg, [d]))
            df = pd.concat(frames, ignore_index=True)
            atomic_write_parquet(df, parts / f"tigge_{key}.parquet")
            man.mark(key, rows=len(df))
        consolidate(cfg, "tigge")


def download_opendata(cfg, date: pd.Timestamp | None = None) -> Path:
    """Today's (or ``date``'s, if still on the server) 00 UTC ENS from ECMWF open data."""
    from ecmwf.opendata import Client

    from ..exposure.aggregate import open_grid

    date = (date or pd.Timestamp.utcnow().tz_localize(None)).normalize()
    raw = cfg.path("raw") / "opendata"
    raw.mkdir(parents=True, exist_ok=True)
    o = cfg["sources"]["opendata"]
    c = Client(source="ecmwf", model=o.get("model", "ifs"), resol=o.get("resol", "0p25"))
    frames = []
    for typ in ("pf", "cf"):
        target = raw / f"ens_{date:%Y%m%d}_{typ}.grib2"
        steps = list(range(0, 145, 6)) + list(range(150, 361, 6))
        c.retrieve(date=date.strftime("%Y-%m-%d"), time=0, stream="enfo", type=typ, step=steps,
                   param=["2t", "2d", "10u", "10v"], target=str(target))
        ds = open_grid(target)
        n, w, s, e = 44.0, -18.5, 27.5, 4.6
        lat = ds["lat"].values
        ds = ds.sel(lat=slice(n, s) if lat[0] > lat[-1] else slice(s, n), lon=slice(w, e))
        gw = weights.cached(cfg, "opendata", ds["lat"].values, ds["lon"].values)
        frames.append(extract(ds, gw, date))
        ds.close()
        remove_path(target)
    out = cfg.path("outputs") / "forecast" / f"ens_opendata_{date:%Y%m%d}.parquet"
    atomic_write_parquet(pd.concat(frames, ignore_index=True), out)
    return out


def consolidate(cfg, source: str) -> None:
    parts = cfg.path("outputs") / "forecast" / "_ens_parts"
    files = sorted(parts.glob(f"{source}_*.parquet")) if parts.exists() else []
    if not files:
        return
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    for y, g in df.groupby(df["origin"].dt.year):
        dest = cfg.path("outputs") / "forecast" / f"ens_{source}_{y}.parquet"
        if dest.exists():
            old = pd.read_parquet(dest)
            g = pd.concat([old[~old["origin"].isin(g["origin"].unique())], g], ignore_index=True)
        atomic_write_parquet(g.sort_values(["origin", "prov", "member", "lead"]), dest)
    for f in files:
        f.unlink()


def load_ensemble(cfg, source: str = "tigge") -> pd.DataFrame:
    consolidate(cfg, source)
    files = sorted((cfg.path("outputs") / "forecast").glob(f"ens_{source}_*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else pd.DataFrame()


# ------------------------------------------------------------------------------------------------ synthetic
def synthetic_ensemble(cfg, origins: list[pd.Timestamp], members: int | None = None) -> pd.DataFrame:
    """Ensemble = ERA5 truth + lead-dependent warm/cold bias + spread growing with lead (for tests/smoke)."""
    from .. import panel as PN

    members = int(members or cfg["sources"]["tigge"]["members"])
    df = PN.load(cfg, "all", columns=["prov", "date", "tmean", "tmax", "tmin", "td_mean", "humidex_mean", "ws_mean"])
    rng = np.random.default_rng(int(cfg.get("seed", 1)) + int(origins[0].value % 1000))
    out = []
    obs = df.set_index(["prov", "date"]).sort_index()
    for o in origins:
        for prov in df["prov"].unique():
            dates = pd.date_range(o + pd.Timedelta(days=1), o + pd.Timedelta(days=15))
            try:
                ob = obs.loc[prov].reindex(dates)
            except KeyError:
                continue
            leads = np.arange(1, 16)
            sd = 0.6 + 0.28 * leads
            common = rng.normal(0, 1, 15) * sd * 0.5                       # forecast error shared by all members
            for mem in range(members + 1):
                e = common + rng.normal(0, 1, 15) * sd * 0.8 - 0.15 * leads    # spread + a cold bias growing with lead
                out.append(pd.DataFrame({"origin": o, "member": mem, "prov": prov, "date": dates, "lead": leads,
                                         "tmean": ob["tmean"].to_numpy() + e, "tmax": ob["tmax"].to_numpy() + 1.2 * e,
                                         "tmin": ob["tmin"].to_numpy() + 0.8 * e, "td_mean": ob["td_mean"].to_numpy() + 0.5 * e,
                                         "humidex_mean": ob["humidex_mean"].to_numpy() + 1.3 * e, "ws_mean": ob["ws_mean"].to_numpy()}))
    return pd.concat(out, ignore_index=True).dropna(subset=["tmean"])


# ------------------------------------------------------------------------------------------------ bias correction
VARS = ["tmean", "tmax", "tmin", "td_mean", "humidex_mean"]


def bias_correct(ens: pd.DataFrame, obs: pd.DataFrame, method: str = "bc30", n: int = 30,
                 train_end: pd.Timestamp | None = None) -> pd.DataFrame:
    """Return a corrected copy of ``ens``. obs: prov, date, VARS (ERA5)."""
    if method == "none" or not len(ens):
        return ens
    ens = ens.copy()
    o = obs.set_index(["prov", "date"])
    em = ens.groupby(["origin", "prov", "lead", "date"], as_index=False)[[v for v in VARS if v in ens]].mean()
    for v in [v for v in VARS if v in ens]:
        em[f"{v}_obs"] = o[v].reindex(pd.MultiIndex.from_frame(em[["prov", "date"]])).to_numpy()
        em[f"{v}_err"] = em[v] - em[f"{v}_obs"]
    if method.startswith("bc") and method[2:].isdigit():
        # bcN: mean error of the N most recent START DATES whose verification is already observed at origin t
        # (origin <= t - lead days). Works for daily and for sparse (e.g. twice-weekly) start dates.
        n = int(method[2:])
        corr = []
        for (prov, lead), g in em.groupby(["prov", "lead"]):
            g = g.sort_values("origin").drop_duplicates("origin").reset_index(drop=True)
            org = pd.to_datetime(g["origin"]).to_numpy()
            known = np.searchsorted(org, org - np.timedelta64(int(lead), "D"), side="right")   # origins usable at t
            b = {"origin": g["origin"]}
            for v in [v for v in VARS if v in ens]:
                e = g[f"{v}_err"].to_numpy(float)
                ok = np.isfinite(e)
                cs, cn = np.r_[0.0, np.cumsum(np.where(ok, e, 0.0))], np.r_[0, np.cumsum(ok)]
                lo = np.maximum(known - n, 0)
                cnt = cn[known] - cn[lo]
                b[f"{v}_bias"] = np.where(cnt >= max(3, n // 3), (cs[known] - cs[lo]) / np.maximum(cnt, 1), np.nan)
            bb = pd.DataFrame(b)
            bb["prov"], bb["lead"] = prov, lead
            corr.append(bb)
        bias = pd.concat(corr, ignore_index=True)
        ens = ens.merge(bias, on=["origin", "prov", "lead"], how="left")
        for v in [v for v in VARS if v in ens]:
            ens[v] = ens[v] - ens[f"{v}_bias"].fillna(0.0)
        return ens.drop(columns=[c for c in ens.columns if c.endswith("_bias")])
    if method == "qm":
        tr = em if train_end is None else em[em["origin"] <= train_end]
        for v in [v for v in VARS if v in ens]:
            out = np.empty(len(ens))
            for (prov, lead), idx in ens.groupby(["prov", "lead"]).groups.items():
                t = tr[(tr["prov"] == prov) & (tr["lead"] == lead)]
                f, ob = np.sort(t[v].dropna().to_numpy()), np.sort(t[f"{v}_obs"].dropna().to_numpy())
                x = ens.loc[idx, v].to_numpy()
                if len(f) < 20 or len(ob) < 20:
                    out[ens.index.get_indexer(idx)] = x
                    continue
                q = np.interp(x, f, np.linspace(0, 1, len(f)))
                out[ens.index.get_indexer(idx)] = np.quantile(ob, q)
            ens[v] = out
        return ens
    raise ValueError(method)
