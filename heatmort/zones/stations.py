"""Validate the zone analysis against AEMET weather stations.

The official thresholds were derived from station maxima; our zone maxima come from ERA5-Land (0.1°, about 9 km)
weighted by where people live. This module downloads daily station maxima (AEMET OpenData, free API key), assigns each
station to its Meteoalerta zone, and repeats the zone analysis on station temperature:

  1. agreement: mean difference (ERA5-Land zone maximum - station maximum) and correlation, May-September 2015-2019;
  2. where the official threshold falls in the station distribution (percentile) versus in ERA5-Land;
  3. the pre-alert and alert tiers recomputed on station maxima, and the alert rules re-evaluated on 2023-2026
     with the same code and the same model-independent outcomes as the main analysis.

Zone station series: mean of the zone's synoptic (principal) stations when it has any, otherwise of all its stations
with at least 80% of May-September days in 2015-2019.

    export AEMET_API_KEY=...  (or a file ~/.aemet_api_key, chmod 600)
    heatmort extend --part stations-download   (about 20-40 minutes; resumable)
    heatmort extend --part stations-eval       -> outputs/zones/station_*.parquet
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .. import panel as PN
from ..epi import risk
from ..utils import atomic_write_parquet, get_logger
from . import exposure as ZE
from . import meteoalerta as MA
from . import thresholds as TH

log = get_logger("zones.stations")
API = "https://opendata.aemet.es/opendata/api"


def api_key() -> str:
    k = os.environ.get("AEMET_API_KEY", "").strip()
    f = Path.home() / ".aemet_api_key"
    if not k and f.exists():
        k = f.read_text(encoding="utf-8").strip()
    if not k:
        raise RuntimeError("no AEMET API key: request one at https://opendata.aemet.es/centrodedescargas/altaUsuario and "
                           "save it to ~/.aemet_api_key (chmod 600) or export AEMET_API_KEY")
    return k


def _get(session, path: str, key: str, max_tries: int = 6):
    """Two-step AEMET call: the API answers with a temporary URL ('datos') that holds the data."""
    for i in range(max_tries):
        try:
            r = session.get(API + path, headers={"api_key": key, "cache-control": "no-cache"}, timeout=120)
            if r.status_code == 429:
                time.sleep(65)
                continue
            meta = r.json()
            st = int(meta.get("estado", r.status_code))
            if st == 404:
                return []
            if st == 401:
                raise RuntimeError("AEMET rejected the API key (401)")
            if st != 200 or "datos" not in meta:
                time.sleep(10 * (i + 1))
                continue
            time.sleep(1.3)                                    # stay under ~50 requests per minute
            d = session.get(meta["datos"], timeout=300)
            if d.status_code == 429:
                time.sleep(65)
                continue
            return json.loads(d.content.decode("latin-1"))
        except (ValueError, OSError) as e:
            log.warning("AEMET %s: %s (retry %d)", path[:60], e, i + 1)
            time.sleep(15 * (i + 1))
    raise RuntimeError(f"AEMET request failed: {path}")


def _dms(s: str) -> float:
    s = str(s).strip()
    hemi, num = s[-1], s[:-1]
    deg = int(num[:-4])
    v = deg + int(num[-4:-2]) / 60 + int(num[-2:]) / 3600
    return -v if hemi in "SW" else v


def _num(v) -> float:
    try:
        return float(str(v).replace(",", "."))
    except (TypeError, ValueError):
        return np.nan


def sdir(cfg) -> Path:
    d = Path(cfg.path("raw")) / "stations"
    d.mkdir(parents=True, exist_ok=True)
    return d


def download(cfg) -> None:
    import requests

    key = api_key()
    s = requests.Session()
    d = sdir(cfg)
    inv_f = d / "inventory.json"
    if not inv_f.exists():
        inv = _get(s, "/valores/climatologicos/inventarioestaciones/todasestaciones", key)
        inv_f.write_text(json.dumps(inv), encoding="utf-8")
        log.info("AEMET inventory: %d stations", len(inv))
    start = pd.Timestamp(str(cfg.get_path("zones.stations_start", "2015-01-01")))
    end = pd.Timestamp(str(cfg.get_path("zones.stations_end", "2026-09-30")))
    chunk = int(cfg.get_path("zones.stations_chunk_days", 10))
    t = start
    n = 0
    while t <= end:
        e = min(t + pd.Timedelta(days=chunk - 1), end)
        f = d / f"daily_{t:%Y%m%d}.json"
        if not f.exists():
            path = (f"/valores/climatologicos/diarios/datos/fechaini/{t:%Y-%m-%d}T00:00:00UTC/"
                    f"fechafin/{e:%Y-%m-%d}T23:59:59UTC/todasestaciones")
            rows = _get(s, path, key)
            f.write_text(json.dumps([{k: r.get(k) for k in ("fecha", "indicativo", "tmax", "tmin", "tmed")} for r in rows]),
                         encoding="utf-8")
            n += 1
            if n % 20 == 0:
                log.info("AEMET daily data: up to %s", e.date())
        t = e + pd.Timedelta(days=1)
    log.info("AEMET daily data complete (%s to %s)", start.date(), end.date())


def stations_table(cfg) -> pd.DataFrame:
    inv = json.loads((sdir(cfg) / "inventory.json").read_text(encoding="utf-8"))
    st = pd.DataFrame(inv)
    st["lat"] = st["latitud"].map(_dms)
    st["lon"] = st["longitud"].map(_dms)
    st["alt"] = st["altitud"].map(_num)
    st["synop"] = st.get("indsinop", pd.Series("", index=st.index)).fillna("").astype(str).str.strip() != ""
    pts = MA.build_zone_points(cfg)
    from scipy.spatial import cKDTree

    tree = cKDTree(np.column_stack([pts["lon"].to_numpy(float), pts["lat"].to_numpy(float)]))
    dist, j = tree.query(np.column_stack([st["lon"], st["lat"]]))
    st["zone_code"] = pts["zone_code"].to_numpy()[j].astype(int)
    st["prov"] = pts["prov"].to_numpy()[j].astype(int)
    st["dist_km"] = dist * 111.0
    st = st[st["dist_km"] <= 10]                          # stations far from any inhabited cell (offshore, peaks)
    return st[["indicativo", "nombre", "lat", "lon", "alt", "synop", "zone_code", "prov", "dist_km"]]


def station_daily(cfg) -> pd.DataFrame:
    parts = []
    for f in sorted(sdir(cfg).glob("daily_*.json")):
        rows = json.loads(f.read_text(encoding="utf-8"))
        if rows:
            parts.append(pd.DataFrame(rows))
    d = pd.concat(parts, ignore_index=True)
    d["date"] = pd.to_datetime(d["fecha"])
    for c in ("tmax", "tmin", "tmed"):
        d[c] = d[c].map(_num)
    return d[["indicativo", "date", "tmax", "tmin", "tmed"]].drop_duplicates(["indicativo", "date"])


def zone_station_daily(cfg, st: pd.DataFrame, sd: pd.DataFrame, last_train: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    sd = sd.merge(st, on="indicativo", how="inner")
    summer_tr = sd["date"].dt.month.isin([5, 6, 7, 8, 9]) & (sd["date"].dt.year <= last_train) & (sd["date"].dt.year >= 2015)
    n_days = 153 * len(range(2015, last_train + 1))
    comp = sd[summer_tr & sd["tmax"].notna()].groupby("indicativo").size() / n_days
    good = comp[comp >= 0.8].index
    sd = sd[sd["indicativo"].isin(good)]
    use = []
    for z, g in sd.groupby("zone_code"):
        syn = g[g["synop"]]
        use.append(syn if len(syn) else g)
    sd = pd.concat(use) if use else sd.iloc[0:0]
    zs = sd.groupby(["zone_code", "prov", "date"], as_index=False).agg(tmax=("tmax", "mean"), n_stations=("indicativo", "nunique"))
    info = sd.drop_duplicates("indicativo").groupby("zone_code").agg(n_stations=("indicativo", "nunique"),
                                                                    synoptic=("synop", "any"),
                                                                    stations=("nombre", lambda s: "; ".join(sorted(map(str, s))[:6])))
    return zs, info.reset_index()


def evaluate(cfg) -> dict[str, pd.DataFrame]:
    od = ZE.out_dir(cfg)
    last = int(cfg.get_path("zones.train_last_year", 2019))
    st = stations_table(cfg)
    zs, info = zone_station_daily(cfg, st, station_daily(cfg), last)
    zd = pd.read_parquet(od / "zone_daily.parquet")
    tz_era = pd.read_parquet(od / "zone_tiers.parquet")
    # 1-2. agreement and where the official threshold falls
    m = zd[["zone_code", "date", "tmax"]].merge(zs[["zone_code", "date", "tmax"]], on=["zone_code", "date"], suffixes=("_era5", "_station"))
    m = m[m["date"].dt.month.isin([5, 6, 7, 8, 9]) & (m["date"].dt.year <= last)]
    off = tz_era.set_index("zone_code")["official"]
    rows = []
    for z, g in m.groupby("zone_code"):
        c = off.get(z, np.nan)
        rows.append({"zone_code": z, "n_days": len(g), "mean_diff_era5_minus_station": float((g["tmax_era5"] - g["tmax_station"]).mean()),
                     "corr": float(g[["tmax_era5", "tmax_station"]].corr().iloc[0, 1]) if len(g) > 10 else np.nan,
                     "diff_p95": float(np.percentile(g["tmax_era5"], 95) - np.percentile(g["tmax_station"], 95)),
                     "official": c, "pct_official_era5": float((g["tmax_era5"] < c).mean() * 100) if np.isfinite(c) else np.nan,
                     "pct_official_station": float((g["tmax_station"] < c).mean() * 100) if np.isfinite(c) else np.nan})
    agree = pd.DataFrame(rows).merge(info, on="zone_code", how="left").merge(
        tz_era[["zone_code", "zone_name", "prov", "pop", "prealert", "alert", "p95"]], on="zone_code", how="left")
    # 3. tiers and rules on station temperature
    pan = PN.load(cfg, "all", columns=["prov", "date", "tmean", "tmax", "deaths", "base", "use"])
    pan["prov"] = pan["prov"].astype(int)
    bt = TH.training_blup(cfg)
    bfull = risk.load_blup(cfg)
    bfull = bfull[bfull["subgroup"] == "all"].set_index("prov")
    zdz = zs.rename(columns={"n_stations": "n_st"})[["zone_code", "prov", "date", "tmax"]]
    tz_st = TH.tiers(cfg, zdz, pan, bt, dict(zip(tz_era["zone_code"], tz_era["official"])))
    rules = ["official", "prealert", "alert", "p95"]
    rd = TH.rule_daily(cfg, zdz, tz_st, rules)
    d_dir, eng = risk.engine_dir(cfg)
    dan = pd.read_parquet(d_dir / f"daily_{eng}.parquet")
    dan = dan[dan["subgroup"] == "all"][["prov", "date", "an_heat"]].assign(prov=lambda d: d["prov"].astype(int))
    ev = TH.evaluate(cfg, rd, pan, dan, bfull, rules)
    sm = TH.summary(ev, list(cfg["basque"]["provinces"]))
    cover = tz_era.assign(has_station=tz_era["zone_code"].isin(zs["zone_code"].unique()))
    log.info("stations: %d zones with a station series (%.0f%% of residents); median ERA5-Land minus station Tmax %.2f °C; "
             "official threshold at median P%.1f (stations) vs P%.1f (ERA5-Land)", int(cover["has_station"].sum()),
             100 * cover.loc[cover["has_station"], "pop"].sum() / cover["pop"].sum(), agree["mean_diff_era5_minus_station"].median(),
             agree["pct_official_station"].median(), agree["pct_official_era5"].median())
    res = {"station_list": st, "station_agreement": agree, "station_zone_tiers": tz_st, "station_rule_daily": rd,
           "station_rule_eval": ev, "station_rule_summary": sm}
    for k, v in res.items():
        atomic_write_parquet(v, od / f"{k}.parquet")
    return res
