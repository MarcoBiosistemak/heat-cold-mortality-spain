"""Optional ground-truth check of the gridded exposures against AEMET stations (AEMET OpenData).

Needs a free API key (https://opendata.aemet.es/centrodedescargas/altaUsuario) in ~/.aemetrc ("key: <token>")
or $HEATMORT_AEMET_KEY; without a key the check is skipped. Per province, the ``stations_per_province``
stations nearest to the population-weighted centroid (synoptic stations preferred) are compared with the
population-weighted ERA5-Land daily mean temperature: bias, RMSE, correlation of daily values and of
anomalies (31-day running mean removed), and agreement on hot days (> P95, Cohen's kappa).
A station measures one point, the exposure averages where people live, so a bias of a few tenths of a degree
is expected (urban stations warmer, airports cooler); the correlation of anomalies is the key number.

API: GET {api}/valores/climatologicos/inventarioestaciones/todasestaciones and
     GET {api}/valores/climatologicos/diarios/datos/fechaini/{YYYY-MM-DD}T00:00:00UTC/fechafin/{...}T23:59:59UTC/estacion/{id}
with header ``api_key``; each answer carries a ``datos`` URL with the JSON (latin-1). At most ~6 months per
request; ~50 requests per minute (HTTP 429 beyond).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..utils import Manifest, atomic_write_parquet, get_logger

log = get_logger("aemet")
RC = "~/.aemetrc"


def api_key() -> str | None:
    k = os.environ.get("HEATMORT_AEMET_KEY")
    if k:
        return k.strip()
    p = Path(os.path.expanduser(RC))
    if p.exists():
        for line in p.read_text().splitlines():
            if line.strip().lower().startswith("key"):
                return line.split(":", 1)[1].strip()
    return None


def dms(s: str) -> float:
    """AEMET '432124N' / '025356W' -> decimal degrees."""
    s = str(s).strip()
    if not s:
        return np.nan
    hemi = s[-1].upper()
    digits = s[:-1]
    deg, mins, secs = float(digits[:-4]), float(digits[-4:-2]), float(digits[-2:])
    v = deg + mins / 60 + secs / 3600
    return -v if hemi in ("W", "S") else v


def num(x) -> float:
    if x is None:
        return np.nan
    s = str(x).strip().replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return np.nan            # "Ip" (inapreciable), "Acum", "Varias"


class Client:
    def __init__(self, cfg, key: str, pause_s: float = 1.3):
        import requests

        self.base = cfg["sources"]["aemet"]["api"].rstrip("/")
        self.key = key
        self.pause = pause_s
        self.s = requests.Session()

    def get(self, path: str, retries: int = 5) -> list:
        url = f"{self.base}/{path.lstrip('/')}"
        for k in range(retries):
            time.sleep(self.pause)
            try:
                r = self.s.get(url, headers={"api_key": self.key, "Accept": "application/json"}, timeout=90)
                if r.status_code == 429:
                    time.sleep(20 * (k + 1))
                    continue
                meta = r.json()
                estado = int(meta.get("estado", r.status_code))
                if estado == 404:
                    return []                       # "No hay datos que satisfagan esos criterios"
                if estado == 401:
                    raise PermissionError("AEMET rejected the API key (estado 401)")
                if estado != 200 or not meta.get("datos"):
                    raise RuntimeError(f"AEMET estado {estado}: {meta.get('descripcion')}")
                time.sleep(self.pause)
                d = self.s.get(meta["datos"], timeout=120)
                if d.status_code == 429:
                    time.sleep(20 * (k + 1))
                    continue
                return json.loads(d.content.decode("latin-1"))
            except PermissionError:
                raise
            except Exception as e:  # noqa: BLE001
                if k == retries - 1:
                    raise
                log.info("AEMET retry %d (%s)", k + 1, str(e)[:120])
                time.sleep(5 * (k + 1))
        return []


def inventory(client: Client) -> pd.DataFrame:
    js = client.get("valores/climatologicos/inventarioestaciones/todasestaciones")
    df = pd.DataFrame(js)
    df["lat"] = df["latitud"].map(dms)
    df["lon"] = df["longitud"].map(dms)
    df["altitud"] = pd.to_numeric(df.get("altitud"), errors="coerce")
    df["synop"] = df.get("indsinop", pd.Series("", index=df.index)).fillna("").astype(str).str.len() > 0
    return df[["indicativo", "nombre", "provincia", "altitud", "lat", "lon", "synop"]]


def select_stations(cfg, inv: pd.DataFrame, n: int) -> pd.DataFrame:
    """Province by point-in-polygon (independent of AEMET's province names); n nearest to the
    population-weighted centroid, synoptic stations first."""
    from .static import assign_provinces

    inv = inv[np.isfinite(inv["lat"]) & np.isfinite(inv["lon"])].copy()
    inv["prov"] = assign_provinces(cfg, inv["lon"].to_numpy(), inv["lat"].to_numpy())
    pts = pd.read_parquet(cfg.path("interim") / "pop_points.parquet")
    cen = pts.groupby("prov").apply(lambda g: pd.Series({"clat": np.average(g["lat"], weights=g["pop"]),
                                                         "clon": np.average(g["lon"], weights=g["pop"])}), include_groups=False)
    out = []
    for p in cfg.provinces():
        cand = inv[inv["prov"] == p]
        if cand.empty or p not in cen.index:
            continue
        c = cen.loc[p]
        dist = np.hypot(cand["lat"] - c["clat"], (cand["lon"] - c["clon"]) * np.cos(np.radians(c["clat"]))) * 111.2
        cand = cand.assign(dist_km=dist.to_numpy()).sort_values(["synop", "dist_km"], ascending=[False, True])
        out.append(cand.head(n))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def chunks(years: list[int], months: int) -> list[tuple[str, str]]:
    out = []
    for y in years:
        start = pd.Timestamp(f"{y}-01-01")
        while start.year == y:
            end = min(start + pd.DateOffset(months=months) - pd.Timedelta(days=1), pd.Timestamp(f"{y}-12-31"))
            out.append((start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")))
            start = end + pd.Timedelta(days=1)
    return out


def download(cfg, client: Client | None = None) -> Path | None:
    """Daily tmed/tmax/tmin of the selected stations -> interim/aemet_daily.parquet (resumable)."""
    key = api_key()
    if client is None:
        if not key:
            log.info("AEMET check skipped: no API key in %s or $HEATMORT_AEMET_KEY", RC)
            return None
        client = Client(cfg, key)
    interim = cfg.path("interim")
    out = interim / "aemet_daily.parquet"
    st_f = interim / "aemet_stations.parquet"
    if st_f.exists():
        st = pd.read_parquet(st_f)
    else:
        st = select_stations(cfg, inventory(client), int(cfg.get_path("sources.aemet.stations_per_province", 2)))
        atomic_write_parquet(st, st_f)
    man = Manifest(interim / "manifest_aemet.json")
    frames = [pd.read_parquet(out)] if out.exists() else []
    years = [y for y in cfg.get_path("sources.aemet.years", [2018, 2019]) if int(cfg["years"]["start"]) <= y <= int(cfg["years"]["end"])]
    new = 0
    for _, s in st.iterrows():
        for a, b in chunks(years, int(cfg.get_path("sources.aemet.chunk_months", 6))):
            k = f"{s['indicativo']}:{a}"
            if man.done(k):
                continue
            js = client.get(f"valores/climatologicos/diarios/datos/fechaini/{a}T00:00:00UTC/fechafin/{b}T23:59:59UTC/estacion/{s['indicativo']}")
            if js:
                d = pd.DataFrame(js)
                frames.append(pd.DataFrame({"indicativo": s["indicativo"], "prov": int(s["prov"]),
                                            "date": pd.to_datetime(d["fecha"]),
                                            "tmed": d.get("tmed", pd.Series(dtype=str)).map(num),
                                            "tmax": d.get("tmax", pd.Series(dtype=str)).map(num),
                                            "tmin": d.get("tmin", pd.Series(dtype=str)).map(num)}))
            man.mark(k, rows=len(js))
            new += 1
            if new % 40 == 0 and frames:        # checkpoint
                atomic_write_parquet(pd.concat(frames, ignore_index=True).drop_duplicates(["indicativo", "date"]), out)
    if frames:
        atomic_write_parquet(pd.concat(frames, ignore_index=True).drop_duplicates(["indicativo", "date"]), out)
    return out if out.exists() else None


def kappa(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    po = np.mean(a == b)
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else np.nan


def compare(cfg, exposures: pd.DataFrame) -> pd.DataFrame | None:
    """Province-level comparison of the station mean with the population-weighted exposure."""
    f = cfg.path("interim") / "aemet_daily.parquet"
    if not f.exists():
        return None
    st = pd.read_parquet(f)
    sm = st.groupby(["prov", "date"], as_index=False).agg(tmed_station=("tmed", "mean"), n_stations=("tmed", "count"))
    m = sm.merge(exposures[["prov", "date", "tmean"]], on=["prov", "date"], how="inner").dropna(subset=["tmed_station", "tmean"])
    rows = []
    for p, g in m.groupby("prov"):
        if len(g) < 60:
            continue
        g = g.sort_values("date")
        d = g["tmean"] - g["tmed_station"]
        an_e = g["tmean"] - g["tmean"].rolling(31, center=True, min_periods=10).mean()
        an_s = g["tmed_station"] - g["tmed_station"].rolling(31, center=True, min_periods=10).mean()
        ok = an_e.notna() & an_s.notna()
        hot_e = g["tmean"] > g["tmean"].quantile(0.95)
        hot_s = g["tmed_station"] > g["tmed_station"].quantile(0.95)
        rows.append({"prov": int(p), "days": len(g), "bias_exposure_minus_station": float(d.mean()),
                     "rmse": float(np.sqrt((d ** 2).mean())), "r_daily": float(np.corrcoef(g["tmean"], g["tmed_station"])[0, 1]),
                     "r_anomaly": float(np.corrcoef(an_e[ok], an_s[ok])[0, 1]) if ok.sum() > 30 else np.nan,
                     "kappa_hot_p95": kappa(hot_e.to_numpy(), hot_s.to_numpy())})
    return pd.DataFrame(rows) if rows else None
