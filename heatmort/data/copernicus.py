"""Copernicus downloads (CDS: ERA5-Land, ERA5, UTCI; ADS: CAMS; ECDS: TIGGE) via ``cdsapi``.

* Credentials: ~/.cdsapirc (CDS), ~/.adsapirc (ADS), ~/.ecdsapirc (ECDS); each holds "url:" and "key:".
  Environment variables HEATMORT_CDS_KEY / HEATMORT_ADS_KEY / HEATMORT_ECDS_KEY override the files.
* Idempotent and resumable: every chunk (dataset × box × year × month) is recorded in a manifest once its
  aggregation has been written, so reruns skip it; partial downloads are written to ``.part`` files.
* Polite: requests are issued sequentially per task (array tasks parallelise across years); failures are
  retried with back-off; the CDS queue itself rate-limits per user.
"""
from __future__ import annotations

import calendar
import os
import time
import zipfile
from pathlib import Path

from ..utils import get_logger

log = get_logger("copernicus")

RC_FILES = {"cds": "~/.cdsapirc", "ads": "~/.adsapirc", "ecds": "~/.ecdsapirc"}
ENV_KEYS = {"cds": "HEATMORT_CDS_KEY", "ads": "HEATMORT_ADS_KEY", "ecds": "HEATMORT_ECDS_KEY"}


def _read_rc(path: str) -> dict:
    p = Path(os.path.expanduser(path))
    out: dict = {}
    if p.exists():
        for line in p.read_text().splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                out[k.strip()] = v.strip()
    return out


def credentials(cfg, store: str) -> tuple[str, str]:
    url = cfg["sources"]["copernicus"][f"{store}_url"]
    rc = _read_rc(RC_FILES[store])
    key = os.environ.get(ENV_KEYS[store]) or rc.get("key")
    if not key and store != "cds":  # the same personal token works for all stores
        key = os.environ.get(ENV_KEYS["cds"]) or _read_rc(RC_FILES["cds"]).get("key")
    if not key:
        raise RuntimeError(f"no API key for {store}: create {RC_FILES[store]} with 'url: {url}' and 'key: <token>' "
                           "(see docs/RUNNING.md)")
    return rc.get("url", url) if store != "cds" else url, key


def client(cfg, store: str):
    import cdsapi

    url, key = credentials(cfg, store)
    return cdsapi.Client(url=url, key=key, quiet=True, progress=False, retry_max=10, sleep_max=120)


def month_days(year: int, month: int) -> list[str]:
    return [f"{d:02d}" for d in range(1, calendar.monthrange(year, month)[1] + 1)]


HOURS = [f"{h:02d}:00" for h in range(24)]


def era5land_request(cfg, year: int, month: int, box: list[float]) -> dict:
    return {"variable": list(cfg["sources"]["era5land"]["variables"]), "year": str(year), "month": f"{month:02d}",
            "day": month_days(year, month), "time": HOURS, "data_format": "netcdf",
            "download_format": "unarchived", "area": list(box)}


def era5_request(cfg, year: int, month: int, box: list[float]) -> dict:
    r = era5land_request(cfg, year, month, box)
    r["variable"] = list(cfg["sources"]["era5"]["variables"])
    r["product_type"] = ["reanalysis"]
    return r


def utci_request(cfg, year: int, month: int, box: list[float]) -> dict:
    u = cfg["sources"]["utci"]
    return {"variable": ["universal_thermal_climate_index"], "version": u["version"],
            "product_type": u["product_type"], "year": [str(year)], "month": [f"{month:02d}"],
            "day": month_days(year, month), "area": list(box)}


def cams_request(cfg, year: int, month: int, with_area: bool) -> dict:
    c = cfg["sources"]["cams"]
    typ = c.get("type_validated", "validated_reanalysis") if year <= int(c["validated_until"]) \
        else c.get("type_interim", "interim_reanalysis")
    r = {"variable": list(c["variables"]), "model": [c["model"]], "level": [str(c["level"])], "type": [typ],
         "year": [str(year)], "month": [f"{month:02d}"]}
    if with_area:
        r["area"] = list(c["area"])
    return r


INVALID_MARKERS = ("invalid request", "request is not valid", "not valid", "no data", "does not exist",
                   "not available for", "missing/incompatible", "constraints")


def is_invalid_request(msg: str) -> bool:
    m = str(msg).lower()
    return any(k in m for k in INVALID_MARKERS) and "licen" not in m


def retrieve(cfg, store: str, dataset: str, request: dict, target: str | Path) -> Path:
    """One cdsapi retrieval with retries; writes atomically to ``target``."""
    target = Path(target)
    if target.exists() and target.stat().st_size > 0:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    tries = int(cfg["sources"]["copernicus"].get("retry", 4))
    wait = float(cfg["sources"]["copernicus"].get("retry_wait_s", 120))
    tmp = target.with_name("." + target.name + ".part")
    last = None
    for attempt in range(1, tries + 1):
        try:
            c = client(cfg, store)
            log.info("%s %s -> %s", store.upper(), dataset, target.name)
            c.retrieve(dataset, request, str(tmp))
            os.replace(tmp, target)
            return target
        except Exception as e:  # noqa: BLE001
            last = e
            msg = str(e)
            log.warning("%s retrieve failed (attempt %d/%d): %s", dataset, attempt, tries, msg[:400])
            if tmp.exists():
                tmp.unlink()
            if any(s in msg.lower() for s in ("licence", "license", "not accepted", "required licences")):
                raise RuntimeError(f"accept the licence of {dataset} on the {store.upper()} website first: {msg}") from e
            if is_invalid_request(msg):           # retrying cannot help (e.g. a GCM without this experiment)
                raise RuntimeError(f"{dataset}: invalid request: {msg}") from e
            if attempt < tries:
                time.sleep(wait * attempt)
    raise RuntimeError(f"{dataset}: giving up after {tries} attempts: {last}")


def unpack_netcdfs(path: Path) -> list[Path]:
    """CDS/ADS may return a zip of NetCDF files; extract next to it and return the .nc paths."""
    if not zipfile.is_zipfile(path):
        return [path]
    out_dir = path.with_suffix("")
    out_dir.mkdir(exist_ok=True)
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.endswith((".nc", ".nc4", ".netcdf"))]
        z.extractall(out_dir, members=names)
    return [out_dir / n for n in names]
