"""`heatmort check`: environment, credentials (never printed), endpoints, storage — one table, exit 1 on a hard fail."""
from __future__ import annotations

import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .utils import get_logger

log = get_logger("checks")
CORE = ["numpy", "pandas", "pyarrow", "scipy", "statsmodels", "sklearn", "yaml", "holidays", "matplotlib"]
GEO = ["xarray", "netCDF4", "shapely", "rasterio", "cdsapi", "cfgrib", "cftime"]
ML = ["lightgbm", "xgboost", "interpret", "flaml"]
DL = ["torch", "neuralforecast"]
ENDPOINTS = {"CDS": "https://cds.climate.copernicus.eu", "ADS": "https://ads.atmosphere.copernicus.eu",
             "ECDS (TIGGE)": "https://ecds.ecmwf.int", "MoMo": "https://momo.isciii.es/panel_momo/",
             "INE": "https://servicios.ine.es", "GISCO": "https://gisco-services.ec.europa.eu",
             "GHSL": "https://jeodpp.jrc.ec.europa.eu", "ECMWF open data": "https://data.ecmwf.int/forecasts/",
             "Census grid (Eurostat)": "https://gisco-services.ec.europa.eu/census/2021/",
             "ISCIII COVID": "https://cnecovid.isciii.es/covid19/resources/casos_hosp_uci_def_sexo_edad_provres.csv",
             "ETOPO (NOAA ERDDAP)": "https://oceanwatch.pfeg.noaa.gov/noaa_wide/erddap/griddap/ETOPO_2022_v1_30s.das",
             "AEMET OpenData (optional)": "https://opendata.aemet.es/"}


def _ver(mod: str) -> str:
    try:
        m = importlib.import_module(mod)
        return str(getattr(m, "__version__", "ok"))
    except Exception as e:  # noqa: BLE001
        return f"MISSING ({type(e).__name__})"


def eurostat_projection_check(cfg) -> tuple[str, str, bool]:
    """One small Eurostat API query (Bizkaia, all projected years) parsed exactly as the projections step does:
    confirms the dataset code, its dimensions and the age bands before the full run."""
    import requests

    from .data import static as S
    from .projections import demography as D

    code = (cfg.get_path("projections.demography.datasets", ["proj_25rp5"]) or ["proj_25rp5"])[0]
    name = f"Eurostat {code} (population projections)"
    try:
        r = requests.get(D.API.format(code=code), params=[("format", "JSON"), ("lang", "EN"), ("geo", "ES213")], timeout=60)
        r.raise_for_status()
        d = D.parse(S.parse_jsonstat(r.json()))
        a = d[(d["sex"] == "all") & ~((d["age_lo"] == 0) & (d["age_hi"] == 200))]
        ok = (48 in set(d["prov"])) and a["age_hi"].max() == 200 and d["year"].max() >= 2100
        return (name, f"{d['year'].min()}-{d['year'].max()}, {a[['age_lo', 'age_hi']].drop_duplicates().shape[0]} age bands, "
                      f"Bizkaia 2050 = {a[a['year'] == 2050]['pop'].sum():,.0f}", bool(ok))
    except Exception as e:  # noqa: BLE001
        return (name, f"FAIL {type(e).__name__}: {str(e)[:120]} (projections fall back to fixed demography)", False)


def env(cfg, network: bool = True) -> bool:
    rows = []
    hard_fail = False
    rows.append(("python", sys.version.split()[0], sys.version_info[:2] >= (3, 10)))
    for group, mods, hard in (("core", CORE, True), ("geo", GEO, True), ("ml", ML, True), ("dl (GPU jobs)", DL, False)):
        for m in mods:
            v = _ver(m)
            ok = not v.startswith("MISSING")
            rows.append((f"{group}: {m}", v, ok))
            hard_fail |= hard and not ok
    try:
        import torch

        rows.append(("torch CUDA", f"available={torch.cuda.is_available()} "
                                   f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''}", True))
    except Exception:  # noqa: BLE001
        pass
    from .models.dlnm import r_available

    r = r_available()
    rows.append(("R + dlnm + mixmeta", "ok" if r else "missing (Python mirror will be used)", r))
    if shutil.which("Rscript"):
        out = subprocess.run(["Rscript", "-e", "cat(as.character(getRversion()), if (requireNamespace('dlnm',quietly=TRUE)) as.character(packageVersion('dlnm')) else 'no-dlnm', if (requireNamespace('INLA',quietly=TRUE)) 'INLA' else 'no-INLA')"],
                             capture_output=True, text=True, timeout=120)
        rows.append(("R versions", out.stdout.strip(), True))
    from .data.copernicus import RC_FILES

    for store, f in RC_FILES.items():
        p = Path(os.path.expanduser(f))
        has = p.exists() and "key" in p.read_text()
        rows.append((f"credentials {store} ({f})", "present" if has else "absent", has or store != "cds"))
    from .data.aemet import RC as AEMET_RC, api_key

    rows.append((f"credentials aemet ({AEMET_RC}, optional)", "present" if api_key() else "absent (station check skipped)", True))
    rows.append(("site profile", f"{os.environ.get('HM_SITE', 'n/a')} | max_files {cfg.get_path('storage.max_files', '')}", True))
    if network:
        import requests

        for name, url in ENDPOINTS.items():
            try:
                code = requests.head(url, timeout=15, allow_redirects=True).status_code
                if code in (403, 405):          # some servers refuse HEAD: retry with a 1-byte GET
                    code = requests.get(url, timeout=15, headers={"Range": "bytes=0-0"}, stream=True).status_code
                rows.append((f"reach {name}", str(code), code < 400))
            except Exception as e:  # noqa: BLE001
                rows.append((f"reach {name}", f"FAIL {type(e).__name__}", False))
        rows.append(eurostat_projection_check(cfg))
    root = Path(cfg["paths"]["data_root"])
    try:
        root.mkdir(parents=True, exist_ok=True)
        (root / ".write_test").write_text("ok")
        (root / ".write_test").unlink()
        rows.append(("data_root writable", str(root), True))
    except Exception as e:  # noqa: BLE001
        rows.append(("data_root writable", f"{root}: {e}", False))
        hard_fail = True
    from . import storage

    q = storage.beegfs_quota(root)
    if q:
        rows.append(("beegfs quota", q.splitlines()[-1] if q.splitlines() else q, True))
    width = max(len(r[0]) for r in rows)
    for name, val, ok in rows:
        print(f"{'OK  ' if ok else 'WARN'} {name:<{width}}  {val}")
    print("RESULT:", "FAIL" if hard_fail else "PASS")
    return not hard_fail
