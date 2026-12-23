"""Synthetic data with the REAL file layouts (used by --synthetic, the smoke run and the tests).

* ERA5-Land / ERA5 / UTCI / CAMS monthly NetCDF chunks (new-CDS layout: valid_time, latitude descending,
  longitude; variables t2m, d2m, u10, v10 / utci / o3_conc ...). The weather is a deterministic function of
  time, so consecutive months join seamlessly, and includes heatwaves, cold spells, south-wind (foehn)
  bursts and galerna drops for the Basque provinces.
* GISCO-like province polygons and a GHSL-like 30" population GeoTIFF.
* A MoMo CSV with the exact header, quoting, UTF-8 names, overlapping age groups, non-integer observed
  deaths, and MoMo-like baseline/attribution columns, generated from a KNOWN temperature–mortality truth
  (written to interim/synthetic_truth.parquet so tests can check bias against the truth).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import provinces as P
from .utils import atomic_write_parquet, get_logger

log = get_logger("synthetic")
RES = {"era5land": 0.1, "era5": 0.25, "utci": 0.25, "cams": 0.1}
_PERIODS = np.array([3.3, 5.1, 7.9, 11.7, 19.0, 31.0, 53.0])


def _phases(seed: int, n: int) -> np.ndarray:
    return np.random.default_rng(seed).uniform(0, 2 * np.pi, n)


def daily_anomaly(days: np.ndarray, seed: int = 7, scale: float = 3.2) -> np.ndarray:
    """Smooth synoptic temperature anomaly (°C) — deterministic in absolute day number."""
    ph = _phases(seed, len(_PERIODS))
    amp = scale * np.array([0.35, 0.45, 0.55, 0.5, 0.45, 0.35, 0.3])
    a = sum(amp[k] * np.sin(2 * np.pi * days / _PERIODS[k] + ph[k]) for k in range(len(_PERIODS)))
    # occasional heatwaves (+) and cold spells (−): bumps every ~41 / ~67 days
    hw = 5.0 * np.exp(-0.5 * ((days % 41.0) - 20.0) ** 2 / 2.5 ** 2) * (np.sin(days / 23.0 + ph[0]) > 0.3)
    cs = -4.5 * np.exp(-0.5 * ((days % 67.0) - 30.0) ** 2 / 3.0 ** 2) * (np.sin(days / 29.0 + ph[1]) > 0.2)
    return a + hw + cs


def temperature_field(times: pd.DatetimeIndex, lat: np.ndarray, lon: np.ndarray, seed: int = 7) -> np.ndarray:
    """2-m temperature (K), shape (time, lat, lon)."""
    t = times.values.astype("datetime64[h]").astype(np.int64)
    days = t / 24.0
    doy = times.dayofyear.values
    hour_utc = times.hour.values
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    coast = np.clip(1.0 - np.abs(LA - 41.0) / 4.0, 0, 1) * 0 + (LA > 42.8) * 1.0   # Cantabrian coast is milder
    mean = 16.5 - 0.75 * (LA - 40.0) - 2.0 * coast
    amp_season = 8.5 - 2.5 * coast
    seas = -np.cos(2 * np.pi * (doy - 20) / 365.25)[:, None, None] * amp_season[None]
    local_hour = (hour_utc[:, None, None] + LO[None] / 15.0) % 24
    diurnal = (5.5 - 2.0 * coast[None]) * np.cos(2 * np.pi * (local_hour - 15.0) / 24.0)
    anom = daily_anomaly(days, seed)[:, None, None] * (1.0 + 0.1 * np.sin(LO[None] / 3.0))
    spatial_noise = 0.4 * np.sin(LA[None] * 7.0) * np.cos(LO[None] * 5.0)
    return 273.15 + mean[None] + seas + diurnal + anom + spatial_noise


def wind_fields(times: pd.DatetimeIndex, lat: np.ndarray, lon: np.ndarray, seed: int = 11):
    days = times.values.astype("datetime64[h]").astype(np.int64) / 24.0
    ph = _phases(seed, 6)
    u = 2.0 * np.sin(2 * np.pi * days / 4.3 + ph[0]) + 1.0 * np.sin(2 * np.pi * days / 9.1 + ph[1])
    v = 2.0 * np.sin(2 * np.pi * days / 5.7 + ph[2]) + 1.0 * np.cos(2 * np.pi * days / 13.0 + ph[3])
    # south-wind (foehn) bursts every ~37 days, ending abruptly (galerna: wind turns NW, sharp cooling)
    phase = days % 37.0
    burst = np.where(phase < 18.75, np.exp(-0.5 * (phase - 18.25) ** 2 / 0.6 ** 2), 0.0)   # ends ~18 UTC
    after = (phase >= 18.75) & (phase < 19.5)
    v = v + 7.0 * burst - 4.0 * after
    u = u + 4.0 * after
    shape = (len(times), len(lat), len(lon))
    return np.broadcast_to(u[:, None, None], shape).copy(), np.broadcast_to(v[:, None, None], shape).copy(), burst


def write_synthetic_grid(cfg, source: str, year: int, month: int, box: list[float], target: Path) -> Path:
    import xarray as xr

    res = RES[source]
    n, w, s, e = box
    lat = np.round(np.arange(n, s - 1e-9, -res), 4)
    lon = np.round(np.arange(w, e + 1e-9, res), 4)
    start = pd.Timestamp(year=year, month=month, day=1)
    times = pd.date_range(start, start + pd.offsets.MonthEnd(0) + pd.Timedelta(hours=23), freq="h")
    seed = int(cfg.get("seed", 7)) % 1000
    T = temperature_field(times, lat, lon, seed)
    u, v, burst = wind_fields(times, lat, lon, seed + 4)
    T = T + 8.0 * burst[:, None, None] * (lat[None, :, None] > 42.8)        # foehn warming on the north coast
    days = times.values.astype("datetime64[h]").astype(np.int64) / 24.0
    depression = 4.0 + 6.0 * (lat[None, :, None] < 42.8) * (1 + np.cos(2 * np.pi * (times.dayofyear.values[:, None, None] - 200) / 365.25)) / 2
    depression = depression + 8.0 * burst[:, None, None]
    D = T - depression
    coords = {"valid_time": times, "latitude": lat, "longitude": lon}
    dims = ("valid_time", "latitude", "longitude")
    if source in ("era5land", "era5"):
        mask = np.ones_like(T[0], dtype=bool)
        if source == "era5land":
            mask[:, :2] = False          # a strip of "sea" cells (NaN, as ERA5-Land over the ocean)
        ds = xr.Dataset({k: (dims, np.where(mask[None], arr, np.nan).astype("float32"))
                         for k, arr in {"t2m": T, "d2m": D, "u10": u, "v10": v}.items()}, coords=coords)
    elif source == "utci":
        ws = np.hypot(u, v)
        utci = T + 0.4 * (T - 288) - 0.7 * ws + 1.5 * np.cos(2 * np.pi * (times.hour.values[:, None, None] - 13) / 24)
        ds = xr.Dataset({"utci": (dims, utci.astype("float32"))}, coords=coords)
    elif source == "cams":
        Tc = T - 273.15
        rng = np.random.default_rng(year * 100 + month)
        o3 = np.clip(40 + 2.2 * (Tc - 15) + 10 * np.cos(2 * np.pi * (times.hour.values[:, None, None] - 15) / 24), 2, None)
        pm25 = np.clip(9 + 3 * np.sin(days / 5.0)[:, None, None] + rng.gamma(2, 1, T.shape), 1, None)
        pm10 = pm25 * 1.7
        no2 = np.clip(18 - 0.3 * (Tc - 15) + 8 * np.cos(2 * np.pi * (times.hour.values[:, None, None] - 8) / 24), 1, None)
        ds = xr.Dataset({"o3_conc": (dims, o3.astype("float32")), "pm2p5_conc": (dims, pm25.astype("float32")),
                         "pm10_conc": (dims, pm10.astype("float32")), "no2_conc": (dims, no2.astype("float32"))},
                        coords=coords)
    else:
        raise ValueError(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    if source == "utci":
        # the CDS serves derived-utci-historical as a zip of DAILY files (ECMWF_utci_YYYYMMDD_v1.1_con.nc, 24 h
        # each, dims time/lat/lon, kelvin): reproduce that layout so the reader is tested on it
        import tempfile
        import zipfile

        ds = ds.rename({"valid_time": "time", "latitude": "lat", "longitude": "lon"})
        ds["utci"].attrs["units"] = "K"
        with tempfile.TemporaryDirectory() as td, zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for day, dd in ds.groupby("time.day"):
                name = f"ECMWF_utci_{year}{month:02d}{int(day):02d}_v1.1_con.nc"
                dd.to_netcdf(Path(td) / name)
                z.write(Path(td) / name, arcname=name)
        return target
    ds.to_netcdf(target)
    return target


# ---------------------------------------------------------------------------------------------- static
def mark_synthetic(cfg) -> None:
    """Flag the data folder as synthetic so real runs refuse to reuse it (heatmort.config.load)."""
    from .config import SYNTHETIC_MARKER

    root = Path(cfg["paths"]["data_root"])
    root.mkdir(parents=True, exist_ok=True)
    (root / SYNTHETIC_MARKER).write_text("generated by heatmort.synthetic: not real data\n")


def write_static(cfg) -> None:
    """Province rectangles around the capitals, a 30" population raster and population stocks."""
    mark_synthetic(cfg)
    import rasterio
    from rasterio.transform import from_origin
    from shapely.geometry import box, mapping

    interim = cfg.path("interim")
    raw = cfg.path("raw")
    tab = P.table().set_index("ine_code")
    codes = cfg.provinces()
    feats = []
    for c in codes:
        la, lo = float(tab.loc[c, "lat"]), float(tab.loc[c, "lon"])
        feats.append({"type": "Feature", "properties": {"NUTS_ID": tab.loc[c, "nuts3_list"][0], "CNTR_CODE": "ES"},
                      "geometry": mapping(box(lo - 0.45, la - 0.35, lo + 0.45, la + 0.35))})
    gisco = raw / "synthetic_gisco.geojson"
    gisco.write_text(json.dumps({"type": "FeatureCollection", "features": feats}), encoding="utf-8")
    from .data import static as S

    S.build_boundaries(cfg, src=gisco)
    # population stocks (1 January), 5-year bands, both sexes and by sex (written first: the grid checks use them)
    rows = []
    rng = np.random.default_rng(3)
    for c in codes:
        base = {48: 1_150_000, 41: 1_950_000, 20: 720_000, 1: 330_000}.get(c, int(rng.integers(150_000, 1_500_000)))
        shares = np.array([4.2, 4.8, 5.2, 5.0, 4.9, 5.3, 6.0, 7.2, 8.0, 7.9, 7.5, 7.0, 6.4, 5.6, 4.9, 4.1, 3.2, 3.6])
        shares = shares / shares.sum()
        for y in range(int(cfg["years"]["start"]) - 1, max(int(cfg["years"]["end"]), 2021) + 2):
            tot = base * (1 + 0.003 * (y - 2015))
            for (lo_, hi_), sh in zip(S.AGE_BANDS_5Y, shares):
                for sex, f in (("M", 0.49), ("F", 0.51)):
                    rows.append((c, sex, lo_, hi_, y, tot * sh * f))
                rows.append((c, "all", lo_, hi_, y, tot * sh))
            rows.append((c, "all", 0, 200, y, tot))
    pop5 = pd.DataFrame(rows, columns=["prov", "sex", "age_lo", "age_hi", "year", "pop"])
    g = S.to_momo_groups(pop5)
    g["source"] = "synthetic"
    atomic_write_parquet(g, interim / "population.parquet")
    # 30 arc-second population raster (GHSL layout) covering the selected provinces
    res = 1 / 120
    las = [float(tab.loc[c, "lat"]) for c in codes]
    los = [float(tab.loc[c, "lon"]) for c in codes]
    n, s = max(las) + 0.6, min(las) - 0.6
    w, e = min(los) - 0.6, max(los) + 0.6
    nrow, ncol = int(round((n - s) / res)), int(round((e - w) / res))
    yy = n - (np.arange(nrow) + 0.5) * res
    xx = w + (np.arange(ncol) + 0.5) * res
    LA, LO = np.meshgrid(yy, xx, indexing="ij")
    popg = _pop_density(LA, LO, las, los).astype("float32")
    tif = raw / "synthetic_ghsl.tif"
    with rasterio.open(tif, "w", driver="GTiff", height=nrow, width=ncol, count=1, dtype="float32", crs="EPSG:4326",
                       transform=from_origin(w, n, res, res), nodata=-200) as dst:
        dst.write(popg, 1)
    census = write_synthetic_census(cfg, raw / "Eurostat_Census-GRID_2021_V3.zip", codes, las, los, g)
    S.build_popgrid(cfg, src_tif=tif, census_src=census)


def _pop_density(LA, LO, las, los):
    out = np.zeros(LA.shape)
    for la, lo in zip(las, los):
        r2 = (LA - la) ** 2 + (LO - lo) ** 2
        out += 8000.0 * np.exp(-r2 / (2 * 0.08 ** 2)) + 60.0 * np.exp(-r2 / (2 * 0.3 ** 2))
    return out


def write_synthetic_census(cfg, path: Path, codes, las, los, popg: pd.DataFrame) -> Path:
    """Eurostat Census 2021 grid layout: a zip with one CSV (GRD_ID 'CRS3035RES1000mN..E..', T, M, F, Y_LT15,
    Y_1564, Y_GE65), cells in EPSG:3035, province totals equal to the synthetic INE stocks of 2021 and an older
    population away from the capitals; a few 65+ values are blank (disclosure control)."""
    import zipfile

    from .data import static as S
    from .exposure import laea

    x, y = laea.forward(np.array([min(los) - 0.7, max(los) + 0.7, min(los) - 0.7, max(los) + 0.7]),
                        np.array([min(las) - 0.6, min(las) - 0.6, max(las) + 0.6, max(las) + 0.6]))
    E, N = np.meshgrid(np.arange(np.floor(x.min() / 1000) * 1000, x.max(), 1000.0),
                       np.arange(np.floor(y.min() / 1000) * 1000, y.max(), 1000.0))
    E, N = E.ravel(), N.ravel()
    lon, lat = laea.inverse(E + 500, N + 500)
    dens = _pop_density(lat, lon, las, los)
    prov = S.assign_provinces(cfg, lon, lat)
    dist = np.min([np.hypot(lat - la, lon - lo) for la, lo in zip(las, los)], axis=0)
    share65 = np.clip(0.12 + 0.30 * dist / 0.45, 0.08, 0.55)
    ref = popg[(popg["sex"] == "all") & (popg["year"] == 2021)]
    tot = ref[ref["group"] == "all"].set_index("prov")["pop"]
    o65 = ref[ref["group"].isin(["65-74", "75-84", "+85"])].groupby("prov")["pop"].sum()
    T = np.zeros(len(E))
    Y65 = np.zeros(len(E))
    for c in codes:
        m = prov == c
        if not m.any():
            continue
        T[m] = dens[m] / dens[m].sum() * float(tot.get(c, dens[m].sum()))
        y65 = T[m] * share65[m]
        Y65[m] = y65 / max(y65.sum(), 1e-9) * float(o65.get(c, y65.sum()))
    keep = T >= 0.5
    rng = np.random.default_rng(5)
    Ti = np.round(T[keep]).astype(int)
    Y65i = np.minimum(np.round(Y65[keep]).astype(int), Ti)
    y65s = Y65i.astype(object)
    y65s[rng.random(len(y65s)) < 0.02] = ""
    ids = [f"CRS3035RES1000mN{int(n_)}E{int(e_)}" for n_, e_ in zip(N[keep], E[keep])]
    df = pd.DataFrame({"GRD_ID": ids, "T": Ti, "M": np.round(Ti * 0.49).astype(int), "F": Ti - np.round(Ti * 0.49).astype(int),
                       "Y_LT15": np.round(Ti * 0.14).astype(int), "Y_1564": Ti - Y65i - np.round(Ti * 0.14).astype(int),
                       "Y_GE65": y65s})
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("ESTAT_Census_2021_V3.csv", df.to_csv(index=False))
        z.writestr("README.txt", "synthetic census grid (heatmort)")
    return path


# ---------------------------------------------------------------------------------------------- deaths
AGE_GROUPS = ["0-14", "15-44", "45-64", "65-74", "75-84", "+85"]
AGE_RATE = {"0-14": 0.02, "15-44": 0.12, "45-64": 0.55, "65-74": 1.1, "75-84": 2.6, "+85": 6.0}   # deaths/day per 100k... scaled below
AGE_HEAT = {"0-14": 0.3, "15-44": 0.4, "45-64": 0.7, "65-74": 1.0, "75-84": 1.25, "+85": 1.6}


def _softplus(z: np.ndarray, s: float) -> np.ndarray:
    return s * np.logaddexp(0.0, z / s)


def _curve_fn(curve, mmt: float):
    """Fitted cumulative curve (temps, log RR) -> callables for its heat (x > mmt) and cold (x < mmt) parts,
    centred at mmt and held flat beyond the observed range."""
    t, lr = (np.asarray(a, float) for a in curve)
    o = np.argsort(t)
    t, lr = t[o], lr[o]
    lr = lr - np.interp(mmt, t, lr)
    f = lambda x: np.interp(x, t, lr)                                          # noqa: E731
    gh = lambda x: np.where(x > mmt, f(x), 0.0)                                # noqa: E731
    gc = lambda x: np.where(x < mmt, f(x), 0.0)                                # noqa: E731
    return f, gh, gc


def true_log_rr(x_lags: np.ndarray, mmt: float, heat: float = 0.055, cold: float = 0.022, shape: str = "dlnm",
                soft: float = 1.5, curve=None):
    """Known temperature–lag–mortality association from a lag matrix x_lags (n, L+1).

    Cumulative (sustained-exposure) log RR f(x) = g_h(x) + g_c(x) with heat acting on lags 0–4 and cold on
    lags 1–21 (peak ~4). 'dlnm': smooth J/U shape (softplus around ``mmt``, i.e. what splines can represent);
    'hockey_stick': sharp thresholds (flat between mmt and mmt+3 °C). Returns (lr_heat, lr_cold, x_star) where
    the per-lag contributions are centred at the true minimum x_star and assigned to heat/cold by whether the
    lagged exposure lies above/below x_star (the attribution convention of dlnm::attrdl)."""
    L = x_lags.shape[1] - 1
    lags = np.arange(L + 1)
    wh = np.exp(-lags / 1.2)
    wh[lags > 4] = 0
    wh /= wh.sum()
    wc = np.exp(-((lags - 4.0) ** 2) / (2 * 6.0 ** 2))
    wc[0] = 0.2 * wc[0]
    wc /= wc.sum()
    if curve is not None:
        # realistic truth: the province's FITTED cumulative curve; hockey-stick keeps its shape but takes
        # the fitted log RR at the curve's ends (P99 / P1 of the observed range) as its strength
        fc_, gh_f, gc_f = _curve_fn(curve, mmt)
        if shape == "hockey_stick":
            t = np.asarray(curve[0], float)
            hi, lo = float(np.nanmax(t)), float(np.nanmin(t))
            sh = max(float(fc_(np.array([hi]))[0]), 0.0) / max(hi - (mmt + 3.0), 0.5)
            sc = max(float(fc_(np.array([lo]))[0]), 0.0) / max(mmt - lo, 0.5)
            gh = lambda x: sh * np.clip(x - (mmt + 3.0), 0, None)              # noqa: E731
            gc = lambda x: sc * np.clip(mmt - x, 0, None)                      # noqa: E731
        else:
            gh, gc = gh_f, gc_f
    elif shape == "hockey_stick":
        gh = lambda x: heat * 1.6 * np.clip(x - (mmt + 3.0), 0, None)          # noqa: E731
        gc = lambda x: cold * np.clip(mmt - x, 0, None)                        # noqa: E731
    else:
        gh = lambda x: heat * _softplus(x - mmt, soft) ** 1.35                 # noqa: E731
        gc = lambda x: cold * _softplus(mmt - x, soft) ** 1.1                  # noqa: E731
    grid = np.linspace(mmt - 8, mmt + 8, 3201)
    f = gh(grid) + gc(grid)
    xstar = float(grid[np.argmin(f)])
    if shape == "hockey_stick":
        xstar = float(mmt + 1.5)
    elif curve is not None:
        xstar = float(mmt)
    gh0, gc0 = gh(np.array([xstar]))[0], gc(np.array([xstar]))[0]
    contrib = wh[None, :] * (gh(x_lags) - gh0) + wc[None, :] * (gc(x_lags) - gc0)
    above = x_lags > xstar
    lr_h = np.nansum(np.where(above, contrib, 0.0), axis=1)
    lr_c = np.nansum(np.where(~above & np.isfinite(x_lags), contrib, 0.0), axis=1)
    return lr_h, lr_c, xstar


def lag_matrix(x: np.ndarray, L: int) -> np.ndarray:
    n = len(x)
    out = np.full((n, L + 1), np.nan)
    for l in range(L + 1):
        out[l:, l] = x[: n - l]
    return out


# COVID-19 waves for the synthetic 2020-2022 (centre, width in days, excess relative to the baseline at 85+)
COVID_WAVES = [("2020-03-30", 11, 1.6), ("2020-11-05", 20, 0.45), ("2021-01-30", 14, 0.6), ("2021-08-01", 12, 0.3),
               ("2022-01-20", 15, 0.3), ("2022-07-12", 14, 0.15)]
COVID_AGE = {"0-14": 0.0, "15-44": 0.03, "45-64": 0.2, "65-74": 0.55, "75-84": 0.85, "+85": 1.0}


def covid_excess(dates: pd.Series, prov: int) -> np.ndarray:
    """Relative COVID excess (multiplier of the 85+ baseline) per day; Madrid (28) had a much larger first wave."""
    t = (pd.to_datetime(dates) - pd.Timestamp("2015-01-01")).dt.days.to_numpy(float)
    out = np.zeros(len(t))
    for k, (c, w, a) in enumerate(COVID_WAVES):
        tc = (pd.Timestamp(c) - pd.Timestamp("2015-01-01")).days
        amp = a * (2.5 if (prov == 28 and k == 0) else 1.0) * (0.8 + 0.4 * ((prov * 7 + k) % 5) / 4)
        out += amp * np.exp(-0.5 * ((t - tc) / w) ** 2)
    return out


def simulate_deaths(exp: pd.DataFrame, pop: pd.DataFrame, seed: int = 1, theta: float = 60.0, L: int = 21,
                    scenario: str = "dlnm", hol: pd.DataFrame | None = None, mmt_by_prov: dict | None = None,
                    level_by_prov: dict | None = None, sexes_ages: bool = True, covid: bool = False,
                    covid_heat_scale: dict | None = None, curve_by_prov: dict | None = None) -> pd.DataFrame:
    """Daily deaths per province × sex × disjoint age group from exposures, with the true heat/cold AN.
    ``exp``: prov, date, tmean (+ tnight, humidex_mean for some scenarios). Returns long table.
    ``covid=True`` adds COVID-19 waves in 2020-2022 (additive deaths, mostly 65+; ``covid_true`` is the part
    recorded by surveillance) and ``covid_heat_scale`` {year: factor} multiplies the true heat log-RR in those
    years (e.g. 0.5 = attenuated heat effect), so the COVID stress test can be checked against a known truth."""
    rng = np.random.default_rng(seed)
    out = []
    for prov, g in exp.sort_values(["prov", "date"]).groupby("prov"):
        g = g.reset_index(drop=True)
        x = g["tmean"].to_numpy()
        X = lag_matrix(x, L)
        mmt = float(mmt_by_prov[prov]) if mmt_by_prov and prov in mmt_by_prov else float(np.nanpercentile(x, 78))
        heat = 0.050 + 0.01 * (mmt < 20)          # cooler places are more heat-sensitive
        curve = curve_by_prov.get(prov) if curve_by_prov else None
        shp = "hockey_stick" if scenario == "hockey_stick" else "dlnm"
        lr_h, lr_c, xstar = true_log_rr(X, mmt, heat=heat, shape=shp, curve=curve)
        if scenario == "night_heat" and "tnight" in g:
            tn = g["tnight"].to_numpy()
            lr_h = lr_h + 0.03 * np.nan_to_num(np.clip(tn - np.nanpercentile(tn, 90), 0, None))
        if scenario == "humidity_interaction" and "humidex_mean" in g:
            hx = g["humidex_mean"].to_numpy()
            lr_h = lr_h + 0.012 * np.nan_to_num(np.clip(hx - np.nanpercentile(hx, 85), 0, None)) * (x > mmt)
        if covid_heat_scale:
            sc = g["date"].dt.year.map(lambda yy: covid_heat_scale.get(int(yy), 1.0)).to_numpy(float)
            lr_h = lr_h * sc
        lr = lr_h + lr_c
        cov_rel = covid_excess(g["date"], int(prov)) if covid else np.zeros(len(g))
        # forward-perspective truth (dlnm::attrdl dir="forw"): cumulative curve at x_t × mean future mu
        const = np.repeat(x[:, None], L + 1, axis=1)
        fh, fc, _ = true_log_rr(const, mmt, heat=heat, shape=shp, curve=curve)
        F_cum = np.nan_to_num(fh + fc)
        is_hot = x > xstar
        t = (g["date"] - pd.Timestamp("2015-01-01")).dt.days.to_numpy()
        epi = np.zeros(len(g))
        if scenario == "latent_epidemic":
            # unmeasured winter epidemics: waves starting ~7 days after cold anomalies (confounding by season/cold)
            cold = pd.Series(x - pd.Series(x).rolling(31, center=True, min_periods=5).mean()).fillna(0).to_numpy()
            trig = (cold < -2.5) & np.isin(g["date"].dt.month.to_numpy(), [11, 12, 1, 2, 3])
            kern = np.exp(-0.5 * ((np.arange(40) - 15) / 6.0) ** 2)
            epi = 0.18 * np.clip(np.convolve(trig.astype(float), kern, mode="full")[: len(g)] / 6.0, 0, 1.5)
        doy = g["date"].dt.dayofyear.to_numpy()
        seas = 0.13 * np.cos(2 * np.pi * (doy - 15) / 365.25) + 0.03 * np.cos(4 * np.pi * (doy - 15) / 365.25)
        dow = np.array([0.02, 0.01, 0.0, 0.0, 0.0, -0.02, -0.01])[g["date"].dt.dayofweek.to_numpy()]
        trend = 0.012 * t / 365.25
        hol_eff = np.zeros(len(g))
        if hol is not None:
            hs = set(hol.loc[hol["prov"] == prov, "date"])
            hol_eff = -0.02 * g["date"].isin(hs).to_numpy()
        pp = pop[(pop["prov"] == prov) & (pop["sex"] != "all")]
        kbar = 1.0
        if curve is not None:
            # the fitted curve is the all-ages curve: rescale the age multipliers to a death-weighted mean of 1
            wts = {}
            for sex in ("M", "F"):
                for ag in AGE_GROUPS:
                    pr = pp[(pp["sex"] == sex) & (pp["group"] == ag)]
                    wts[(sex, ag)] = float(pr["pop"].mean()) * AGE_RATE[ag] if len(pr) else 0.0
            tw = sum(wts.values())
            kbar = sum(w * AGE_HEAT[ag] for (sx, ag), w in wts.items()) / tw if tw > 0 else 1.0
        for sex in ("M", "F"):
            for ag in AGE_GROUPS:
                pr = pp[(pp["sex"] == sex) & (pp["group"] == ag)].sort_values("year")
                popv = np.interp(g["date"].dt.year.to_numpy(), pr["year"].to_numpy(), pr["pop"].to_numpy())
                base_rate = AGE_RATE[ag] * (1.12 if sex == "M" else 0.95) / 100_000 * 2.2
                lvl = level_by_prov.get(prov, 1.0) if level_by_prov else 1.0
                mu0 = popv * base_rate * lvl * np.exp(seas + dow + trend + hol_eff + epi)
                k = AGE_HEAT[ag] / kbar
                mu = mu0 * np.exp(k * np.nan_to_num(lr))
                mu_cov = mu0 * cov_rel * COVID_AGE[ag]
                lam = rng.gamma(theta, (mu + mu_cov) / theta)
                y = rng.poisson(lam).astype(float)
                covid_rec = np.zeros(len(y))
                if covid:          # (no extra random draws otherwise: the non-COVID simulations stay identical)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        pc = np.where(mu + mu_cov > 0, mu_cov / (mu + mu_cov), 0.0)
                    yc = rng.binomial(y.astype(int), pc).astype(float)
                    ascert = np.where(g["date"] < pd.Timestamp("2020-05-11"), 0.75, 0.95)   # early under-ascertainment
                    covid_rec = rng.binomial(yc.astype(int), ascert).astype(float)
                obs = np.round(y * rng.normal(1.0, 0.02, len(y)), 2)   # MoMo-like non-integer correction
                # backward attribution (as dlnm::attrdl dir="back"): AN_t = mu_t (1 - exp(-sum_l beta(x_{t-l}, l)))
                an_h = mu * (1 - np.exp(-k * np.nan_to_num(lr_h)))
                an_c = mu * (1 - np.exp(-k * np.nan_to_num(lr_c)))
                fwd_mu = pd.Series(mu[::-1]).rolling(L + 1, min_periods=1).mean().to_numpy()[::-1]
                af_f = 1 - np.exp(-k * F_cum)
                out.append(pd.DataFrame({"prov": prov, "date": g["date"], "sex": sex, "age": ag, "obs": obs,
                                         "covid_true": covid_rec, "mu_covid": mu_cov,
                                         "mu": mu, "mu0": mu0, "an_true": mu - mu0, "an_heat_true": an_h,
                                         "an_cold_true": an_c, "an_heat_true_fwd": np.where(is_hot, af_f * fwd_mu, 0.0),
                                         "an_cold_true_fwd": np.where(~is_hot, af_f * fwd_mu, 0.0), "mmt_true": xstar, "k_age": k}))
    return pd.concat(out, ignore_index=True)


def write_momo_csv(sim: pd.DataFrame, path: Path, mojibake: bool = False) -> Path:
    """Write the simulation in MoMo's exact CSV layout (all ambitos, sexes, overlapping age groups)."""
    tab = P.table().set_index("ine_code")
    ccaa_names = {"PV": "País Vasco", "AN": "Andalucía", "CL": "Castilla y León", "CT": "Cataluña", "MD": "Madrid, Comunidad de"}
    ccaa_num = {"AN": 1, "AR": 2, "AS": 3, "IB": 4, "CN": 5, "CB": 6, "CL": 7, "CM": 8, "CT": 9, "VC": 10, "EX": 11,
                "GA": 12, "MD": 13, "MC": 14, "NC": 15, "PV": 16, "RI": 17, "CE": 18, "ML": 19}
    sim = sim.copy()
    sim["ccaa"] = sim["prov"].map(tab["ccaa"])
    sex_lbl = {"M": ("1", "hombres"), "F": ("6", "mujeres"), "all": ("all", "todos")}
    age_lbl = {"0-14": "edad 0-14", "15-44": "edad 15-44", "45-64": "edad 45-64", "65-74": "edad 65-74",
               "75-84": "edad 75-84", "+85": "edad >= 85", "+65": "edad >= 65", "all": "todas las edades"}
    vals = ["obs", "mu0", "an_heat_true", "an_cold_true"]

    def expand(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
        parts = [df]
        both = df.groupby(keys + ["date", "age"], as_index=False)[vals].sum().assign(sex="all")
        parts.append(both)
        d2 = pd.concat(parts, ignore_index=True)
        allage = d2.groupby(keys + ["date", "sex"], as_index=False)[vals].sum().assign(age="all")
        p65 = d2[d2["age"].isin(["65-74", "75-84", "+85"])].groupby(keys + ["date", "sex"], as_index=False)[vals].sum().assign(age="+65")
        return pd.concat([d2, allage, p65], ignore_index=True)

    rows = []
    pv = expand(sim, ["prov"])
    pv["ambito"], pv["cod_ambito"] = "provincia", pv["prov"].map(tab["iso"])
    pv["cod_ine_ambito"] = pv["prov"].astype(int)
    pv["nombre_ambito"] = pv["prov"].map(tab["name"])
    rows.append(pv)
    cc = expand(sim.groupby(["ccaa", "date", "sex", "age"], as_index=False)[vals].sum(), ["ccaa"])
    cc["ambito"], cc["cod_ambito"] = "ccaa", cc["ccaa"]
    cc["cod_ine_ambito"] = cc["ccaa"].map(ccaa_num)
    cc["nombre_ambito"] = cc["ccaa"].map(lambda k: ccaa_names.get(k, k))
    rows.append(cc)
    na = expand(sim.groupby(["date", "sex", "age"], as_index=False)[vals].sum().assign(k=1), ["k"])
    na["ambito"], na["cod_ambito"], na["cod_ine_ambito"], na["nombre_ambito"] = "nacional", "ES", "", "España"
    rows.append(na)
    d = pd.concat(rows, ignore_index=True)
    d["cod_sexo"] = d["sex"].map(lambda s: sex_lbl[s][0])
    d["nombre_sexo"] = d["sex"].map(lambda s: sex_lbl[s][1])
    d["cod_gedad"] = d["age"]
    d["nombre_gedad"] = d["age"].map(age_lbl)
    d["fecha_defuncion"] = d["date"].dt.strftime("%Y-%m-%d")
    d["defunciones_observadas"] = d["obs"].round(2)
    d["defunciones_estimadas_base"] = (d["mu0"] * 1.0).round(2)
    sd = np.sqrt(d["mu0"].clip(lower=0) * 1.1)
    d["defunciones_estimadas_base_q01"] = np.floor((d["mu0"] - 2.33 * sd).clip(lower=0))
    d["defunciones_estimadas_base_q99"] = np.ceil(d["mu0"] + 2.33 * sd)
    d["defunciones_atrib_exc_temp"] = d["an_heat_true"].clip(lower=0).round(2)
    d["defunciones_atrib_def_temp"] = d["an_cold_true"].clip(lower=0).round(2)
    from .data.momo import COLUMNS

    d = d.sort_values(["ambito", "cod_ambito", "cod_sexo", "cod_gedad", "fecha_defuncion"])
    path.parent.mkdir(parents=True, exist_ok=True)
    text_cols = set(COLUMNS[1:9])
    with open(path, "w", encoding="latin-1" if mojibake else "utf-8", newline="", errors="replace") as fh:
        fh.write("ambito," + ",".join(f'"{c}"' for c in COLUMNS[1:]) + "\n")
        for r in d[COLUMNS].itertuples(index=False):
            vals_ = []
            for c, v in zip(COLUMNS, r):
                if c == "ambito":
                    vals_.append(str(v))
                elif c == "cod_ine_ambito":
                    vals_.append(str(v))
                elif c in text_cols:
                    vals_.append(f'"{v}"')
                else:
                    vals_.append(f"{v:g}" if isinstance(v, float) else str(v))
            fh.write(",".join(vals_) + "\n")
    return path


ISCIII_AGE = {"0-14": "10-19", "15-44": "30-39", "45-64": "50-59", "65-74": "60-69", "75-84": "70-79", "+85": "80+"}


def write_isciii_csv(sim: pd.DataFrame, path: Path) -> Path | None:
    """COVID deaths in the ISCIII layout (casos_hosp_uci_def_sexo_edad_provres.csv): provincia_iso, sexo (H/M),
    grupo_edad, fecha, num_casos, num_hosp, num_uci, num_def; plus a few deaths of unknown province (NC)."""
    if "covid_true" not in sim:
        return None
    d = sim[(sim["date"] >= "2020-01-01") & (sim["date"] <= "2022-12-31")]
    if d.empty:
        return None
    tab = P.table().set_index("ine_code")
    g = d.groupby(["prov", "sex", "age", "date"], as_index=False)["covid_true"].sum()
    out = pd.DataFrame({"provincia_iso": g["prov"].map(tab["iso"]), "sexo": g["sex"].map({"M": "H", "F": "M"}),
                        "grupo_edad": g["age"].map(ISCIII_AGE), "fecha": g["date"].dt.strftime("%Y-%m-%d"),
                        "num_def": g["covid_true"].astype(int)})
    out["num_casos"] = out["num_def"] * 30
    out["num_hosp"] = out["num_def"] * 4
    out["num_uci"] = out["num_def"] // 2
    nc = out.iloc[:50].assign(provincia_iso="NC", num_def=1)
    out = pd.concat([out, nc], ignore_index=True)[["provincia_iso", "sexo", "grupo_edad", "fecha", "num_casos", "num_hosp", "num_uci", "num_def"]]
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return path


def _covid_years_in(cfg) -> bool:
    return int(cfg["years"]["end"]) >= 2020


def make_all(cfg) -> None:
    """Generate every raw input for the configured provinces/years (synthetic mode)."""
    from .exposure import aggregate as A
    from .data import holidays_es

    write_static(cfg)
    for y in A.exposure_years(cfg):
        A.run_year(cfg, y)
    A.build_daily(cfg)
    exp = pd.concat([pd.read_parquet(f) for f in sorted(cfg.path("interim").glob("exposures_*.parquet"))])
    exp = exp[(exp["date"].dt.year >= int(cfg["years"]["start"])) & (exp["date"].dt.year <= int(cfg["years"]["end"]))]
    pop = pd.read_parquet(cfg.path("interim") / "population.parquet")
    hol = holidays_es.table(cfg.provinces(), cfg.years())
    sim = simulate_deaths(exp, pop, seed=int(cfg.get("seed", 1)) % 10_000, hol=hol, covid=_covid_years_in(cfg),
                          covid_heat_scale=cfg.get_path("synthetic.covid_heat_scale", None))
    atomic_write_parquet(sim, cfg.path("interim") / "synthetic_truth.parquet")
    today = pd.Timestamp.today().strftime("%Y%m%d")
    write_momo_csv(sim, cfg.path("raw") / "momo" / f"momo_{today}.csv")
    f = write_isciii_csv(sim, cfg.path("raw") / "covid" / "casos_hosp_uci_def_sexo_edad_provres.csv")
    if f is not None:
        from .data import covid as CV

        CV.build(cfg, f)
    log.info("synthetic inputs written under %s", cfg["paths"]["data_root"])


def write_hourly_direct(cfg, scenario_seed: int | None = None) -> None:
    """Fast path for tests: hourly province series written straight to interim/hourly_<src>_<year>.parquet
    (the meteorology is evaluated at each province's capital instead of on a grid)."""
    from .exposure import aggregate as A

    tab = P.table().set_index("ine_code")
    seed = int(cfg.get("seed", 7)) % 1000 if scenario_seed is None else scenario_seed
    for y in A.exposure_years(cfg):
        times = pd.date_range(f"{y}-01-01", f"{y}-12-31 23:00", freq="h")
        met, utci, cams = [], [], []
        for c in cfg.provinces():
            la, lo = np.array([float(tab.loc[c, "lat"])]), np.array([float(tab.loc[c, "lon"])])
            T = temperature_field(times, la, lo, seed + c)[:, 0, 0]
            u, v, burst = wind_fields(times, la, lo, seed + 4)
            u, v = u[:, 0, 0], v[:, 0, 0]
            T = T + 8.0 * burst * (la[0] > 42.8)
            dep = 4.0 + 6.0 * (la[0] < 42.8) * (1 + np.cos(2 * np.pi * (times.dayofyear.values - 200) / 365.25)) / 2 + 8.0 * burst
            D = T - dep
            ta, td = T - 273.15, D - 273.15
            from .exposure import meteo

            hx = meteo.humidex(ta, D)
            off65 = -0.15 - 0.1 * (c % 3) + 0.2 * np.cos(2 * np.pi * (times.dayofyear.values - 20) / 365.25)
            met.append(pd.DataFrame({"time": times, "prov": c, "ta": ta, "td": td, "humidex": hx,
                                     "rh": meteo.rel_humidity(ta, td), "ws": np.hypot(u, v), "u10": u, "v10": v,
                                     "ta_65": ta + off65, "humidex_65": hx + off65}))
            utci.append(pd.DataFrame({"time": times, "prov": c, "utci": ta + 0.4 * (ta - 15) - 0.7 * np.hypot(u, v)}))
            cams.append(pd.DataFrame({"time": times, "prov": c, "o3": np.clip(40 + 2.2 * (ta - 15), 2, None),
                                      "pm25": 9 + 3 * np.sin(np.arange(len(times)) / 120.0), "pm10": 15 + 5 * np.sin(np.arange(len(times)) / 120.0),
                                      "no2": np.clip(18 - 0.3 * (ta - 15), 1, None)}))
        for src, fr in (("era5land", met), ("utci", utci), ("cams", cams)):
            d = pd.concat(fr, ignore_index=True)
            for col in d.columns[2:]:
                d[col] = d[col].astype("float32")
            atomic_write_parquet(d, cfg.path("interim") / f"hourly_{src}_{y}.parquet")


def write_population_only(cfg) -> None:
    """Population stocks without GIS (fast path)."""
    from .data import static as S

    rows = []
    rng = np.random.default_rng(3)
    shares = np.array([4.2, 4.8, 5.2, 5.0, 4.9, 5.3, 6.0, 7.2, 8.0, 7.9, 7.5, 7.0, 6.4, 5.6, 4.9, 4.1, 3.2, 3.6])
    shares = shares / shares.sum()
    for c in cfg.provinces():
        base = {48: 1_150_000, 41: 1_950_000, 20: 720_000, 1: 330_000, 28: 6_700_000, 8: 5_600_000}.get(c, int(rng.integers(150_000, 1_500_000)))
        for y in range(int(cfg["years"]["start"]) - 1, int(cfg["years"]["end"]) + 2):
            tot = base * (1 + 0.003 * (y - 2015))
            for (lo_, hi_), sh in zip(S.AGE_BANDS_5Y, shares):
                for sex, f in (("M", 0.49), ("F", 0.51)):
                    rows.append((c, sex, lo_, hi_, y, tot * sh * f))
                rows.append((c, "all", lo_, hi_, y, tot * sh))
            rows.append((c, "all", 0, 200, y, tot))
    g = S.to_momo_groups(pd.DataFrame(rows, columns=["prov", "sex", "age_lo", "age_hi", "year", "pop"]))
    g["source"] = "synthetic"
    atomic_write_parquet(g, cfg.path("interim") / "population.parquet")


def make_quick(cfg, scenario: str = "dlnm", covid_heat_scale: dict | None = None) -> None:
    """Synthetic inputs through the real code path from the hourly stage on (no NetCDF/GIS): hourly province
    series -> local-day exposures -> simulated deaths -> MoMo CSV (+ ISCIII COVID file when the years reach
    2020) -> momo.build (+ covid.build) -> panel.build."""
    from .exposure import aggregate as A
    from .data import holidays_es, momo
    from . import panel

    mark_synthetic(cfg)
    write_population_only(cfg)
    write_hourly_direct(cfg)
    A.build_daily(cfg)
    exp = pd.concat([pd.read_parquet(f) for f in sorted(cfg.path("interim").glob("exposures_*.parquet"))])
    exp = exp[(exp["date"].dt.year >= int(cfg["years"]["start"])) & (exp["date"].dt.year <= int(cfg["years"]["end"]))]
    pop = pd.read_parquet(cfg.path("interim") / "population.parquet")
    hol = holidays_es.table(cfg.provinces(), cfg.years())
    sim = simulate_deaths(exp, pop, seed=int(cfg.get("seed", 1)) % 10_000, hol=hol, scenario=scenario,
                          covid=_covid_years_in(cfg), covid_heat_scale=covid_heat_scale)
    atomic_write_parquet(sim, cfg.path("interim") / "synthetic_truth.parquet")
    today = pd.Timestamp.today().strftime("%Y%m%d")
    path = write_momo_csv(sim, cfg.path("raw") / "momo" / f"momo_{today}.csv")
    momo.build(cfg, path)
    f = write_isciii_csv(sim, cfg.path("raw") / "covid" / "casos_hosp_uci_def_sexo_edad_provres.csv")
    if f is not None:
        from .data import covid as CV

        CV.build(cfg, f)
    panel.build(cfg)


# ---------------------------------------------------------------------------------------------- projections
_SSP_RATE = {"ssp1_2_6": 0.008, "ssp2_4_5": 0.025, "ssp3_7_0": 0.040, "ssp5_8_5": 0.050}   # K per year after 2015


def write_synthetic_cmip6(cfg, model: str, experiment: str, variable: str, y0: int, y1: int, target: Path) -> Path:
    """A CDS-like zip with one CMIP6 monthly NetCDF: noleap calendar (cftime), lat ascending, lon 0..360,
    tas / tasmax in kelvin on a ~1.25° grid, seasonal cycle + latitude gradient + SSP warming (stronger in
    summer) + a model-specific sensitivity and noise. Experiment 'bad_ssp' raises like the CDS does for a
    combination a model does not provide."""
    import zipfile

    import cftime
    import xarray as xr

    if experiment not in _SSP_RATE:
        raise RuntimeError("400 Client Error: the request you have submitted is not valid (synthetic)")
    n, w, s, e = cfg["projections"]["area"]
    lat = np.arange(np.floor(s), np.ceil(n) + 1e-9, 1.25)
    lon = np.arange(np.floor(w), np.ceil(e) + 1e-9, 1.25) % 360
    lon = np.sort(lon)
    years = np.arange(y0, y1 + 1)
    times = [cftime.DatetimeNoLeap(int(y), int(m), 15) for y in years for m in range(1, 13)]
    mm = np.tile(np.arange(1, 13), len(years)).astype(float)
    yy = np.repeat(years, 12).astype(float)
    h = sum(ord(c) for c in model)
    sens = 0.8 + 0.4 * ((h % 7) / 6)                             # model climate sensitivity factor 0.8..1.2
    rng = np.random.default_rng(h * 31 + int(y0) + (1 if variable == "tasmax" else 0))
    seasonal = 9.0 * np.cos(2 * np.pi * (mm - 7.3) / 12)
    warm = _SSP_RATE[experiment] * sens * np.maximum(yy - 2015, 0) * (1 + 0.3 * np.cos(2 * np.pi * (mm - 7.5) / 12))
    base = 288.0 + (6.0 if variable == "tasmax" else 0.0)
    LA = lat[None, :, None]
    T = (base + seasonal[:, None, None] - 0.6 * (LA - 40) + warm[:, None, None]
         + rng.normal(0, 0.5, (len(times), 1, 1)) + 0.0 * lon[None, None, :])
    ds = xr.Dataset({variable: (("time", "lat", "lon"), T.astype("float32"))},
                    coords={"time": times, "lat": lat, "lon": lon})
    ds[variable].attrs["units"] = "K"
    target.parent.mkdir(parents=True, exist_ok=True)
    nc = target.with_name(target.stem + "_synthetic.nc")
    ds.to_netcdf(nc)
    with zipfile.ZipFile(target, "w") as z:
        z.write(nc, f"{variable}_Amon_{model}_{experiment}_r1i1p1f1_gn_{y0}01-{y1}12.nc")
    nc.unlink()
    return target


def synthetic_population_projections(cfg) -> pd.DataFrame:
    """EUROPOP-like projections (prov, sex, age_lo, age_hi, year, pop) for 2025-2100: total population roughly
    stable, the share of the oldest bands rising (ageing), on the level of the synthetic observed population."""
    from .data import static as S

    obs = pd.read_parquet(cfg.path("interim") / "population.parquet")
    last = int(obs["year"].max())
    rows = []
    for c in cfg.provinces():
        o = obs[(obs["prov"] == c) & (obs["sex"] == "all") & (obs["group"] == "all") & (obs["year"] == last)]
        tot0 = float(o["pop"].iloc[0]) if len(o) else 500_000.0
        for y in range(2025, 2101, 5):
            t = (y - 2025) / 75
            tot = tot0 * (1 + 0.04 * t - 0.10 * t ** 2)
            sh = np.array([4.2, 4.8, 5.2, 5.0, 4.9, 5.3, 6.0, 7.2, 8.0, 7.9, 7.5, 7.0, 6.4, 5.6, 4.9, 4.1, 3.2, 3.6])
            sh = sh * np.exp(np.linspace(-0.25, 0.9, len(sh)) * t)          # ageing
            sh = sh / sh.sum()
            for (lo_, hi_), v in zip(S.AGE_BANDS_5Y, sh):
                for sex, f in (("M", 0.49), ("F", 0.51)):
                    rows.append((c, sex, lo_, hi_, y, tot * v * f))
                rows.append((c, "all", lo_, hi_, y, tot * v))
            rows.append((c, "all", 0, 200, y, tot))
    return pd.DataFrame(rows, columns=["prov", "sex", "age_lo", "age_hi", "year", "pop"])
