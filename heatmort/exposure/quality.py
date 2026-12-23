"""`heatmort exposure-check`: are the exposure series complete, and how good is the climate-to-population matching?
Six checks, written to outputs/exposure_quality/ (one parquet per check + summary.json) and shown in the report.

0. completeness    — hours of each month with no value (per source and field) and the share of province-days with
                     a value (per year and exposure column); verdict PASS / WARN / FAIL (FAIL = tmean incomplete).

1. grid_vs_ine     — 1-km grid totals (and 65+ shares) per province against INE: validates the grid and
                     the point-in-polygon assignment; records which provinces fell back to GHSL.
2. weighting       — agreement of census-2021 and GHSL population weights on the ERA5-Land grid: overlap
                     index sum_c min(w_census, w_ghsl) (1 = identical) and distance between weighted centroids.
3. age_weights     — what weighting by residents aged 65+ changes: mean, summer and hot-day differences
                     tmean_65 - tmean (°C) per province.
4. elevation       — lapse-rate diagnostic (heatmort.exposure.elevation): dz and implied dT per province.
5. aemet           — optional station comparison (needs an AEMET key).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..utils import atomic_write_parquet, get_logger, write_json
from . import elevation, weights

log = get_logger("exposure_quality")


def grid_vs_ine(cfg) -> pd.DataFrame | None:
    f = cfg.path("interim") / "pop_grid_totals.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    df = pd.DataFrame([{"prov": int(k), **v} for k, v in d.items()])
    if "grid_pop" in df and "ine_pop" in df:
        df["grid_ine_ratio"] = df["grid_pop"] / df["ine_pop"]
    return df


def weighting_agreement(cfg) -> pd.DataFrame | None:
    interim = Path(cfg.path("interim"))
    f_g = interim / "pop_points_ghsl.parquet"
    grids = [f for f in sorted(interim.glob("weights_era5land_*.npz")) if "_pop65_" not in f.name]
    if not f_g.exists() or not grids:
        return None
    cen = pd.read_parquet(interim / "pop_points.parquet")
    gh = pd.read_parquet(f_g)
    rows = []
    for f in grids:
        g = np.load(f)
        provs = sorted(set(cen["prov"]) & set(gh["prov"]) & set(cfg.provinces()))
        if not provs:
            continue
        wa = weights.build(cen[cen["prov"].isin(provs)], g["lat"], g["lon"], provs)
        wb = weights.build(gh[gh["prov"].isin(provs)], g["lat"], g["lon"], provs)
        A = wa.W.toarray()
        B = wb.W.toarray()
        for k, p in enumerate(wa.provs):
            a, b = A[k], B[k]
            if a.sum() <= 0 or b.sum() <= 0:
                continue
            a, b = a / a.sum(), b / b.sum()
            cc, gg = cen[cen["prov"] == p], gh[gh["prov"] == p]
            la_a, lo_a = np.average(cc["lat"], weights=cc["pop"]), np.average(cc["lon"], weights=cc["pop"])
            la_b, lo_b = np.average(gg["lat"], weights=gg["pop"]), np.average(gg["lon"], weights=gg["pop"])
            dist = np.hypot(la_a - la_b, (lo_a - lo_b) * np.cos(np.radians(la_a))) * 111.2
            rows.append({"prov": int(p), "grid": f.stem, "overlap": float(np.minimum(a, b).sum()),
                         "centroid_km": float(dist), "census_src": str(cc["src"].iloc[0]) if "src" in cc and len(cc) else ""})
    return pd.DataFrame(rows).drop_duplicates("prov") if rows else None


def age_weights_effect(cfg) -> pd.DataFrame | None:
    files = sorted(cfg.path("interim").glob("exposures_*.parquet"))
    if not files:
        return None
    cols = ["prov", "date", "tmean", "tmean_65", "tnight", "tnight_65", "tmax", "tmax_65"]
    frames = []
    for f in files:
        d = pd.read_parquet(f)
        if "tmean_65" not in d:
            return None
        frames.append(d[[c for c in cols if c in d]])
    d = pd.concat(frames, ignore_index=True)
    d = d[d["prov"].isin(cfg.provinces())]
    rows = []
    for p, g in d.groupby("prov"):
        diff = g["tmean_65"] - g["tmean"]
        summer = g["date"].dt.month.isin([6, 7, 8, 9])
        hot = g["tmean"] > g["tmean"].quantile(0.95)
        cold = g["tmean"] < g["tmean"].quantile(0.05)
        r = {"prov": int(p), "mean_diff": float(diff.mean()), "summer_diff": float(diff[summer].mean()),
             "hot_day_diff": float(diff[hot].mean()), "cold_day_diff": float(diff[cold].mean()),
             "max_abs_diff": float(diff.abs().max()),
             "p95_tmean": float(g["tmean"].quantile(0.95)), "p95_tmean_65": float(g["tmean_65"].quantile(0.95))}
        if "tnight_65" in g:
            r["tnight_hot_day_diff"] = float((g["tnight_65"] - g["tnight"])[hot].mean())
        rows.append(r)
    return pd.DataFrame(rows)


DAILY_COLS = ["tmean", "tmax", "tmin", "tnight", "humidex_mean", "rh_mean", "ws_mean", "tmean_65", "utci_mean",
              "o3_mda8", "pm25", "pm10", "no2"]


def completeness(cfg) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(hourly, daily) completeness. Hourly: per source, year, month and field, the UTC hours with no value in any
    province. Daily: per year and exposure column, the share of province-days with a value."""
    from .aggregate import missing_hours

    interim = Path(cfg.path("interim"))
    rows = []
    for f in sorted(interim.glob("hourly_*_*.parquet")):
        src, year = f.stem.split("_")[1], int(f.stem.split("_")[-1])
        h = pd.read_parquet(f)
        h = h[h["prov"].isin(cfg.provinces())]
        months = pd.DatetimeIndex(h["time"]).month
        for m in sorted(months.unique()):
            sub = h[months == m]
            for k, v in missing_hours(sub, year, int(m)).items():
                rows.append({"source": src, "year": year, "month": int(m), "field": k, "missing_hours": v,
                             "hours": int(pd.Period(f"{year}-{int(m):02d}").days_in_month * 24)})
    hourly = pd.DataFrame(rows)
    rows = []
    files = sorted(interim.glob("exposures_*.parquet"))
    frames = {f: pd.read_parquet(f) for f in files}
    dates = pd.concat([d["date"] for d in frames.values()]) if frames else pd.Series(dtype="datetime64[ns]")
    edges = {dates.min(), dates.max()} if len(dates) else set()
    min_h = int(cfg.get_path("exposure.min_hours_per_day", 20))
    for f, d in frames.items():
        d = d[d["prov"].isin(cfg.provinces())]
        if "n_hours" in d:
            # the first and last local day of the downloads are partial by construction (UTC files, local days:
            # 30 Sep 23:00 UTC is already 1 Oct in Spain): not a gap, so not counted
            d = d[~(d["date"].isin(edges) & (d["n_hours"].fillna(0) < min_h))]
        for c in DAILY_COLS:
            rows.append({"year": int(f.stem.split("_")[-1]), "column": c, "n": len(d),
                         "present": float(d[c].notna().mean()) if c in d and len(d) else 0.0})
    return hourly, pd.DataFrame(rows)


def run(cfg) -> dict:
    out = cfg.path("outputs") / "exposure_quality"
    out.mkdir(parents=True, exist_ok=True)
    summary: dict = {}
    hourly, daily = completeness(cfg)
    tol = int(cfg.get_path("exposure.max_missing_hours", 6))
    if len(hourly):
        atomic_write_parquet(hourly, out / "completeness_hourly.parquet")
        bad = hourly[hourly["missing_hours"] > tol]
        summary["hourly_months_incomplete"] = int(bad[["source", "year", "month"]].drop_duplicates().shape[0])
        summary["hourly_incomplete_examples"] = [f"{r.source} {r.year}-{r.month:02d} {r.field}: {r.missing_hours}/{r.hours} h"
                                                 for r in bad.head(12).itertuples()]
    if len(daily):
        atomic_write_parquet(daily, out / "completeness_daily.parquet")
        summary["daily_present_min"] = {c: round(float(g["present"].min()), 4) for c, g in daily.groupby("column")}
        main = daily[daily["column"] == "tmean"]["present"]
        low = daily[(daily["column"] != "tmean") & (daily["present"] < 0.95)]
        summary["completeness_verdict"] = ("FAIL" if len(main) and main.min() < 0.999 else
                                           "WARN" if summary.get("hourly_months_incomplete") or len(low) else "PASS")
        if summary["completeness_verdict"] != "PASS":
            log.error("exposure completeness %s: daily present (min) %s; incomplete hourly months: %s",
                      summary["completeness_verdict"], summary["daily_present_min"], summary.get("hourly_incomplete_examples"))
    t = grid_vs_ine(cfg)
    if t is not None:
        atomic_write_parquet(t, out / "grid_vs_ine.parquet")
        summary["grid_sources"] = t["src"].value_counts().to_dict() if "src" in t else {}
        if "grid_ine_ratio" in t:
            summary["grid_ine_ratio_range"] = [float(t["grid_ine_ratio"].min()), float(t["grid_ine_ratio"].max())]
    t = weighting_agreement(cfg)
    if t is not None and len(t):
        atomic_write_parquet(t, out / "weighting.parquet")
        summary["census_vs_ghsl_overlap_median"] = float(t["overlap"].median())
        summary["census_vs_ghsl_overlap_min"] = float(t["overlap"].min())
        summary["census_vs_ghsl_centroid_km_max"] = float(t["centroid_km"].max())
    t = age_weights_effect(cfg)
    if t is not None and len(t):
        atomic_write_parquet(t, out / "age_weights.parquet")
        summary["age65_hot_day_diff_range"] = [float(t["hot_day_diff"].min()), float(t["hot_day_diff"].max())]
        summary["age65_mean_abs_diff_max"] = float(t["mean_diff"].abs().max())
    if cfg.get_path("exposure.lapse_rate.diagnostic", True):
        try:
            elevation.download_dem(cfg)
            t = elevation.offsets(cfg)
        except Exception as e:  # noqa: BLE001
            log.warning("lapse-rate diagnostic failed: %s", e)
            t = None
        if t is not None and len(t):
            atomic_write_parquet(t, out / "elevation.parquet")
            tp = t[(t["kind"] == "pop") & (t["source"] == "era5land")]
            if len(tp):
                summary["lapse_dT_range"] = [float(tp["dT"].min()), float(tp["dT"].max())]
    if cfg.get_path("sources.aemet.enabled", True):
        from ..data import aemet

        try:
            if aemet.download(cfg) is not None:
                exp = pd.concat([pd.read_parquet(f, columns=["prov", "date", "tmean"])
                                 for f in sorted(cfg.path("interim").glob("exposures_*.parquet"))], ignore_index=True)
                t = aemet.compare(cfg, exp)
                if t is not None and len(t):
                    atomic_write_parquet(t, out / "aemet.parquet")
                    summary["aemet_r_anomaly_median"] = float(t["r_anomaly"].median())
                    summary["aemet_bias_median"] = float(t["bias_exposure_minus_station"].median())
        except Exception as e:  # noqa: BLE001
            log.warning("AEMET check failed (%s); rerun `heatmort exposure-check` later (downloads resume)", e)
    write_json(summary, out / "summary.json")
    log.info("exposure quality: %s", summary)
    return summary
