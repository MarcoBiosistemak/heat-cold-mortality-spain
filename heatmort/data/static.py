"""Static inputs: province polygons (GISCO NUTS3 2021), 1-km population grids (Eurostat Census 2021 with 65+,
GHSL as fallback/sensitivity), INE/Eurostat population, INE EDeS weekly deaths (cross-check) and ERVISS
national flu activity (optional)."""
from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .. import provinces as P
from ..utils import atomic_write_parquet, get_logger, http_download, keep_raw, remove_path, write_json

log = get_logger("static")
SPAIN_BBOX = (-18.5, 27.5, 4.6, 44.0)  # W, S, E, N


# --------------------------------------------------------------------------------------- boundaries
def build_boundaries(cfg, src: str | Path | None = None) -> Path:
    """NUTS3 2021 polygons -> one (multi)polygon per INE province (islands merged), GeoJSON."""
    from shapely.geometry import mapping, shape
    from shapely.ops import unary_union

    out = cfg.path("interim") / "provinces.geojson"
    foreign_out = cfg.path("interim") / "foreign.geojson"
    if out.exists() and foreign_out.exists():
        return out
    if src is None:
        src = cfg.path("raw") / "gisco_nuts3_2021.geojson"
        http_download(cfg["sources"]["gisco"]["url"], src, min_bytes=100_000)
    with open(src, encoding="utf-8") as fh:
        gj = json.load(fh)
    m = P.nuts3_to_prov()
    geoms: dict[int, list] = {}
    foreign: list = []
    for f in gj["features"]:
        nid = f["properties"].get("NUTS_ID") or f["properties"].get("id")
        if nid in m:
            geoms.setdefault(m[nid], []).append(shape(f["geometry"]))
        elif str(f["properties"].get("CNTR_CODE") or str(nid)[:2]) in ("PT", "FR"):
            foreign.append(shape(f["geometry"]))      # neighbours: their cells are never snapped to Spain
    missing = sorted(set(cfg.provinces()) - set(geoms))
    if missing:
        log.warning("GISCO: no polygon for provinces %s", missing)
    feats = [{"type": "Feature", "properties": {"prov": k, "name": P.name(k)}, "geometry": mapping(unary_union(v))}
             for k, v in sorted(geoms.items())]
    out.write_text(json.dumps({"type": "FeatureCollection", "features": feats}), encoding="utf-8")
    ff = [{"type": "Feature", "properties": {"name": "PT+FR"}, "geometry": mapping(unary_union(foreign))}] if foreign else []
    foreign_out.write_text(json.dumps({"type": "FeatureCollection", "features": ff}), encoding="utf-8")
    if not keep_raw(cfg, "gisco") and Path(src).parent == cfg.path("raw"):
        remove_path(src)
    return out


def load_boundaries(cfg) -> dict[int, object]:
    from shapely.geometry import shape

    with open(cfg.path("interim") / "provinces.geojson", encoding="utf-8") as fh:
        gj = json.load(fh)
    return {int(f["properties"]["prov"]): shape(f["geometry"]) for f in gj["features"]}


# --------------------------------------------------------------------------------------- population grid
# Population weights come from 1-km population grids:
#   census2021 (default): Eurostat Census 2021 grid (EPSG:3035, 1 km), total AND 65+ residents per cell — a
#                         census count, not a model, and the only open 1-km grid with an age breakdown.
#   ghsl:                 JRC GHS-POP R2023A (epoch 2020, 30 arc-seconds), a modelled disaggregation of census
#                         counts (used by Ballester et al. 2023). Fallback for any province whose census total
#                         does not match INE (e.g. if a grid release omitted the Canaries), and the sensitivity
#                         comparison of exposure weighting (outputs/exposure_quality).
CENSUS_TOTAL = ("T", "TOT_P", "OBS_VALUE_T", "POPULATION", "POP")
CENSUS_65 = ("Y_GE65", "OBS_VALUE_Y_GE65", "POP_GE65")


# never snapped to a Spanish province (not in NUTS, so not covered by foreign.geojson): Andorra, Gibraltar
SNAP_EXCLUDE = [(1.40, 42.42, 1.80, 42.67), (-5.37, 36.10, -5.33, 36.16)]   # W, S, E, N
NO_SNAP_PROVS = {51, 52}         # Ceuta, Melilla: next to Morocco (not in NUTS either)


def assign_provinces(cfg, lon: np.ndarray, lat: np.ndarray, snap_km: float | None = None,
                     return_snapped: bool = False):
    """INE code of the province polygon containing each point (0 = outside Spain). Points within ``snap_km``
    (sources.popgrid.coast_snap_km, default 2 km) of a province but inside no polygon — populated cells whose
    centre falls just outside the generalised 1:1M coastline, estuaries, harbours — go to the nearest province,
    unless they lie in Portugal/France (interim/foreign.geojson), Andorra or Gibraltar."""
    import shapely
    from shapely import contains_xy

    lon = np.asarray(lon, float)
    lat = np.asarray(lat, float)
    polys = load_boundaries(cfg)
    prov = np.zeros(len(lon), dtype=int)
    for code, geom in polys.items():
        minx, miny, maxx, maxy = geom.bounds
        cand = np.where((prov == 0) & (lon >= minx) & (lon <= maxx) & (lat >= miny) & (lat <= maxy))[0]
        if len(cand):
            inside = contains_xy(geom, lon[cand], lat[cand])
            prov[cand[inside]] = code
    snapped = np.zeros(len(lon), dtype=bool)
    snap_km = float(cfg.get_path("sources.popgrid.coast_snap_km", 2.0)) if snap_km is None else snap_km
    if snap_km > 0:
        free = prov == 0
        for w, s, e, n in SNAP_EXCLUDE:
            free &= ~((lon >= w) & (lon <= e) & (lat >= s) & (lat <= n))
        ff = cfg.path("interim") / "foreign.geojson"
        if ff.exists():
            from shapely.geometry import shape

            for f in json.loads(ff.read_text(encoding="utf-8"))["features"]:
                g = shape(f["geometry"])
                minx, miny, maxx, maxy = g.bounds
                c = np.where(free & (lon >= minx) & (lon <= maxx) & (lat >= miny) & (lat <= maxy))[0]
                if len(c):
                    free[c[contains_xy(g, lon[c], lat[c])]] = False
        elif not cfg.synthetic:
            log.warning("interim/foreign.geojson missing: coastal snapping disabled (rebuild with `heatmort download static`)")
            free[:] = False
        idx = np.where(free)[0]
        if len(idx):
            best = np.full(len(idx), np.inf)
            bestp = np.zeros(len(idx), dtype=int)
            pts = shapely.points(lon[idx], lat[idx])
            dlat = snap_km / 111.2
            for code, geom in polys.items():
                if code in NO_SNAP_PROVS:
                    continue
                minx, miny, maxx, maxy = geom.bounds
                dlon = dlat / max(np.cos(np.radians((miny + maxy) / 2)), 0.3)
                c = np.where((lon[idx] >= minx - dlon) & (lon[idx] <= maxx + dlon) & (lat[idx] >= miny - dlat) & (lat[idx] <= maxy + dlat))[0]
                if not len(c):
                    continue
                d = shapely.distance(geom, pts[c])                 # degrees; converted with the local scale
                km = d * 111.2 * np.sqrt((1 + np.cos(np.radians(lat[idx][c])) ** 2) / 2)
                better = km < best[c]
                best[c[better]] = km[better]
                bestp[c[better]] = code
            ok = best <= snap_km
            prov[idx[ok]] = bestp[ok]
            snapped[idx[ok]] = True
    return (prov, snapped) if return_snapped else prov


def ghsl_points(cfg, src_tif: str | Path | None = None) -> pd.DataFrame:
    """GHSL POP 2020 (30 arc-seconds) cropped to Spain: lat, lon, pop of every populated cell."""
    import rasterio
    from rasterio.windows import Window, from_bounds

    tmp_zip = None
    if src_tif is None:
        tmp_zip = cfg.path("raw") / "ghsl_pop.zip"
        http_download(cfg["sources"]["ghsl"]["url"], tmp_zip, min_bytes=1_000_000)
        with zipfile.ZipFile(tmp_zip) as z:
            tif = [n for n in z.namelist() if n.lower().endswith(".tif")][0]
            z.extract(tif, cfg.path("raw"))
            src_tif = cfg.path("raw") / tif
    with rasterio.open(src_tif) as ds:
        win = from_bounds(*SPAIN_BBOX, transform=ds.transform).round_offsets().round_lengths()
        win = win.intersection(Window(0, 0, ds.width, ds.height))
        arr = ds.read(1, window=win, masked=True).filled(0).astype("float64")
        tr = ds.window_transform(win)
    arr[arr < 0] = 0
    rows, cols = np.nonzero(arr > 0)
    df = pd.DataFrame({"lat": tr.f + (rows + 0.5) * tr.e, "lon": tr.c + (cols + 0.5) * tr.a, "pop": arr[rows, cols]})
    if tmp_zip is not None:
        remove_path(src_tif)                 # the extracted GeoTIFF; the zip is kept if requested
        if not keep_raw(cfg, "ghsl"):
            remove_path(tmp_zip)
    return df


def _pick(cols: list[str], names: tuple[str, ...]) -> str | None:
    up = {c.upper(): c for c in cols}
    return next((up[n] for n in names if n in up), None)


def _census_chunks(path: Path, chunksize: int = 500_000):
    """Yield DataFrames with GRD_ID, T, Y_GE65 from the census grid (zip with CSV or GeoPackage, or the bare file)."""
    import sqlite3

    path = Path(path)
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            csvs = [n for n in names if n.lower().endswith(".csv")]
            gpkgs = [n for n in names if n.lower().endswith(".gpkg")]
            for n in sorted(csvs, key=lambda n: -z.getinfo(n).file_size):
                with z.open(n) as fh:
                    head = fh.readline().decode("utf-8-sig", "replace")
                if "GRD_ID" in head.upper():
                    with z.open(n) as fh:
                        yield from _census_csv(fh, chunksize, _sep(head))
                    return
            if gpkgs:
                g = max(gpkgs, key=lambda n: z.getinfo(n).file_size)
                out = path.parent / Path(g).name
                with z.open(g) as src, open(out, "wb") as dst:
                    while chunk := src.read(1 << 24):
                        dst.write(chunk)
                try:
                    yield from _census_chunks(out, chunksize)
                finally:
                    remove_path(out)
                return
        raise ValueError(f"{path.name}: no CSV with a GRD_ID column and no GeoPackage inside ({names[:10]})")
    if path.suffix.lower() == ".csv":
        with open(path, "rb") as fh:
            head = fh.readline().decode("utf-8-sig", "replace")
        with open(path, "rb") as fh:
            yield from _census_csv(fh, chunksize, _sep(head))
        return
    if path.suffix.lower() == ".gpkg":
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            tabs = [r[0] for r in con.execute("SELECT table_name FROM gpkg_contents")]
            for t in tabs:
                cols = [r[1] for r in con.execute(f'PRAGMA table_info("{t}")')]
                gid, tot, y65 = _pick(cols, ("GRD_ID",)), _pick(cols, CENSUS_TOTAL), _pick(cols, CENSUS_65)
                if gid and tot:
                    sel = ", ".join(f'"{c}"' for c in (gid, tot, y65) if c)
                    cur = con.execute(f'SELECT {sel} FROM "{t}"')
                    while rows := cur.fetchmany(chunksize):
                        df = pd.DataFrame(rows, columns=[c for c in ("GRD_ID", "T", "Y_GE65") if c != "Y_GE65" or y65])
                        yield df
                    return
            raise ValueError(f"{path.name}: no layer with GRD_ID and a total-population column")
        finally:
            con.close()
    raise ValueError(f"unsupported census grid file {path}")


def _sep(header: str) -> str:
    return ";" if header.count(";") > header.count(",") else ","


def _census_csv(fh, chunksize: int, sep: str = ","):
    reader = pd.read_csv(fh, chunksize=chunksize, dtype=str, sep=sep, encoding="utf-8-sig", keep_default_na=False,
                         na_values=["", "NA", "NaN"])
    for chunk in reader:
        cols = list(chunk.columns)
        gid, tot, y65 = _pick(cols, ("GRD_ID",)), _pick(cols, CENSUS_TOTAL), _pick(cols, CENSUS_65)
        if not gid or not tot:
            raise ValueError(f"census grid CSV: GRD_ID / total columns not found in {cols}")
        out = pd.DataFrame({"GRD_ID": chunk[gid], "T": chunk[tot]})
        if y65:
            out["Y_GE65"] = chunk[y65]
        yield out


def census_points(cfg, src: str | Path | None = None) -> pd.DataFrame:
    """Eurostat Census 2021 1-km grid -> lat, lon (cell centres, from EPSG:3035), pop, pop65 inside the Spain bbox.
    Disclosure-controlled cells (negative codes / blanks) give pop 0 and pop65 NaN (filled later)."""
    from ..exposure import laea

    tmp = None
    if src is None:
        tmp = cfg.path("raw") / Path(cfg["sources"]["census_grid"]["url"]).name
        http_download(cfg["sources"]["census_grid"]["url"], tmp, min_bytes=1_000_000)
        src = tmp
    w, s, e, n = SPAIN_BBOX
    frames = []
    for ch in _census_chunks(Path(src)):
        lon, lat, _res = laea.parse_grd_id(ch["GRD_ID"].to_numpy())
        keep = np.isfinite(lon) & (lon >= w) & (lon <= e) & (lat >= s) & (lat <= n)
        if not keep.any():
            continue
        tot = pd.to_numeric(ch["T"], errors="coerce").to_numpy(float)[keep]
        p65 = pd.to_numeric(ch["Y_GE65"], errors="coerce").to_numpy(float)[keep] if "Y_GE65" in ch else np.full(keep.sum(), np.nan)
        tot = np.where(np.isfinite(tot) & (tot > 0), tot, 0.0)
        p65 = np.where(np.isfinite(p65) & (p65 >= 0), np.minimum(p65, tot), np.nan)
        frames.append(pd.DataFrame({"lat": lat[keep], "lon": lon[keep], "pop": tot, "pop65": p65}))
    if tmp is not None and not keep_raw(cfg, "census_grid"):
        remove_path(tmp)
    if not frames:
        raise ValueError("census grid: no cell inside the Spain bounding box")
    df = pd.concat(frames, ignore_index=True)
    return df[df["pop"] > 0].reset_index(drop=True)


def _ine_reference(cfg, year: int = 2021) -> pd.DataFrame | None:
    """INE population (all ages and 65+) per province on 1 January ``year`` (for the grid checks)."""
    f = cfg.path("interim") / "population.parquet"
    if not f.exists():
        return None
    pop = pd.read_parquet(f)
    pop = pop[pop["sex"] == "all"]
    yy = year if year in set(pop["year"]) else int(pop["year"].iloc[(pop["year"] - year).abs().argmin()])
    p = pop[pop["year"] == yy]
    tot = p[p["group"] == "all"].groupby("prov")["pop"].sum()
    o65 = p[p["group"].isin(["65-74", "75-84", "+85"])].groupby("prov")["pop"].sum()
    return pd.DataFrame({"ine_pop": tot, "ine_pop65": o65, "ine_share65": o65 / tot}).reset_index()


def build_popgrid(cfg, src_tif: str | Path | None = None, census_src: str | Path | None = None) -> Path:
    """interim/pop_points.parquet: one row per populated 1-km cell — lat, lon, pop, pop65 (residents aged 65+),
    prov (INE code by point-in-polygon), src (census2021 | ghsl). Per province the census grid is used when its
    total matches INE within ``sources.popgrid.ine_tolerance``; otherwise GHSL (pop65 = pop × INE 65+ share).
    interim/pop_grid_totals.json records the source and the grid/INE ratios per province."""
    out = cfg.path("interim") / "pop_points.parquet"
    if out.exists():
        return out
    primary = cfg.get_path("sources.popgrid.primary", "census2021")
    tol = float(cfg.get_path("sources.popgrid.ine_tolerance", 0.10))
    compare = bool(cfg.get_path("sources.popgrid.compare_ghsl", True))
    ine = _ine_reference(cfg)
    provs = list(cfg.provinces())
    cen = None
    if primary == "census2021":
        try:
            cen = census_points(cfg, census_src)
            cen["prov"], cen["snapped"] = assign_provinces(cfg, cen["lon"].to_numpy(), cen["lat"].to_numpy(), return_snapped=True)
            cen = cen[cen["prov"] > 0]
        except Exception as e:  # noqa: BLE001
            log.warning("census 2021 grid unavailable (%s): GHSL is used for every province", e)
            cen = None
    use_census: dict[int, bool] = {}
    info: dict[int, dict] = {}
    tot_c = cen.groupby("prov")["pop"].sum() if cen is not None else pd.Series(dtype=float)
    ine_i = ine.set_index("prov") if ine is not None else None
    for p in provs:
        c = float(tot_c.get(p, 0.0))
        ref = float(ine_i.loc[p, "ine_pop"]) if ine_i is not None and p in ine_i.index else np.nan
        ratio = c / ref if np.isfinite(ref) and ref > 0 else np.nan
        ok = c > 0 and (abs(ratio - 1) <= tol if np.isfinite(ratio) else True)
        use_census[p] = ok
        info[p] = {"census_pop": c, "ine_pop": ref, "census_ine_ratio": ratio}
    need_ghsl = [p for p in provs if not use_census[p]]
    gh = None
    if need_ghsl or compare or src_tif is not None:
        try:
            gh = ghsl_points(cfg, src_tif)
            gh["prov"] = assign_provinces(cfg, gh["lon"].to_numpy(), gh["lat"].to_numpy())
            gh = gh[gh["prov"] > 0].reset_index(drop=True)
        except Exception as e:  # noqa: BLE001
            if need_ghsl:
                raise RuntimeError(f"GHSL needed for provinces {need_ghsl} but failed: {e}") from e
            log.warning("GHSL comparison grid unavailable (%s)", e)
    frames = []
    share = ine_i["ine_share65"] if ine_i is not None else pd.Series(dtype=float)
    for p in provs:
        if use_census[p]:
            d = cen[cen["prov"] == p].copy()
            src = "census2021"
        elif gh is not None:
            d = gh[gh["prov"] == p].copy()
            d["pop65"] = np.nan
            src = "ghsl"
            if primary == "census2021":
                log.warning("province %s: census grid total %.0f vs INE %.0f -> GHSL weights", p, info[p]["census_pop"], info[p]["ine_pop"])
        else:
            continue
        # 65+ missing (GHSL, or disclosure-controlled census cells): cell pop × province 65+ share
        sh = float(share.get(p, np.nan)) if len(share) else np.nan
        if not np.isfinite(sh):
            d65 = d["pop65"].sum() / d.loc[d["pop65"].notna(), "pop"].sum() if d["pop65"].notna().any() else 0.2
            sh = float(d65)
        d["pop65"] = d["pop65"].fillna(d["pop"] * sh)
        d["src"] = src
        frames.append(d)
        snapped_pop = float(d.loc[d["snapped"], "pop"].sum()) if "snapped" in d else 0.0
        info[p].update({"src": src, "grid_pop": float(d["pop"].sum()), "grid_pop65": float(d["pop65"].sum()),
                        "snapped_coast_pop": snapped_pop,
                        "cells": int(len(d)), "grid_share65": float(d["pop65"].sum() / max(d["pop"].sum(), 1e-9)),
                        "ine_share65": sh})
    df = pd.concat(frames, ignore_index=True)[["lat", "lon", "pop", "pop65", "prov", "src"]]
    atomic_write_parquet(df, out)
    if gh is not None and compare:
        atomic_write_parquet(gh[gh["prov"].isin(provs)][["lat", "lon", "pop", "prov"]], cfg.path("interim") / "pop_points_ghsl.parquet")
    write_json({int(k): v for k, v in info.items()}, cfg.path("interim") / "pop_grid_totals.json")
    srcs = df.groupby("src")["prov"].nunique().to_dict()
    log.info("population grid: %d populated cells, %.1f M people (%.1f M aged 65+); provinces by source %s",
             len(df), df["pop"].sum() / 1e6, df["pop65"].sum() / 1e6, srcs)
    return out


# --------------------------------------------------------------------------------------- INE / Eurostat
AGE_BANDS_5Y = [(0, 4), (5, 9), (10, 14), (15, 19), (20, 24), (25, 29), (30, 34), (35, 39), (40, 44), (45, 49),
                (50, 54), (55, 59), (60, 64), (65, 69), (70, 74), (75, 79), (80, 84), (85, 200)]
MOMO_AGE = {"0-14": (0, 14), "15-44": (15, 44), "45-64": (45, 64), "65-74": (65, 74), "75-84": (75, 84), "+85": (85, 200)}


def _age_from_label(lbl: str) -> tuple[int, int] | str | None:
    s = P.strip_accents(str(lbl)).lower()
    if "todas" in s or s.strip() in ("total", "all"):
        return "all"
    m = re.search(r"(\d+)\s*(?:a|-|y)\s*(\d+)", s)
    if m and "mas" not in s:
        return int(m.group(1)), int(m.group(2))
    m = re.search(r"(\d+)\s*(?:y|o)?\s*mas", s) or re.search(r"(\d+)\s*\+", s)
    if m:
        return int(m.group(1)), 200
    return None


def parse_ine_population(js: list) -> pd.DataFrame:
    """INE wstempus DATOS_TABLA JSON -> prov, sex (M/F/all), age_lo, age_hi, year, pop (1 January)."""
    rows = []
    for ser in js:
        parts = [p.strip() for p in str(ser.get("Nombre", "")).split(".") if p.strip()]
        prov = next((P.resolve(p) for p in parts if P.resolve(p)), None)
        if prov is None:
            continue
        low = [P.strip_accents(p).lower() for p in parts]
        sex = "F" if any("mujer" in p for p in low) else "M" if any("hombre" in p for p in low) else "all"
        age = None
        for p in parts:
            a = _age_from_label(p)
            if a is not None:
                age = a
                break
        if age is None:
            continue
        lo, hi = (0, 200) if age == "all" else age
        for d in ser.get("Data", []):
            if d.get("Valor") is None:
                continue
            ts = pd.to_datetime(d.get("Fecha"), unit="ms", errors="coerce") if isinstance(d.get("Fecha"), (int, float)) \
                else pd.to_datetime(d.get("Fecha"), errors="coerce")
            if ts is pd.NaT or ts is None or pd.isna(ts):
                continue
            if ts.month != 1:      # keep 1 January stocks
                continue
            rows.append((prov, sex, lo, hi, int(ts.year), float(d["Valor"])))
    df = pd.DataFrame(rows, columns=["prov", "sex", "age_lo", "age_hi", "year", "pop"])
    return df.drop_duplicates(["prov", "sex", "age_lo", "age_hi", "year"])


def parse_jsonstat(js: dict) -> pd.DataFrame:
    """Minimal JSON-stat 2.0 reader (Eurostat statistics API)."""
    ids, sizes = js["id"], js["size"]
    cats = []
    for d in ids:
        idx = js["dimension"][d]["category"]["index"]
        inv = sorted(idx, key=lambda k: idx[k]) if isinstance(idx, dict) else list(idx)
        cats.append(inv)
    vals = js["value"]
    items = vals.items() if isinstance(vals, dict) else enumerate(vals)
    rows = []
    for flat, v in items:
        flat = int(flat)
        coords = []
        for s in reversed(sizes):
            coords.append(flat % s)
            flat //= s
        coords = coords[::-1]
        rows.append([cats[i][c] for i, c in enumerate(coords)] + [v])
    return pd.DataFrame(rows, columns=ids + ["value"])


def eurostat_population(cfg) -> pd.DataFrame:
    import requests

    geos = [n for codes in P.table()["nuts3_list"] for n in codes]
    base = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/demo_r_pjangrp3"
    params = [("format", "JSON"), ("lang", "EN")] + [("geo", g) for g in geos]
    r = requests.get(base, params=params, timeout=300)
    r.raise_for_status()
    df = parse_jsonstat(r.json())
    m = P.nuts3_to_prov()
    df = df[df["geo"].isin(m)].copy()
    df["prov"] = df["geo"].map(m)
    df["sex"] = df["sex"].map({"T": "all", "M": "M", "F": "F"})

    def age(a):
        if a == "TOTAL":
            return (0, 200)
        if a == "Y_LT5":
            return (0, 4)
        if a in ("Y_GE85", "Y_GE90"):
            return (int(a[4:]), 200)
        mm = re.match(r"Y(\d+)-(\d+)", a)
        return (int(mm.group(1)), int(mm.group(2))) if mm else None

    df["band"] = df["age"].map(age)
    df = df[df["band"].notna() & df["sex"].notna()]
    df = df[~df["age"].isin(["Y_GE90", "Y85-89"])] if (df["age"] == "Y_GE85").any() else df
    df["age_lo"] = df["band"].map(lambda b: b[0])
    df["age_hi"] = df["band"].map(lambda b: b[1])
    df["year"] = df["time"].astype(int)
    df = df.groupby(["prov", "sex", "age_lo", "age_hi", "year"], as_index=False)["value"].sum().rename(columns={"value": "pop"})
    return df


def to_momo_groups(pop5: pd.DataFrame) -> pd.DataFrame:
    """5-year bands -> MoMo disjoint groups + all; columns prov, sex, group, year, pop (+ share 80+ for meta-regression)."""
    out = []
    tot = pop5[(pop5["age_lo"] == 0) & (pop5["age_hi"] == 200)]
    bands = pop5[~((pop5["age_lo"] == 0) & (pop5["age_hi"] == 200))]
    for g, (lo, hi) in MOMO_AGE.items():
        sel = bands[(bands["age_lo"] >= lo) & (bands["age_hi"] <= hi)]
        out.append(sel.groupby(["prov", "sex", "year"], as_index=False)["pop"].sum().assign(group=g))
    # "all ages" per sex: the published total where it exists, else the sum of the 5-year bands (some sources
    # give totals only for both sexes combined)
    tot_g = tot.groupby(["prov", "sex", "year"], as_index=False)["pop"].sum()
    band_g = bands.groupby(["prov", "sex", "year"], as_index=False)["pop"].sum()
    have = set(map(tuple, tot_g[["prov", "sex", "year"]].to_numpy().tolist()))
    extra = band_g[[(p, s, y) not in have for p, s, y in band_g[["prov", "sex", "year"]].to_numpy().tolist()]]
    out.append(pd.concat([tot_g, extra], ignore_index=True).assign(group="all"))
    g = pd.concat(out, ignore_index=True)
    s80 = bands[bands["age_lo"] >= 80].groupby(["prov", "sex", "year"])["pop"].sum()
    allp = g[g["group"] == "all"].set_index(["prov", "sex", "year"])["pop"]
    share = (s80 / allp).rename("share80").reset_index()
    return g.merge(share, on=["prov", "sex", "year"], how="left")


def build_population(cfg) -> Path:
    import requests

    out = cfg.path("interim") / "population.parquet"
    if out.exists():
        return out
    pop5 = None
    try:
        url = cfg["sources"]["ine"]["api"].format(table=cfg["sources"]["ine"]["population_table"])
        r = requests.get(url, timeout=300)
        r.raise_for_status()
        pop5 = parse_ine_population(r.json())
        if pop5["prov"].nunique() < 50:
            raise ValueError(f"INE table gave only {pop5['prov'].nunique()} provinces")
        src = f"INE table {cfg['sources']['ine']['population_table']}"
    except Exception as e:  # noqa: BLE001
        log.warning("INE population failed (%s); falling back to Eurostat demo_r_pjangrp3", e)
        pop5 = eurostat_population(cfg)
        src = "Eurostat demo_r_pjangrp3"
    g = to_momo_groups(pop5)
    g["source"] = src
    atomic_write_parquet(g, out)
    log.info("population from %s: %d provinces, years %d-%d", src, g["prov"].nunique(), g["year"].min(), g["year"].max())
    return out


def daily_population(pop: pd.DataFrame, dates: pd.DatetimeIndex, sex: str, groups: list[str]) -> pd.DataFrame:
    """Linear interpolation of 1-January stocks to daily values (constant extrapolation at the ends)."""
    p = pop[(pop["sex"] == sex) & (pop["group"].isin(groups))].groupby(["prov", "year"], as_index=False).agg(
        pop=("pop", "sum"), share80=("share80", "first"))
    rows = []
    t = dates.values.astype("datetime64[D]").astype(float)
    for prov, d in p.groupby("prov"):
        x = pd.to_datetime(d["year"].astype(str) + "-01-01").values.astype("datetime64[D]").astype(float)
        o = np.argsort(x)
        rows.append(pd.DataFrame({"prov": prov, "date": dates, "pop": np.interp(t, x[o], d["pop"].values[o]),
                                  "share80": np.interp(t, x[o], d["share80"].fillna(d["share80"].mean()).values[o])}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["prov", "date", "pop", "share80"])


def build_edes(cfg) -> Path | None:
    """INE weekly death estimates (EDeS) by province, for the MoMo cross-check."""
    import requests

    out = cfg.path("interim") / "edes_weekly.parquet"
    if out.exists():
        return out
    url = cfg["sources"]["ine"]["api"].format(table=cfg["sources"]["ine"]["edes_table"])
    try:
        r = requests.get(url, timeout=300)
        r.raise_for_status()
    except Exception as e:  # noqa: BLE001
        log.warning("EDeS download failed: %s (cross-check skipped)", e)
        return None
    rows = []
    for ser in r.json():
        parts = [p.strip() for p in str(ser.get("Nombre", "")).split(".") if p.strip()]
        prov = next((P.resolve(p) for p in parts if P.resolve(p)), None)
        low = " ".join(P.strip_accents(p).lower() for p in parts)
        if prov is None or "acumulad" in low or "variacion" in low:
            continue
        for d in ser.get("Data", []):
            if d.get("Valor") is None:
                continue
            per = str(d.get("T3_Periodo") or d.get("FK_Periodo") or "")
            m = re.search(r"(\d+)", per)
            if not m:
                continue
            rows.append((prov, int(d.get("Anyo")), int(m.group(1)), float(d["Valor"])))
    df = pd.DataFrame(rows, columns=["prov", "iso_year", "iso_week", "edes_deaths"]).drop_duplicates(["prov", "iso_year", "iso_week"])
    atomic_write_parquet(df, out)
    return out


def build_flu(cfg) -> Path | None:
    """Optional: ERVISS national weekly ILI/ARI rates for Spain (no open regional series exists)."""
    if not cfg.get_path("sources.flu.enabled", False):
        return None
    out = cfg.path("interim") / "flu_weekly.parquet"
    if out.exists():
        return out
    try:
        df = pd.read_csv(cfg["sources"]["flu"]["url"])
    except Exception as e:  # noqa: BLE001
        log.warning("flu download failed: %s", e)
        return None
    cols = {c.lower(): c for c in df.columns}
    cc = cols.get("countryname") or cols.get("country")
    df = df[df[cc].astype(str).str.contains("Spain", case=False)]
    yw = cols.get("yearweek") or cols.get("survtype")
    df["iso_year"] = df[yw].astype(str).str.slice(0, 4).astype(int)
    df["iso_week"] = df[yw].astype(str).str.extract(r"W(\d+)")[0].astype(float)
    ind = cols.get("indicator")
    val = cols.get("value")
    keep = df[[ind, "iso_year", "iso_week", val]].rename(columns={ind: "indicator", val: "value"})
    wide = keep.pivot_table(index=["iso_year", "iso_week"], columns="indicator", values="value", aggfunc="mean").reset_index()
    wide.columns = [str(c).lower().replace(" ", "_") for c in wide.columns]
    atomic_write_parquet(wide, out)
    return out
