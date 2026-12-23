"""Meteoalerta zones: which municipalities form each zone, which 1-km census cells fall in each zone, zone
populations, and the link between the 182 meteosalud zones of the national plan (Anexo II, by name) and the
six-digit Meteoalerta zone codes.

Sources (configurable under ``zones.sources``):
  - AEMET, "Detalle de municipios por zonas meteorológicas" (PDF): six-digit zone code + name, followed by the
    five-digit INE code and name of each municipality of the zone, one per line. Parsed with pypdf (pdftotext as
    a fallback). The four-digit section headers (e.g. "7548 Bizkaia") and the three-digit map labels are ignored.
  - GISCO LAU 2021 (1:1M, EPSG:4326) municipal polygons; LAU_ID = INE municipality code.
  - Optional override: inputs/meteoalerta_zone_municipalities.csv (zone_code, zone_name, muni_code) replaces the PDF.

Outputs (interim/zones/):
  zone_municipalities.parquet   zone_code, zone_name, prov, muni_code, muni_name
  zones.parquet                 zone_code, zone_name, prov, pop, pop65, pop_share, n_cells, n_munis
  zone_points.parquet           one row per populated census cell: lat, lon, pop, pop65, prov, zone_code
  meteosalud_map.parquet        Anexo II zone (prov, zone) -> zone_code, match score
  zones_check.json              validation summary (written also when the checks fail)
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from .. import provinces as P
from ..utils import atomic_write_parquet, get_logger, http_download, write_json

log = get_logger("zones")

ZONE_RE = re.compile(r"^\s*(\d{6})\s+(\S.*?)\s*$")
MUNI_RE = re.compile(r"^\s*(\d{5})\s+(\S.*?)\s*$")
DEFAULT_PDF = ("https://www.aemet.es/documentos/es/eltiempo/prediccion/avisos/plan_meteoalerta/"
               "detalle_municipios_zonas_meteorologicas.pdf")
DEFAULT_LAU = "https://gisco-services.ec.europa.eu/distribution/v2/lau/geojson/LAU_RG_01M_{year}_4326.geojson"


def zdir(cfg) -> Path:
    d = Path(cfg.path("interim")) / "zones"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _src(cfg, key: str, default):
    return cfg.get_path(f"zones.sources.{key}", default)


# ------------------------------------------------------------------------------------------------ PDF parsing
def pdf_text(path: Path) -> str:
    """Plain text of the PDF, page by page. pypdf first; a page it cannot read (the zone maps are huge vector
    drawings that exceed pypdf's token limits) is retried with pdfminer.six when installed, else skipped and
    logged. Map pages carry no listing, and the checks in run_static catch a skipped listing page (municipalities
    without a zone)."""
    from pypdf import PdfReader

    rd = PdfReader(str(path))
    pages, failed = [], []
    for i, pg in enumerate(rd.pages):
        try:
            pages.append(pg.extract_text() or "")
        except Exception:  # noqa: BLE001
            pages.append(_pdfminer_page(path, i))
            if not pages[-1]:
                failed.append(i + 1)
    if failed:
        log.warning("zones: %d of %d PDF pages could not be read (pages %s); usually map pages", len(failed), len(pages),
                    ",".join(map(str, failed[:40])))
    return "\n".join(pages)


def _pdfminer_page(path: Path, i: int) -> str:
    try:
        from pdfminer.high_level import extract_text
    except ImportError:
        return ""
    try:
        return extract_text(str(path), page_numbers=[i]) or ""
    except Exception:  # noqa: BLE001
        return ""


def parse_zone_listing(text: str) -> pd.DataFrame:
    """Lines '<6-digit zone code> <zone name>' open a zone; following '<5-digit INE code> <name>' lines are its
    municipalities. A municipality is kept only when its province (first two digits) matches the zone's province
    (digits 3-4 of the zone code) or the zone is an island zone (digits 3-4 above 52), which discards map legends
    and stray numbers. A zone's province is that of its municipalities."""
    rows, zone = [], None
    names: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.replace("\u00a0", " ").strip()
        if not line or line.startswith("©"):
            continue
        m = ZONE_RE.match(line)
        if m:
            code, nm = m.group(1), m.group(2).strip()
            zone = code
            if code not in names or len(nm) > len(names[code]):
                names[code] = nm
            continue
        m = MUNI_RE.match(line)
        if m and zone is not None:
            mc = m.group(1)
            # mainland zones carry the province in digits 3-4 (754801: 48 Bizkaia); island zones carry an island
            # section instead (659001 Gran Canaria, 645402 Mallorca: 90, 54 are not province codes)
            if mc[:2] == zone[2:4] or int(zone[2:4]) > 52:
                rows.append({"zone_code": int(zone), "muni_code": mc, "muni_name": m.group(2).strip()})
    df = pd.DataFrame(rows, columns=["zone_code", "muni_code", "muni_name"])
    if not len(df):
        return df.assign(zone_name=pd.Series(dtype=str), prov=pd.Series(dtype=int))
    df = df.drop_duplicates(["zone_code", "muni_code"])
    df["zone_name"] = df["zone_code"].astype(str).map(names)
    df["prov"] = df["muni_code"].str[:2].astype(int)
    return df[["zone_code", "zone_name", "prov", "muni_code", "muni_name"]]


def check_listing(df: pd.DataFrame, lau: pd.DataFrame | None = None) -> dict:
    """Validation: every municipality in exactly one zone; zones per province; LAU coverage when available."""
    dup = df.groupby("muni_code")["zone_code"].nunique()
    out = {"n_zones": int(df["zone_code"].nunique()), "n_munis": int(df["muni_code"].nunique()),
           "munis_in_2plus_zones": int((dup > 1).sum()),
           "zones_per_prov": {int(k): int(v) for k, v in df.groupby("prov")["zone_code"].nunique().items()},
           "zones": {int(z): {"name": g["zone_name"].iloc[0], "n_munis": int(len(g))} for z, g in df.groupby("zone_code")}}
    if lau is not None and len(lau):
        have = set(df["muni_code"])
        lau_codes = set(lau["muni_code"])
        miss = sorted(lau_codes - have)
        out.update({"lau_munis": len(lau_codes), "lau_without_zone": len(miss), "lau_without_zone_examples": miss[:30],
                    "listed_not_in_lau": len(have - lau_codes)})
        out["lau_without_zone_by_prov"] = {int(k): int(v) for k, v in pd.Series([m[:2] for m in miss]).astype(int).value_counts().items()} if miss else {}
    return out


def zone_municipalities(cfg) -> pd.DataFrame:
    out = zdir(cfg) / "zone_municipalities.parquet"
    if out.exists():
        return pd.read_parquet(out)
    ov = Path(str(cfg.get_path("zones.override_csv", "inputs/meteoalerta_zone_municipalities.csv")))
    if ov.exists():
        d = pd.read_csv(ov, dtype={"muni_code": str, "zone_code": int}, comment="#")
        d["muni_code"] = d["muni_code"].str.zfill(5)
        d["prov"] = d["muni_code"].str[:2].astype(int)
        if "muni_name" not in d:
            d["muni_name"] = ""
        log.info("zones: municipality list from %s (%d municipalities)", ov, len(d))
    elif cfg.synthetic:
        d = synthetic_listing(cfg)
    else:
        pdf = Path(cfg.path("raw")) / "zones" / "aemet_municipios_zonas.pdf"
        http_download(_src(cfg, "aemet_pdf", DEFAULT_PDF), pdf, min_bytes=100_000)
        text = pdf_text(pdf)
        (zdir(cfg) / "aemet_pdf_text.txt").write_text(text, encoding="utf-8")   # kept for debugging the parser
        d = parse_zone_listing(text)
        if not len(d):
            raise RuntimeError("no zone/municipality lines parsed from the AEMET PDF; see interim/zones/aemet_pdf_text.txt")
    d = d[d["prov"].isin(cfg.provinces())]
    atomic_write_parquet(d, out)
    return d


# ------------------------------------------------------------------------------------------------ municipalities
def lau_polygons(cfg) -> pd.DataFrame:
    """Spanish LAU polygons: muni_code, muni_name, geometry (WKB)."""
    out = zdir(cfg) / "lau_es.parquet"
    if out.exists():
        return pd.read_parquet(out)
    from shapely import to_wkb
    from shapely.geometry import shape

    gj_path = None
    for year in _src(cfg, "lau_years", [2021, 2022, 2023]):
        url = str(_src(cfg, "lau_url", DEFAULT_LAU)).format(year=year)
        dest = Path(cfg.path("raw")) / "zones" / f"lau_{year}.geojson"
        try:
            http_download(url, dest, min_bytes=1_000_000, retries=2, wait=10)
            gj_path = dest
            break
        except Exception as e:  # noqa: BLE001
            log.warning("LAU %s not available (%s)", year, e)
    if gj_path is None:
        raise RuntimeError("no GISCO LAU file could be downloaded (zones.sources.lau_url)")
    with open(gj_path, encoding="utf-8") as fh:
        gj = json.load(fh)
    rows = []
    for f in gj["features"]:
        pr = f["properties"]
        if str(pr.get("CNTR_CODE", "")) != "ES":
            continue
        code = str(pr.get("LAU_ID", "")).zfill(5)
        rows.append({"muni_code": code, "muni_name": pr.get("LAU_NAME", ""), "geometry": to_wkb(shape(f["geometry"]))})
    df = pd.DataFrame(rows)
    df["prov"] = df["muni_code"].str[:2].astype(int)
    atomic_write_parquet(df, out)
    return df


def assign_points(lau: pd.DataFrame, lon: np.ndarray, lat: np.ndarray, prov: np.ndarray) -> np.ndarray:
    """INE municipality code (str, '' if none) of each point, searched only among its own province's polygons;
    points outside every polygon (coastline generalisation) go to the nearest municipality of their province."""
    import shapely
    from shapely import from_wkb

    out = np.full(len(lon), "", dtype=object)
    for p in np.unique(prov):
        idx = np.flatnonzero(prov == p)
        sub = lau[lau["prov"] == p]
        if not len(sub):
            continue
        geoms = from_wkb(sub["geometry"].to_numpy())
        tree = shapely.STRtree(geoms)
        pts = shapely.points(lon[idx], lat[idx])
        pi, gi = tree.query(pts, predicate="within")
        codes = sub["muni_code"].to_numpy()
        out[idx[pi]] = codes[gi]
        miss = np.flatnonzero(out[idx] == "")
        if len(miss):
            near = tree.nearest(pts[miss])
            out[idx[miss]] = codes[near]
    return out


def build_zone_points(cfg) -> pd.DataFrame:
    """Census 1-km cells (interim/pop_points.parquet) with their Meteoalerta zone."""
    out = zdir(cfg) / "zone_points.parquet"
    if out.exists():
        return pd.read_parquet(out)
    zm = zone_municipalities(cfg)
    if cfg.synthetic:
        pts = synthetic_points(cfg, zm)
    else:
        pts = pd.read_parquet(Path(cfg.path("interim")) / "pop_points.parquet")
        pts = pts[pts["prov"].isin(cfg.provinces())].reset_index(drop=True)
        lau = lau_polygons(cfg)
        pts["muni_code"] = assign_points(lau, pts["lon"].to_numpy(float), pts["lat"].to_numpy(float), pts["prov"].to_numpy(int))
        m2z = zm.drop_duplicates("muni_code").set_index("muni_code")["zone_code"]
        pts["zone_code"] = pts["muni_code"].map(m2z)
        # provinces whose listing has a single zone (Ceuta, Melilla, some islands): every cell in that zone
        single = zm.groupby("prov")["zone_code"].agg(lambda s: s.iloc[0] if s.nunique() == 1 else np.nan).dropna()
        miss = pts["zone_code"].isna() & pts["prov"].isin(single.index)
        pts.loc[miss, "zone_code"] = pts.loc[miss, "prov"].map(single)
        # a cell in a municipality missing from the listing: zone of the nearest listed cell of the same province
        miss = pts["zone_code"].isna()
        if miss.any():
            from scipy.spatial import cKDTree

            for p in pts.loc[miss, "prov"].unique():
                ok = (pts["prov"] == p) & pts["zone_code"].notna()
                mm = miss & (pts["prov"] == p)
                if ok.any():
                    t = cKDTree(np.column_stack([pts.loc[ok, "lon"], pts.loc[ok, "lat"]]))
                    _, j = t.query(np.column_stack([pts.loc[mm, "lon"], pts.loc[mm, "lat"]]))
                    pts.loc[mm, "zone_code"] = pts.loc[ok, "zone_code"].to_numpy()[j]
            log.warning("zones: %d populated cells (%.0f residents) in municipalities without a listed zone were given the "
                        "zone of the nearest listed cell", int(miss.sum()), float(pts.loc[miss, "pop"].sum()))
        pts = pts.dropna(subset=["zone_code"])
        pts["zone_code"] = pts["zone_code"].astype(int)
    atomic_write_parquet(pts, out)
    return pts


def zone_table(cfg) -> pd.DataFrame:
    zm = zone_municipalities(cfg)
    pts = build_zone_points(cfg)
    agg = pts.groupby("zone_code").agg(pop=("pop", "sum"), pop65=("pop65", "sum"), n_cells=("pop", "size")).reset_index()
    names = zm.drop_duplicates("zone_code").set_index("zone_code")[["zone_name", "prov"]]
    z = names.join(agg.set_index("zone_code"), how="left").reset_index()
    z[["pop", "pop65", "n_cells"]] = z[["pop", "pop65", "n_cells"]].fillna(0)
    z["n_munis"] = z["zone_code"].map(zm.groupby("zone_code").size())
    z["pop_share"] = z["pop"] / z.groupby("prov")["pop"].transform("sum").replace(0, np.nan)
    z["province"] = z["prov"].map(P.name)
    z["ccaa"] = z["prov"].map(P.ccaa_map())
    return z


# ------------------------------------------------------------------------------------------------ Anexo II names
def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    stop = {"de", "del", "la", "las", "el", "los", "y", "e", "i", "zona", "en"}
    return " ".join(w for w in s.split() if w not in stop)


def _score(a: str, b: str, province_words: set[str]) -> float:
    ta = set(norm(a).split()) - province_words
    tb = set(norm(b).split()) - province_words
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    import difflib

    j = max(len(ta & tb) / len(ta | tb), 0.9 * difflib.SequenceMatcher(None, " ".join(sorted(ta)), " ".join(sorted(tb))).ratio())
    # prefixes (litoral/litoraleko, interior/barnealdea, etc. are handled by the shared stems)
    pre = sum(1 for x in ta for y in tb if x != y and (x.startswith(y[:5]) or y.startswith(x[:5])) and min(len(x), len(y)) >= 5)
    return j + 0.25 * pre / max(len(ta | tb), 1)


def match_meteosalud(cfg, thr: pd.DataFrame, zt: pd.DataFrame) -> pd.DataFrame:
    """Assign each Anexo II zone (by name, within its province) to one Meteoalerta zone code (Hungarian matching
    on name similarity; ties broken by order). Provinces with one zone on each side match trivially."""
    from scipy.optimize import linear_sum_assignment

    rows = []
    for p, a in thr.groupby("prov"):
        b = zt[zt["prov"] == p].reset_index(drop=True)
        a = a.reset_index(drop=True)
        if not len(b):
            continue
        pw = set(norm(P.name(int(p))).split()) | {w for n in P.name(int(p)).split("/") for w in norm(n).split()}
        S = np.array([[_score(x, y, pw) for y in b["zone_name"]] for x in a["zone"]])
        r, c = linear_sum_assignment(-S)
        for i, j in zip(r, c):
            rows.append({"prov": int(p), "zone": a.loc[i, "zone"], "zone_code": int(b.loc[j, "zone_code"]),
                         "zone_name": b.loc[j, "zone_name"], "match_score": float(S[i, j]),
                         "n_anexo": len(a), "n_meteoalerta": len(b)})
        for i in set(range(len(a))) - set(r):
            rows.append({"prov": int(p), "zone": a.loc[i, "zone"], "zone_code": np.nan, "zone_name": None,
                         "match_score": 0.0, "n_anexo": len(a), "n_meteoalerta": len(b)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ synthetic world
def synthetic_listing(cfg) -> pd.DataFrame:
    """Two zones per province (coast/interior); municipality codes invented."""
    rows = []
    for p in cfg.provinces():
        for k, nm in ((1, "litoral"), (2, "interior")):
            zc = int(f"99{p:02d}{k:02d}")
            for i in range(5):
                rows.append({"zone_code": zc, "zone_name": f"{P.name(p)} {nm}", "prov": p,
                             "muni_code": f"{p:02d}{k}{i:02d}", "muni_name": f"muni {p}-{k}-{i}"})
    return pd.DataFrame(rows)


def synthetic_points(cfg, zm: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    rows = []
    for p, g in zm.groupby("prov"):
        for zc in g["zone_code"].unique():
            n = 40
            pop = rng.lognormal(6, 1.2, n) * (2.0 if str(zc).endswith("01") else 1.0)
            rows.append(pd.DataFrame({"lat": 40 + rng.normal(0, 0.2, n), "lon": -3 + rng.normal(0, 0.2, n), "pop": pop,
                                      "pop65": pop * 0.2, "prov": p, "zone_code": int(zc), "muni_code": ""}))
    return pd.concat(rows, ignore_index=True)


# ------------------------------------------------------------------------------------------------ entry point
def run_static(cfg) -> dict:
    """Build every zone table; raise after writing zones_check.json if the listing fails its checks."""
    from ..epi import health_system as HS

    zm = zone_municipalities(cfg)
    lau = None if cfg.synthetic else lau_polygons(cfg)
    chk = check_listing(zm, None if lau is None else lau[lau["prov"].isin(cfg.provinces())])
    zt = zone_table(cfg)
    atomic_write_parquet(zt, zdir(cfg) / "zones.parquet")
    thr = HS.load_threshold_zones(cfg)
    if thr is not None:
        mp = match_meteosalud(cfg, thr, zt)
        atomic_write_parquet(mp, zdir(cfg) / "meteosalud_map.parquet")
        chk["meteosalud_unmatched"] = int(mp["zone_code"].isna().sum())
        chk["meteosalud_low_score"] = mp.loc[mp["match_score"] < 0.34, ["prov", "zone", "zone_name", "match_score"]].to_dict("records")
        chk["provinces_count_mismatch"] = sorted(int(p) for p, g in mp.groupby("prov") if g["n_anexo"].iloc[0] != g["n_meteoalerta"].iloc[0])
    chk["zone_pop_total"] = float(zt["pop"].sum())
    chk["zones_without_population"] = zt.loc[zt["pop"] <= 0, ["zone_code", "zone_name"]].to_dict("records")
    write_json(chk, zdir(cfg) / "zones_check.json")
    chk["provinces_without_zones"] = sorted(set(int(p) for p in cfg.provinces()) - set(int(p) for p in chk["zones_per_prov"]))
    # a few municipalities missing from the listing get the zone of the nearest listed cell (build_zone_points);
    # a province without any zone, or a municipality in two zones, means the listing was not parsed correctly
    bad = chk["munis_in_2plus_zones"] > 0 or bool(chk["provinces_without_zones"]) or chk.get("lau_without_zone", 0) > 0.05 * chk.get("lau_munis", 1)
    if bad:
        raise RuntimeError(f"zone listing failed its checks (see {zdir(cfg) / 'zones_check.json'})")
    log.info("zones: %d zones, %d municipalities, %.1f M residents; Anexo II unmatched %s", chk["n_zones"], chk["n_munis"],
             chk["zone_pop_total"] / 1e6, chk.get("meteosalud_unmatched"))
    return chk
