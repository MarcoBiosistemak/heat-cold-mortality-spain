"""MoMo (ISCIII) daily deaths: discover the CSV link, download, parse, harmonise, sanity-check.

File layout (verified on a real extract, Oct 2026): comma-separated, quoted, UTF-8, columns
  ambito, cod_ambito, cod_ine_ambito, nombre_ambito, cod_sexo, nombre_sexo, cod_gedad, nombre_gedad,
  fecha_defuncion, defunciones_observadas, defunciones_estimadas_base, defunciones_estimadas_base_q01,
  defunciones_estimadas_base_q99, defunciones_atrib_exc_temp, defunciones_atrib_def_temp
``ambito`` in {nacional, ccaa, provincia}. Observed deaths are NOT integers: MoMo corrects notified
deaths for reporting delay (last 28 days) and civil-registry coverage (≈94% of the population), and
revises recent days retroactively, so the last ``provisional_days`` are flagged provisional.

Age groups overlap (+65 and +85 overlap the 10-year bands): only the disjoint set
0-14 / 15-44 / 45-64 / 65-74 / 75-84 / +85 (or "all") is ever summed.
"""
from __future__ import annotations

import gzip
import io
import re
import shutil
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .. import provinces as P
from ..utils import Manifest, atomic_write_parquet, get_logger, http_download, write_json

log = get_logger("momo")

COLUMNS = ["ambito", "cod_ambito", "cod_ine_ambito", "nombre_ambito", "cod_sexo", "nombre_sexo", "cod_gedad",
           "nombre_gedad", "fecha_defuncion", "defunciones_observadas", "defunciones_estimadas_base",
           "defunciones_estimadas_base_q01", "defunciones_estimadas_base_q99", "defunciones_atrib_exc_temp",
           "defunciones_atrib_def_temp"]
RENAME = {"defunciones_observadas": "obs", "defunciones_estimadas_base": "base",
          "defunciones_estimadas_base_q01": "base_q01", "defunciones_estimadas_base_q99": "base_q99",
          "defunciones_atrib_exc_temp": "momo_heat", "defunciones_atrib_def_temp": "momo_cold"}
DISJOINT_AGES = ["0-14", "15-44", "45-64", "65-74", "75-84", "+85"]

# national monthly totals of MoMo temperature-attributable deaths (MoMo query tool, given by the user)
NATIONAL_ATTRIB_REFERENCE = {"2025-12": 278, "2026-01": 909, "2026-06": 938, "2026-07": 2026, "2026-08": 2162,
                             "2026-09": 558}


# ----------------------------------------------------------------------------------------------- download
def _header_ok(first_line: str) -> bool:
    cols = [c.strip().strip('"').lower() for c in first_line.strip().split(",")]
    return set(COLUMNS).issubset(cols)


def discover_links(panel_html: str, base: str) -> list[str]:
    """Find candidate CSV links on the MoMo panel ("Los datos están disponibles aquí en formato CSV")."""
    from urllib.parse import urljoin

    links = []
    # anchors whose text is "aquí" (any accent/mojibake) placed near "CSV"
    for m in re.finditer(r"<a[^>]+href=[\"']([^\"']+)[\"'][^>]*>\s*aqu[íi\xc3\xad]+\s*</a>", panel_html, flags=re.I):
        ctx = panel_html[m.end(): m.end() + 200]
        if "csv" in ctx.lower():
            links.insert(0, urljoin(base, m.group(1)))
        else:
            links.append(urljoin(base, m.group(1)))
    for m in re.finditer(r"href=[\"']([^\"']*(?:data|csv)[^\"']*)[\"']", panel_html, flags=re.I):
        u = urljoin(base, m.group(1))
        if u not in links:
            links.append(u)
    return links


def download(cfg, force: bool = False) -> Path:
    """Download the full daily CSV once per day into raw/momo/momo_YYYYMMDD.csv.gz (older copies removed)."""
    import requests

    raw_dir = cfg.path("raw") / "momo"
    raw_dir.mkdir(parents=True, exist_ok=True)
    today = date.today().strftime("%Y%m%d")
    dest = raw_dir / f"momo_{today}.csv.gz"
    if dest.exists() and not force:
        log.info("MoMo already downloaded today: %s", dest)
        return dest
    src = cfg["sources"]["momo"]
    urls = list(src.get("urls", []))
    s = requests.Session()
    try:
        r = s.get(src["panel_url"], timeout=60)
        if r.ok:
            urls += [u for u in discover_links(r.text, r.url) if u not in urls]
    except Exception as e:  # noqa: BLE001
        log.warning("could not read the MoMo panel %s: %s", src["panel_url"], e)
    tmp = raw_dir / f".momo_{today}.csv"
    for u in urls:
        try:
            log.info("trying MoMo URL %s", u)
            http_download(u, tmp, timeout=int(src.get("timeout_s", 600)), retries=2, wait=10, session=s,
                          min_bytes=10_000)
            with open(tmp, encoding="utf-8", errors="replace") as fh:
                if _header_ok(fh.readline()):
                    with open(tmp, "rb") as fi, gzip.open(dest, "wb", compresslevel=6) as fo:
                        shutil.copyfileobj(fi, fo)
                    tmp.unlink()
                    for old in raw_dir.glob("momo_*.csv.gz"):
                        if old != dest:
                            old.unlink()
                    Manifest(cfg.path("interim") / "manifest_momo.json").mark(today, url=u, bytes=dest.stat().st_size)
                    log.info("MoMo saved to %s (%.1f MB)", dest, dest.stat().st_size / 1e6)
                    return dest
            log.warning("URL %s did not return the expected MoMo header", u)
            tmp.unlink()
        except Exception as e:  # noqa: BLE001
            log.warning("MoMo URL %s failed: %s", u, e)
    raise RuntimeError("no MoMo URL worked; set sources.momo.urls in the config (see docs/RUNNING.md)")


def latest_raw(cfg) -> Path:
    files = sorted((cfg.path("raw") / "momo").glob("momo_*.csv*"))
    if not files:
        raise FileNotFoundError("no MoMo file in raw/momo: run `heatmort download momo` first")
    return files[-1]


# ----------------------------------------------------------------------------------------------- parse
def _norm_sex(code, name) -> str:
    s = f"{code} {name}".lower()
    if "mujer" in s or s.strip().startswith("6") or s.strip().startswith("2 "):
        return "F"
    if "hombre" in s or s.strip().startswith("1 "):
        return "M"
    return "all"


def _norm_age(code, name) -> str:
    c = str(code).strip().strip('"')
    if c.lower() in ("all", "todos", "total", "todas", ""):
        return "all"
    return c


def read_raw(path: str | Path, ambitos=("provincia", "nacional", "ccaa"), chunksize: int = 2_000_000) -> pd.DataFrame:
    """Read the MoMo CSV explicitly as UTF-8 (never the locale default), keep the requested ``ambito`` levels."""
    dtypes = {c: "string" for c in COLUMNS[:9]}
    out = []
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="strict", newline="") as fh:
        for chunk in pd.read_csv(fh, dtype=dtypes, chunksize=chunksize, quotechar='"', skipinitialspace=True,
                                 keep_default_na=False, na_values=[""]):   # "NA" = Navarra, not missing
            chunk.columns = [c.strip().strip('"') for c in chunk.columns]
            chunk = chunk[chunk["ambito"].str.lower().isin(ambitos)]
            out.append(chunk)
    df = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=COLUMNS)
    for c in ["nombre_ambito", "nombre_sexo", "nombre_gedad"]:
        df[c] = df[c].astype(str).map(P.fix_mojibake)
    return df


def harmonise(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (province long table, national+ccaa table, audit dict)."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["fecha_defuncion"], format="%Y-%m-%d")
    df["sex"] = [_norm_sex(a, b) for a, b in zip(df["cod_sexo"], df["nombre_sexo"])]
    df["age"] = [_norm_age(a, b) for a, b in zip(df["cod_gedad"], df["nombre_gedad"])]
    for c in RENAME:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.rename(columns=RENAME)
    audit: dict = {"sex_codes": sorted(map(str, df[["cod_sexo", "nombre_sexo"]].drop_duplicates().itertuples(index=False))),
                   "age_codes": sorted(map(str, df[["cod_gedad", "nombre_gedad"]].drop_duplicates().itertuples(index=False))),
                   "ambitos": df["ambito"].value_counts().to_dict()}
    prov = df[df["ambito"].str.lower() == "provincia"].copy()
    by_code = prov["cod_ine_ambito"].map(P.resolve)
    by_name = prov["nombre_ambito"].map(P.resolve)
    by_iso = prov["cod_ambito"].map(P.resolve)
    code = by_code.where(by_code.notna(), by_name).where(lambda s: s.notna(), by_iso)
    mismatch = prov.loc[by_code.notna() & by_name.notna() & (by_code != by_name), ["cod_ine_ambito", "nombre_ambito"]].drop_duplicates()
    audit["province_code_name_mismatches"] = mismatch.astype(str).values.tolist()
    if len(mismatch):
        log.warning("cod_ine_ambito and nombre_ambito disagree for %d provinces; using the name: %s", len(mismatch), mismatch.values.tolist())
        code = by_name.where(by_name.notna(), code)
    unresolved = prov.loc[code.isna(), ["cod_ambito", "cod_ine_ambito", "nombre_ambito"]].drop_duplicates()
    audit["unresolved_provinces"] = unresolved.astype(str).values.tolist()
    if len(unresolved):
        log.warning("could not map %d province labels: %s", len(unresolved), unresolved.values.tolist()[:10])
    prov["prov"] = code
    prov = prov[prov["prov"].notna()].copy()
    prov["prov"] = prov["prov"].astype(int)
    audit["n_provinces"] = int(prov["prov"].nunique())
    audit["province_code_examples"] = (prov[["prov", "cod_ambito", "cod_ine_ambito", "nombre_ambito"]]
                                       .drop_duplicates("prov").sort_values("prov").astype(str).values.tolist())
    keep = ["date", "prov", "sex", "age", "obs", "base", "base_q01", "base_q99", "momo_heat", "momo_cold"]
    prov = prov[keep].sort_values(["prov", "sex", "age", "date"]).reset_index(drop=True)
    agg = df[df["ambito"].str.lower().isin(["nacional", "ccaa"])][["ambito", "cod_ambito", "nombre_ambito", "date", "sex", "age"] + list(RENAME.values())]
    audit["date_min"], audit["date_max"] = str(df["date"].min().date()), str(df["date"].max().date())
    audit["non_integer_obs_share"] = float((prov["obs"] % 1 != 0).mean()) if len(prov) else None
    return prov, agg.reset_index(drop=True), audit


def subgroup(deaths: pd.DataFrame, sex: str = "all", age="all", audit: dict | None = None) -> pd.DataFrame:
    """Daily series per province for one stratum. Ages are summed ONLY over the disjoint set."""
    d = deaths[deaths["sex"] == sex]
    vals = ["obs", "base", "base_q01", "base_q99", "momo_heat", "momo_cold"]
    if age == "all":
        direct = d[d["age"] == "all"]
        if len(direct):
            out = direct
        else:
            out = d[d["age"].isin(DISJOINT_AGES)]
            if out["age"].nunique() < len(DISJOINT_AGES):
                raise ValueError(f"cannot build all-ages series for sex={sex}: missing disjoint age groups")
    else:
        ages = [age] if isinstance(age, str) else list(age)
        bad = [a for a in ages if a not in DISJOINT_AGES]
        if bad:
            raise ValueError(f"age groups {bad} are not in the disjoint set {DISJOINT_AGES} (never sum +65 with bands)")
        out = d[d["age"].isin(ages)]
    # quantiles are not additive: q01/q99 of a sum are approximated by summing (conservative band)
    res = out.groupby(["prov", "date"], as_index=False)[vals].sum(min_count=1)
    if audit is not None and age == "all" and len(d[d["age"] == "all"]) and len(d[d["age"].isin(DISJOINT_AGES)]):
        a = d[d["age"] == "all"].groupby(["prov", "date"])["obs"].sum()
        b = d[d["age"].isin(DISJOINT_AGES)].groupby(["prov", "date"])["obs"].sum()
        j = pd.concat([a, b], axis=1, keys=["all", "sum"]).dropna()
        if len(j):
            audit.setdefault("all_vs_sum_disjoint", {})[sex] = {
                "rel_diff_total": float((j["sum"].sum() - j["all"].sum()) / max(j["all"].sum(), 1e-9)),
                "max_abs_daily": float((j["sum"] - j["all"]).abs().max())}
    return res.sort_values(["prov", "date"]).reset_index(drop=True)


def sanity_checks(agg: pd.DataFrame) -> dict:
    """National monthly totals vs the figures the user exported from MoMo's query tool."""
    nat = agg[(agg["ambito"].str.lower() == "nacional") & (agg["sex"] == "all") & (agg["age"] == "all")].copy()
    if not len(nat):
        return {"note": "no national all/all rows"}
    nat["month"] = nat["date"].dt.strftime("%Y-%m")
    m = nat.groupby("month")[["obs", "momo_heat", "momo_cold"]].sum()
    m["momo_temp"] = m["momo_heat"] + m["momo_cold"]
    out = {"monthly_obs_range": [float(m["obs"].min()), float(m["obs"].max())],
           "months_outside_30k_55k": [k for k, v in m["obs"].items() if not 30000 <= v <= 55000],
           "reference_temp_attrib": {}}
    for k, ref in NATIONAL_ATTRIB_REFERENCE.items():
        if k in m.index:
            out["reference_temp_attrib"][k] = {"momo_file": round(float(m.loc[k, "momo_temp"]), 1), "query_tool": ref}
    return out


def build(cfg, path: str | Path | None = None) -> Path:
    """raw MoMo CSV -> interim/deaths_province.parquet (+ national/ccaa + audit JSON)."""
    path = Path(path) if path else latest_raw(cfg)
    df = read_raw(path)
    prov, agg, audit = harmonise(df)
    m = re.search(r"(\d{8})", path.name)
    dl_date = datetime.strptime(m.group(1), "%Y%m%d").date() if m else date.today()
    cutoff = pd.Timestamp(dl_date - timedelta(days=int(cfg["sources"]["momo"]["provisional_days"])))
    prov["provisional"] = prov["date"] > cutoff
    audit["download_date"] = str(dl_date)
    audit["provisional_from"] = str(cutoff.date())
    audit["sanity"] = sanity_checks(agg)
    out = cfg.path("interim")
    atomic_write_parquet(prov, out / "deaths_province.parquet")
    atomic_write_parquet(agg, out / "deaths_national_ccaa.parquet")
    write_json(audit, out / "momo_audit.json")
    log.info("MoMo: %d provinces, %s..%s, provisional from %s", audit["n_provinces"], audit["date_min"],
             audit["date_max"], audit["provisional_from"])
    return out / "deaths_province.parquet"
