"""The 52 Spanish provinces: codes, names, NUTS3 mapping, time zones, holiday regions.

INE province codes (1..52) are the primary key everywhere in the pipeline (column ``prov``).
NUTS 2021 island units are mapped onto their provinces:
  Illes Balears (07)          <- ES531 Eivissa y Formentera, ES532 Mallorca, ES533 Menorca
  Las Palmas (35)             <- ES704 Fuerteventura, ES705 Gran Canaria, ES708 Lanzarote
  Santa Cruz de Tenerife (38) <- ES703 El Hierro, ES706 La Gomera, ES707 La Palma, ES709 Tenerife
Ceuta (51) = ES630 and Melilla (52) = ES640 are their own NUTS3 units.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from importlib import resources

import pandas as pd

BASQUE = (1, 20, 48)


@lru_cache(maxsize=1)
def table() -> pd.DataFrame:
    """The spatial units. HEATMORT_UNITS=/path/units.csv replaces the 52 Spanish provinces by another set of
    NUTS3-based units with the same columns (docs/ADAPTING.md)."""
    import os

    alt = os.environ.get("HEATMORT_UNITS")
    src = open(alt, "r", encoding="utf-8") if alt else resources.files("heatmort.resources").joinpath("provinces.csv").open("r", encoding="utf-8")
    with src as fh:
        # keep_default_na=False: Navarra's ISO code is "NA" (pandas would read it as missing)
        df = pd.read_csv(fh, dtype={"downslope_from_deg": str, "iso": str}, keep_default_na=False, na_values=[""])
    df["nuts3_list"] = df["nuts3"].str.split("|")
    df["downslope_from_deg"] = df["downslope_from_deg"].fillna("")
    return df


def all_codes() -> list[int]:
    return table()["ine_code"].astype(int).tolist()


def nuts3_to_prov() -> dict[str, int]:
    out: dict[str, int] = {}
    for _, r in table().iterrows():
        for n in r["nuts3_list"]:
            out[n] = int(r["ine_code"])
    return out


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def fix_mojibake(s: str) -> str:
    """Repair UTF-8 text that was decoded as Latin-1 ("AndalucÃ\xada" -> "Andalucía")."""
    if not isinstance(s, str) or ("Ã" not in s and "Â" not in s):
        return s
    try:
        return s.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        try:
            return s.encode("cp1252").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return s


def norm_name(s: str) -> str:
    s = strip_accents(fix_mojibake(str(s))).lower()
    s = re.sub(r"[^a-z0-9/ ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


_EXTRA_ALIASES = {
    1: ["alava", "araba", "araba alava", "alava araba"],
    3: ["alicante", "alacant"],
    7: ["baleares", "illes balears", "islas baleares", "balears illes", "balears"],
    12: ["castellon", "castello"],
    15: ["a coruna", "la coruna", "coruna a", "coruna"],
    20: ["gipuzkoa", "guipuzcoa"],
    25: ["lleida", "lerida"],
    17: ["girona", "gerona"],
    26: ["la rioja", "rioja la", "rioja"],
    31: ["navarra", "navarra comunidad foral de", "nafarroa"],
    32: ["ourense", "orense"],
    33: ["asturias", "asturias principado de"],
    35: ["las palmas", "palmas las"],
    38: ["santa cruz de tenerife", "s c tenerife", "tenerife"],
    46: ["valencia", "valencia/valencia"],
    48: ["bizkaia", "vizcaya"],
    28: ["madrid", "madrid comunidad de"],
    30: ["murcia", "murcia region de"],
}


@lru_cache(maxsize=1)
def alias_map() -> dict[str, int]:
    m: dict[str, int] = {}
    for _, r in table().iterrows():
        code = int(r["ine_code"])
        nm = norm_name(r["name"])
        m[nm] = code
        for part in nm.split("/"):
            m[part.strip()] = code
        m[str(r["iso"]).lower()] = code
        m[norm_name("es-" + str(r["iso"]))] = code
    for code, names in _EXTRA_ALIASES.items():
        for n in names:
            m[norm_name(n)] = code
    return m


def resolve(value) -> int | None:
    """Map an INE number, ISO 3166-2 code or (possibly mojibake) province name to the INE code."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    s = str(value).strip()
    if re.fullmatch(r"\d{1,2}(\.0)?", s):
        v = int(float(s))
        return v if 1 <= v <= 52 else None
    return alias_map().get(norm_name(s))


def info(code: int) -> pd.Series:
    t = table()
    return t.loc[t["ine_code"] == int(code)].iloc[0]


def name(code: int) -> str:
    return str(info(code)["name"])


def parse_sector(spec: str) -> tuple[float, float] | None:
    """'135-225' -> (135, 225); '300-30' wraps around north."""
    if not spec:
        return None
    a, b = spec.split("-")
    return float(a), float(b)


def in_sector(direction_deg, sector: tuple[float, float] | None):
    import numpy as np

    d = np.asarray(direction_deg, dtype=float) % 360.0
    if sector is None:
        return np.zeros_like(d, dtype=bool)
    a, b = sector
    return (d >= a) & (d <= b) if a <= b else (d >= a) | (d <= b)


# Comunidades y ciudades autónomas (codes as in provinces.csv / MoMo) — each runs its own health service
CCAA_NAMES = {"AN": "Andalucía", "AR": "Aragón", "AS": "Asturias", "IB": "Illes Balears", "CN": "Canarias",
              "CB": "Cantabria", "CL": "Castilla y León", "CM": "Castilla-La Mancha", "CT": "Cataluña",
              "VC": "Comunitat Valenciana", "EX": "Extremadura", "GA": "Galicia", "MD": "Madrid", "MC": "Murcia",
              "NC": "Navarra", "PV": "País Vasco", "RI": "La Rioja", "CE": "Ceuta", "ML": "Melilla"}
CCAA_HEALTH_SERVICE = {"AN": "SAS", "AR": "SALUD", "AS": "SESPA", "IB": "IB-Salut", "CN": "SCS", "CB": "SCS (Cantabria)",
                       "CL": "SACYL", "CM": "SESCAM", "CT": "CatSalut/ICS", "VC": "Conselleria de Sanitat (GVA)",
                       "EX": "SES", "GA": "SERGAS", "MD": "SERMAS", "MC": "SMS", "NC": "SNS-O", "PV": "Osakidetza",
                       "RI": "SERIS", "CE": "INGESA", "ML": "INGESA"}


def ccaa_of(code: int) -> str:
    return str(info(code)["ccaa"])


def ccaa_map() -> dict[int, str]:
    return {int(r["ine_code"]): str(r["ccaa"]) for _, r in table().iterrows()}
