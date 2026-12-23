"""Population projections by province and age: Eurostat EUROPOP2025 regional baseline projections
(dataset proj_25rp5: population on 1 January by 5-year age group, sex, type of projection and NUTS 3 region,
2025-2100), aggregated from NUTS 3 to the 52 provinces (Baleares and the two Canary provinces are sums of
islands) and to MoMo's age groups -> interim/population_projections.parquet (prov, sex, group, year, pop).

How it enters the projections: age-specific mortality rates are held at their observed level, so the expected
(baseline) deaths of each age stratum scale with that stratum's population. The scale factor of a projection
period is chained so that levels from the two sources (INE observed, Eurostat projected) never mix:
    ratio(prov, stratum, period) = [mean projected pop in the period / projected pop in the first projection
                                    year]  x  [observed pop in the last observed year / mean observed pop over
                                    the years whose temperatures are re-used]
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .. import provinces as P
from ..data import static as S
from ..utils import atomic_write_parquet, get_logger

log = get_logger("projections.demography")

STRATA = {"age_lt65": ["0-14", "15-44", "45-64"], "age_65_74": ["65-74"], "age_75_84": ["75-84"], "age_85p": ["+85"]}
API = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/{code}"


def _age_band(code: str):
    c = str(code).upper()
    if c == "TOTAL":
        return (0, 200)
    if c == "Y_LT5":
        return (0, 4)
    m = re.fullmatch(r"Y_LT(\d+)", c)
    if m:
        return (0, int(m.group(1)) - 1)
    m = re.fullmatch(r"Y_GE(\d+)", c)
    if m:
        return (int(m.group(1)), 200)
    m = re.fullmatch(r"Y(\d+)-(\d+)", c)
    if m:
        return (int(m.group(1)), int(m.group(2)))
    return None


def disjoint_bands(codes: list[str]) -> list[str]:
    """Pick non-overlapping age bands that cover 0..open end: closed bands up to 5 years wide and the highest open
    band whose lower bound is reached contiguously by the closed bands (e.g. Y_LT5, Y5-9, ..., Y80-84, Y_GE85)."""
    bands = {c: _age_band(c) for c in codes}
    closed = sorted([(b, c) for c, b in bands.items() if b and b[1] < 200 and b[1] - b[0] <= 4])
    opened = sorted([(b[0], c) for c, b in bands.items() if b and b[1] == 200 and b[0] > 0])
    covered = 0
    for (lo, hi), _ in closed:
        if lo == covered:
            covered = hi + 1
    choice = [c for lo, c in opened if lo <= covered]
    top = None
    if choice:
        top = max((lo, c) for lo, c in opened if lo <= covered)
    keep = [c for (lo, hi), c in closed if top is None or hi < top[0]]
    return keep + ([top[1]] if top else [])


def parse(df: pd.DataFrame) -> pd.DataFrame:
    """Long Eurostat frame (dimension columns + value) -> prov, sex, age_lo, age_hi, year, pop."""
    d = df.copy()
    if "projection" in d:
        projs = d["projection"].unique().tolist()
        pick = "BSL" if "BSL" in projs else projs[0]
        d = d[d["projection"] == pick]
    if "unit" in d and d["unit"].nunique() > 1:
        d = d[d["unit"] == ("NR" if "NR" in set(d["unit"]) else d["unit"].iloc[0])]
    m = P.nuts3_to_prov()
    d = d[d["geo"].isin(m) & d["sex"].isin(["M", "F", "T"])].copy()
    keep = disjoint_bands(sorted(d["age"].unique()))
    d = d[d["age"].isin(keep + ["TOTAL"])]
    d["prov"] = d["geo"].map(m)
    d["sex"] = d["sex"].map({"T": "all", "M": "M", "F": "F"})
    b = d["age"].map(_age_band)
    d["age_lo"], d["age_hi"] = b.map(lambda x: x[0]), b.map(lambda x: x[1])
    d["year"] = d["time"].astype(int)
    d["value"] = pd.to_numeric(d["value"], errors="coerce")
    return d.groupby(["prov", "sex", "age_lo", "age_hi", "year"], as_index=False)["value"].sum().rename(columns={"value": "pop"})


def fetch(cfg) -> pd.DataFrame:
    """Download the regional projections for the Spanish NUTS 3 regions (chunks of regions per request)."""
    import requests

    pc = cfg["projections"]["demography"]
    geos = [n for codes in P.table()["nuts3_list"] for n in codes]
    last = None
    for code in pc["datasets"]:
        frames = []
        try:
            for i in range(0, len(geos), int(pc.get("geos_per_request", 8))):
                params = [("format", "JSON"), ("lang", "EN")] + [("geo", g) for g in geos[i:i + int(pc.get("geos_per_request", 8))]]
                r = requests.get(API.format(code=code), params=params, timeout=int(pc.get("timeout_s", 300)))
                r.raise_for_status()
                frames.append(S.parse_jsonstat(r.json()))
            out = parse(pd.concat(frames, ignore_index=True))
            if out["prov"].nunique() < 0.9 * len(P.all_codes()):
                raise ValueError(f"only {out['prov'].nunique()} provinces")
            log.info("population projections: %s, %d provinces, %d-%d", code, out["prov"].nunique(), out["year"].min(), out["year"].max())
            return out.assign(source=code)
        except Exception as e:  # noqa: BLE001
            last = e
            log.warning("Eurostat %s failed: %s", code, str(e)[:300])
    raise RuntimeError(f"no population projections could be downloaded: {last}")


def build(cfg, force: bool = False) -> pd.DataFrame | None:
    out = cfg.path("interim") / "population_projections.parquet"
    if out.exists() and not force:
        return pd.read_parquet(out)
    try:
        if cfg.synthetic:
            from ..synthetic import synthetic_population_projections

            pop5 = synthetic_population_projections(cfg)
        else:
            pop5 = fetch(cfg)
    except Exception as e:  # noqa: BLE001
        log.warning("population projections unavailable (%s): projections will use fixed demography only", e)
        return None
    g = S.to_momo_groups(pop5.drop(columns=[c for c in ("source",) if c in pop5]))
    g = g[g["prov"].isin(cfg.provinces())]
    atomic_write_parquet(g, out)
    return g


def _annual(df: pd.DataFrame, years: np.ndarray) -> pd.DataFrame:
    """Linear interpolation of (prov, group) series to every year (constant beyond the ends)."""
    rows = []
    for (p, grp), d in df.groupby(["prov", "group"]):
        d = d.sort_values("year")
        rows.append(pd.DataFrame({"prov": p, "group": grp, "year": years,
                                  "pop": np.interp(years, d["year"].to_numpy(float), d["pop"].to_numpy(float))}))
    return pd.concat(rows, ignore_index=True)


def strata_population(cfg, temp_years: list[int]) -> pd.DataFrame:
    """Per province x stratum (age strata + all): observed reference population (mean over the re-used temperature
    years) and, per projection period, the projected population on the observed level (chained ratio).
    Columns: prov, stratum, period, pop_obs, pop_period, ratio."""
    obs = pd.read_parquet(cfg.path("interim") / "population.parquet")
    obs = obs[(obs["sex"] == "all") & obs["prov"].isin(cfg.provinces())]
    proj = build(cfg)
    periods = [(int(a), int(b)) for a, b in cfg["projections"]["periods"]]
    oy = np.arange(min(temp_years), max(temp_years) + 1)
    rows = []
    groups = {**STRATA, "all": ["all"]}
    obs_a = _annual(obs[["prov", "group", "year", "pop"]], np.arange(obs["year"].min(), obs["year"].max() + 1))
    last_obs = int(obs["year"].max())
    if proj is not None:
        proj = proj[proj["sex"] == "all"]
        py = np.arange(int(proj["year"].min()), max(b for _, b in periods) + 1)
        proj_a = _annual(proj[["prov", "group", "year", "pop"]], py)
        first = int(proj["year"].min())
    for st, grps in groups.items():
        o = obs_a[obs_a["group"].isin(grps)].groupby(["prov", "year"])["pop"].sum()
        ref = o[o.index.get_level_values("year").isin(oy)].groupby("prov").mean()
        o_last = o.xs(last_obs, level="year")
        for p in ref.index:
            base = {"prov": int(p), "stratum": st, "pop_obs": float(ref[p])}
            rows.append({**base, "period": "present", "pop_period": float(ref[p]), "ratio": 1.0})
            if proj is None:
                continue
            q = proj_a[(proj_a["prov"] == p) & proj_a["group"].isin(grps)].groupby("year")["pop"].sum()
            if q.empty or first not in q.index:
                continue
            for a, b in periods:
                fut = q.loc[a:b].mean() if a >= first else q.loc[first:b].mean()
                r = float(fut / q.loc[first] * o_last.get(p, np.nan) / ref[p])
                rows.append({**base, "period": f"{a}-{b}", "pop_period": float(ref[p] * r), "ratio": r})
    return pd.DataFrame(rows)
