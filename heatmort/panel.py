"""The analysis panel: one row per province × day × subgroup, in ONE parquet file (panel/panel.parquet).

Rows start ``exposure_spinup_days`` before the first death date so that 21-day lags are available; such
rows, provisional days, COVID years (when excluded) and days with missing exposures have ``use == False``.
MoMo's own baseline and attribution columns (base*, momo_heat, momo_cold) are carried as BENCHMARKS
only; model feature lists are white-listed (heatmort.features) and never include them.

Subgroups with ``weights: pop65`` (the 65+ age groups) get exposures weighted by where residents aged 65+
live (Census 2021 grid): tmean, tmax, ... are replaced by tmean_65, tmax_65, ... (the all-resident versions
stay available as <name>_wtot). ``covid_deaths`` (ISCIII, by date of death and province of residence) is
merged for the all-age subgroups when interim/covid_deaths.parquet exists (COVID stress test).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import provinces as P
from .data import holidays_es, momo
from .data import static as S
from .utils import atomic_write_parquet, get_logger, write_json

log = get_logger("panel")
T0 = pd.Timestamp("2015-01-01")


def load_exposures(cfg) -> pd.DataFrame:
    files = sorted(cfg.path("interim").glob("exposures_*.parquet"))
    if not files:
        raise FileNotFoundError("no interim/exposures_<year>.parquet: run `heatmort exposures` first")
    exp = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return exp[exp["prov"].isin(cfg.provinces())].drop_duplicates(["prov", "date"]).sort_values(["prov", "date"])


def add_calendar(df: pd.DataFrame, cfg) -> pd.DataFrame:
    d = df["date"]
    df["year"] = d.dt.year
    df["month"] = d.dt.month
    df["doy"] = d.dt.dayofyear
    df["dow"] = d.dt.dayofweek
    iso = d.dt.isocalendar()
    df["iso_year"] = iso["year"].astype(int)
    df["iso_week"] = iso["week"].astype(int)
    df["time"] = (d - T0).dt.days
    hol = holidays_es.table(sorted(df["prov"].unique()), sorted(df["year"].unique()))
    h = hol.assign(holiday=1)[["prov", "date", "holiday", "national"]].rename(columns={"national": "holiday_national"})
    df = df.merge(h, on=["prov", "date"], how="left")
    df["holiday"] = df["holiday"].fillna(0).astype(int)
    df["holiday_national"] = df["holiday_national"].astype("boolean").fillna(False).astype(int)
    covid_years = set(cfg.get_path("covid.years", [2020, 2021, 2022]))
    df["covid"] = df["year"].isin(covid_years).astype(int)
    tab = P.table().set_index("ine_code")
    df["climate_zone"] = df["prov"].map(tab["climate_zone"])
    df["ccaa"] = df["prov"].map(tab["ccaa"])
    return df


AGE_WEIGHTED = ("tmean", "tmax", "tmin", "tday", "tnight", "humidex_mean", "humidex_max")


def use_age_weights(df: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """Replace exposures by their 65+-weighted versions where available; keep the originals as *_wtot."""
    done = False
    for c in AGE_WEIGHTED:
        c65 = f"{c}_65"
        if c in df and c65 in df and df[c65].notna().any():
            df[f"{c}_wtot"] = df[c]
            df[c] = df[c65].where(df[c65].notna(), df[c])
            done = True
    return df, done


def build(cfg) -> Path:
    interim = cfg.path("interim")
    from .data import outcome as OC

    deaths = OC.load(cfg)          # an alternative daily outcome (outcome.file), else MoMo deaths
    if deaths is None:
        deaths = pd.read_parquet(interim / "deaths_province.parquet")
    deaths = deaths[deaths["prov"].isin(cfg.provinces())]
    exp = load_exposures(cfg)
    pop = pd.read_parquet(interim / "population.parquet")
    start = pd.Timestamp(f"{cfg['years']['start']}-01-01")
    end = pd.Timestamp(f"{cfg['years']['end']}-12-31")
    spin = start - pd.Timedelta(days=int(cfg["years"]["exposure_spinup_days"]))
    exp = exp[(exp["date"] >= spin) & (exp["date"] <= end)]
    audit: dict = {}
    frames = []
    cov_f = interim / "covid_deaths.parquet"
    covid = pd.read_parquet(cov_f) if cov_f.exists() else None
    for name, spec in cfg["panel"]["subgroups"].items():
        sex, age = spec["sex"], spec["age"]
        try:
            dd = momo.subgroup(deaths, sex=sex, age=age, audit=audit)
        except ValueError as e:
            log.warning("subgroup %s skipped: %s", name, e)
            continue
        prov_flag = deaths.groupby(["prov", "date"])["provisional"].max().reset_index()
        dd = dd.merge(prov_flag, on=["prov", "date"], how="left")
        groups = ["all"] if age == "all" else ([age] if isinstance(age, str) else list(age))
        dates = pd.date_range(spin, end, freq="D")
        pp = S.daily_population(pop, dates, "all" if sex == "all" else sex, groups)
        df = exp.merge(dd, on=["prov", "date"], how="left").merge(pp, on=["prov", "date"], how="left")
        wkind = spec.get("weights", "pop")
        if wkind == "pop65":
            df, ok = use_age_weights(df)
            if not ok:
                log.warning("subgroup %s: no 65+-weighted exposures in interim/exposures_*.parquet; all-resident weights used", name)
                wkind = "pop"
        df["exposure_weights"] = wkind
        if covid is not None and age == "all":
            cv = covid[covid["sex"] == sex][["prov", "date", "covid_deaths"]]
            df = df.merge(cv, on=["prov", "date"], how="left")
            df.loc[df["date"] < covid["date"].min(), "covid_deaths"] = 0.0     # before the pandemic
        df["subgroup"] = name
        frames.append(df)
    panel = pd.concat(frames, ignore_index=True)
    panel = panel.rename(columns={"obs": "deaths"})
    panel = add_calendar(panel, cfg)
    panel["provisional"] = panel["provisional"].astype("boolean").fillna(False).astype(bool)
    mode = cfg.get_path("covid.mode", "exclude")
    core = ["tmean"]
    use = panel["deaths"].notna() & ~panel["provisional"] & panel[core].notna().all(axis=1) & (panel["date"] >= start)
    if mode == "exclude":
        use &= panel["covid"] == 0
    panel["use"] = use
    panel = panel.sort_values(["subgroup", "prov", "date"]).reset_index(drop=True)
    out = cfg.path("panel") / "panel.parquet"
    atomic_write_parquet(panel, out)
    summary = {"outcome": cfg.get_path("outcome.name", "deaths (all causes, MoMo)") if OC.configured(cfg) else "deaths (all causes, MoMo)",
               "rows": len(panel), "subgroups": sorted(panel["subgroup"].unique().tolist()),
               "provinces": int(panel["prov"].nunique()), "date_min": str(panel["date"].min().date()),
               "date_max": str(panel["date"].max().date()), "use_rows_all": int(panel.loc[panel["subgroup"] == "all", "use"].sum()),
               "covid_mode": mode, "columns": list(panel.columns), "audit": audit,
               "exposure_weights": panel.groupby("subgroup")["exposure_weights"].first().to_dict(),
               "covid_deaths": bool("covid_deaths" in panel)}
    write_json(summary, cfg.path("panel") / "panel_summary.json")
    log.info("panel: %d rows, %d provinces, %s..%s", len(panel), summary["provinces"], summary["date_min"], summary["date_max"])
    return out


def load(cfg, subgroup: str = "all", columns: list[str] | None = None) -> pd.DataFrame:
    p = cfg.path("panel") / "panel.parquet"
    df = pd.read_parquet(p, filters=[("subgroup", "==", subgroup)], columns=columns)
    keys = [c for c in ("prov", "date") if c in df.columns]
    return df.sort_values(keys).reset_index(drop=True) if keys else df
