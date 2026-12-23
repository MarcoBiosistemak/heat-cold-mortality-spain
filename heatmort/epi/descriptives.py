"""Table 1 — mortality, population and environment by province and autonomous community.

All figures refer to the days used in the analyses (COVID years and provisional days excluded):
  deaths per year, crude death rate per 100,000, summer/winter daily-death ratio (JJAS vs DJFM);
  population, share aged 65+ and 80+ (INE), share living in urban cells (≥ 1,500 residents/km², the
  EU-OECD "urban centre" density, from the 1-km census grid), share of residents aged 65+ living in rural
  cells (< 300/km²), population-weighted elevation of residence (ETOPO, when available);
  mean daily temperature, P1/P99, summer mean Tmax, tropical nights (Tnight ≥ 20 °C) and hot nights
  (≥ 25 °C) per year, summer Humidex and UTCI, pollutant means (O₃ MDA8, PM2.5, PM10, NO₂).
Autonomous communities: sums of counts and population-weighted means of the province values.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import panel as PN
from .. import provinces as P
from ..utils import get_logger

log = get_logger("epi.descriptives")

ENV_COLS = ["tmean", "tmax", "tmin", "tnight", "humidex_mean", "utci_mean", "ws_mean", "rh_mean", "o3_mda8", "pm25", "pm10", "no2"]


def settlement(cfg) -> pd.DataFrame | None:
    """Urban share and rural-elderly share per province from the 1-km population grid."""
    f = cfg.path("interim") / "pop_points.parquet"
    if not f.exists():
        return None
    p = pd.read_parquet(f)
    area = np.where(p.get("src", pd.Series("census2021", index=p.index)) == "census2021", 1.0,
                    (111.2 / 120) ** 2 * np.cos(np.radians(p["lat"])))
    dens = p["pop"] / area
    p = p.assign(urban=dens >= 1500, rural=dens < 300)
    g = p.groupby("prov")
    out = pd.DataFrame({"urban_share": g.apply(lambda d: d.loc[d["urban"], "pop"].sum() / d["pop"].sum(), include_groups=False),
                        "rural_share": g.apply(lambda d: d.loc[d["rural"], "pop"].sum() / d["pop"].sum(), include_groups=False)})
    if "pop65" in p:
        out["rural65_share"] = g.apply(lambda d: d.loc[d["rural"], "pop65"].sum() / max(d["pop65"].sum(), 1e-9), include_groups=False)
    ef = cfg.path("interim") / "elevation_offsets.parquet"
    if ef.exists():
        e = pd.read_parquet(ef)
        e = e[(e["kind"] == "pop") & (e["source"] == "era5land")].set_index("prov")
        out["resident_elev_m"] = e["z_pop"]
    return out.reset_index()


def age_shares(cfg) -> pd.DataFrame | None:
    f = cfg.path("interim") / "population.parquet"
    if not f.exists():
        return None
    pop = pd.read_parquet(f)
    pop = pop[pop["sex"] == "all"]
    tot = pop[pop["group"] == "all"].groupby(["prov", "year"])["pop"].sum()
    o65 = pop[pop["group"].isin(["65-74", "75-84", "+85"])].groupby(["prov", "year"])["pop"].sum()
    o85 = pop[pop["group"] == "+85"].groupby(["prov", "year"])["pop"].sum()
    d = pd.DataFrame({"share65": o65 / tot, "share85": o85 / tot}).reset_index()
    return d.groupby("prov")[["share65", "share85"]].mean().reset_index()


def province_table(cfg) -> pd.DataFrame:
    cols = ["prov", "date", "year", "month", "deaths", "pop", "share80", "use"] + ENV_COLS
    df = PN.load(cfg, "all")
    df = df[[c for c in cols if c in df.columns]]
    u = df[df["use"] & df["deaths"].notna()]
    years = u.groupby("prov")["date"].nunique() / 365.25
    rows = []
    for p, g in u.groupby("prov"):
        summer = g["month"].isin([6, 7, 8, 9])
        winter = g["month"].isin([12, 1, 2, 3])
        ny = years[p]
        r = {"prov": int(p), "years": ny, "deaths_per_year": g["deaths"].sum() / ny, "pop": g["pop"].mean(),
             "crude_rate100k": g["deaths"].sum() / ny / g["pop"].mean() * 1e5, "share80": g["share80"].mean(),
             "summer_winter_ratio": g.loc[summer, "deaths"].mean() / g.loc[winter, "deaths"].mean() if winter.any() else np.nan}
        x = g["tmean"]
        r.update({"tmean": x.mean(), "tmean_p1": x.quantile(0.01), "tmean_p99": x.quantile(0.99),
                  "tmax_summer": g.loc[summer, "tmax"].mean() if "tmax" in g else np.nan})
        if "tnight" in g:
            r["tropical_nights_py"] = (g["tnight"] >= 20).sum() / ny
            r["hot_nights_py"] = (g["tnight"] >= 25).sum() / ny
        for c in ("humidex_mean", "utci_mean"):
            if c in g:
                r[f"{c}_summer"] = g.loc[summer, c].mean()
        for c in ("ws_mean", "rh_mean", "o3_mda8", "pm25", "pm10", "no2"):
            if c in g:
                r[c] = g[c].mean()
        rows.append(r)
    out = pd.DataFrame(rows)
    for extra in (age_shares(cfg), settlement(cfg)):
        if extra is not None:
            out = out.merge(extra, on="prov", how="left")
    out["ccaa"] = out["prov"].map(P.ccaa_map())
    out["province"] = out["prov"].map(P.name)
    return out


def ccaa_table(prov: pd.DataFrame) -> pd.DataFrame:
    sums = ["deaths_per_year", "pop"]
    means = [c for c in prov.columns if c not in sums + ["prov", "ccaa", "province", "years"] and pd.api.types.is_numeric_dtype(prov[c])]
    rows = []
    for cc, g in prov.groupby("ccaa"):
        w = g["pop"].to_numpy(float)
        r = {"ccaa": cc, "ccaa_name": P.CCAA_NAMES.get(cc, cc), "n_prov": len(g), "deaths_per_year": g["deaths_per_year"].sum(),
             "pop": g["pop"].sum()}
        for c in means:
            v = g[c].to_numpy(float)
            ok = np.isfinite(v)
            r[c] = float(np.average(v[ok], weights=w[ok])) if ok.any() and w[ok].sum() > 0 else np.nan
        r["crude_rate100k"] = r["deaths_per_year"] / r["pop"] * 1e5
        rows.append(r)
    return pd.DataFrame(rows)


def run(cfg) -> dict[str, pd.DataFrame]:
    p = province_table(cfg)
    return {"descriptives_province": p, "descriptives_ccaa": ccaa_table(p)}
