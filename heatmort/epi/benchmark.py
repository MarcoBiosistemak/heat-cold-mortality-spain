"""Benchmark against published state-of-the-art estimates for Spain (same target, same method family).

Summer heat-related deaths in Spain, all ages, all causes, heat = days above the MMT, forward attribution over
lag 0–21 (Gasparrini & Leone), exactly the quantity reported by:
  Janoš et al. 2025, Nature Medicine (EARLY-ADAPT): summers 1 June – 30 September 2022, 2023, 2024; models fitted on
      daily 2015–2019 data, attribution on Eurostat WEEKLY deaths divided by 7.
  Ballester et al. 2023, Nature Medicine: summer 30 May – 4 September 2022 (Eurostat weekly data).
  MoMo (ISCIII): its own temperature-attributable deaths (momo_heat column of the MoMo file), same windows.
Our estimates (95% Monte Carlo CIs), all from the province BLUP curves applied to every day with deaths (the
COVID-era 2022 included here, as in those papers):
  main               the main two-stage DLNM (all ages), daily MoMo deaths
  main_weekly7       the same curves with weekly deaths / 7 (the Janoš attribution input) -> effect of that choice
  age_sum            sum of the four age-stratum curves (<65, 65–74, 75–84, 85+), as the papers fit by age group
  janos_spec         the dlnm.sensitivity variant reproducing their specification (fit 2015–2019, no holiday term,
                     meta-predictors mean, IQR, share 80+), daily deaths
Differences to expect and report: the exposure (population-weighted ERA5-Land by province vs the papers' regional
averages), MoMo's delay-corrected counts vs Eurostat, and our longer fitting period.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import panel as PN
from ..models.dlnm import forward_mean
from ..utils import get_logger
from . import risk

log = get_logger("epi.benchmark")

PUBLISHED = [
    {"source": "Janoš et al. 2025, Nat Med", "window": "2022-06-01/2022-09-30", "an": 12135, "lo": 8207, "hi": 15431},
    {"source": "Janoš et al. 2025, Nat Med", "window": "2023-06-01/2023-09-30", "an": 8335, "lo": 5627, "hi": 10614},
    {"source": "Janoš et al. 2025, Nat Med", "window": "2024-06-01/2024-09-30", "an": 6743, "lo": 4655, "hi": 8513},
    {"source": "Ballester et al. 2023, Nat Med", "window": "2022-05-30/2022-09-04", "an": 11324, "lo": np.nan, "hi": np.nan},
]


def windows(cfg) -> list[str]:
    w = {r["window"] for r in PUBLISHED}
    years = sorted(PN.load(cfg, "all", columns=["date"])["date"].dt.year.unique())
    w |= {f"{y}-06-01/{y}-09-30" for y in years}
    return sorted(w)


def _weekly7(dates: pd.Series, y: np.ndarray) -> np.ndarray:
    iso = pd.to_datetime(dates).dt.isocalendar()
    key = iso["year"].astype(str) + "-" + iso["week"].astype(str)
    s = pd.Series(y).groupby(key.to_numpy()).transform(lambda v: v.sum() / 7 if v.notna().all() and len(v) == 7 else np.nan)
    return s.to_numpy(float)


def heat_an(row, g: pd.DataFrame, deaths: np.ndarray, L: int, draws: np.ndarray | None) -> tuple[np.ndarray, np.ndarray | None]:
    """Daily forward heat-attributable deaths (point and draws) for one province series."""
    x = g["tmean"].to_numpy(float)
    ns = risk.basis(row)
    B = ns(x) - ns(np.array([float(row["mmt"])]))
    heat = x > float(row["mmt"])
    fwd = forward_mean(deaths, L)
    an = np.where(heat, (1 - np.exp(-(B @ row["blup"]))) * fwd, 0.0)
    sims = None if draws is None else np.where(heat[:, None], (1 - np.exp(-(B @ draws.T))) * fwd[:, None], 0.0)
    return an, sims


def run(cfg) -> dict[str, pd.DataFrame]:
    b_main = risk.load_blup(cfg)
    if b_main is None:
        return {}
    L = int(cfg["dlnm"]["lag_max"])
    n_sim = int(cfg.get_path("dlnm.sensitivity_n_sim", 300))
    rng = np.random.default_rng(int(cfg.get("seed", 1)) + 11)
    sets = {"main": ("all", b_main[b_main["subgroup"] == "all"], "daily"),
            "main_weekly7": ("all", b_main[b_main["subgroup"] == "all"], "weekly7")}
    strata = ["age_lt65", "age_65_74", "age_75_84", "age_85p"]
    if set(strata) <= set(b_main["subgroup"]):
        sets["age_sum"] = ("strata", b_main[b_main["subgroup"].isin(strata)], "daily")
    sf = cfg.path("outputs") / "dlnm" / "sensitivity_blup.parquet"
    if sf.exists():
        s = pd.read_parquet(sf)
        s = s[(s["variant"] == "janos_spec") & (s["subgroup"] == "all")]
        if len(s):
            for c in ("blup", "blup_vcov", "knots", "boundary", "pcts", "blup_loading", "vcov_beta"):
                if c in s:
                    s[c] = s[c].map(lambda v: None if v is None else np.asarray(v, float))
            s["prov"] = s["prov"].astype(int)
            sets["janos_spec"] = ("all", s, "daily")
    wins = windows(cfg)
    panels: dict[str, pd.DataFrame] = {}
    rows = []
    for name, (kind, B, deaths_kind) in sets.items():
        tot_pt = {w: 0.0 for w in wins}
        tot_sim = {w: np.zeros(n_sim) for w in wins}
        tot_deaths = {w: 0.0 for w in wins}
        sgs = ["all"] if kind == "all" else strata
        for si, sg in enumerate(sgs):
            Z = risk.common_z(B if kind == "all" else B[B["subgroup"] == sg], n_sim, int(cfg.get("seed", 1)) + 101 * si + 13)
            if sg not in panels:
                panels[sg] = PN.load(cfg, sg, columns=["prov", "date", "tmean", "deaths", "provisional", "momo_heat"]
                                     if sg == "all" else ["prov", "date", "tmean", "deaths", "provisional"])
            pan = panels[sg]
            bb = B if kind == "all" else B[B["subgroup"] == sg]
            for _, r in bb.iterrows():
                g = pan[pan["prov"] == int(r["prov"])].sort_values("date").reset_index(drop=True)
                if g.empty:
                    continue
                y = np.where(g["provisional"].to_numpy(bool), np.nan, g["deaths"].to_numpy(float))
                if deaths_kind == "weekly7":
                    y = _weekly7(g["date"], y)
                draws = risk.joint_row_draws(r, n_sim, rng, Z)
                an, sims = heat_an(r, g, y, L, draws)
                d = g["date"]
                for w in wins:
                    a, b = (pd.Timestamp(v) for v in w.split("/"))
                    m = ((d >= a) & (d <= b)).to_numpy() & np.isfinite(an)
                    tot_pt[w] += float(np.nansum(an[m]))
                    tot_sim[w] += np.nansum(sims[m], axis=0)
                    tot_deaths[w] += float(np.nansum(y[m]))
        for w in wins:
            if tot_deaths[w] <= 0:
                continue
            lo, hi = np.quantile(tot_sim[w], [0.025, 0.975])
            rows.append({"estimate": name, "window": w, "an": tot_pt[w], "lo": lo, "hi": hi, "deaths": tot_deaths[w]})
    out = pd.DataFrame(rows)
    if "all" in panels and "momo_heat" in panels["all"]:
        pan = panels["all"]
        for w in wins:
            a, b = (pd.Timestamp(v) for v in w.split("/"))
            m = (pan["date"] >= a) & (pan["date"] <= b)
            if m.any() and pan.loc[m, "momo_heat"].notna().any():
                out = pd.concat([out, pd.DataFrame([{"estimate": "MoMo (ISCIII) own attribution", "window": w,
                                                     "an": float(pan.loc[m, "momo_heat"].sum()), "lo": np.nan, "hi": np.nan,
                                                     "deaths": float(pan.loc[m, "deaths"].sum())}])], ignore_index=True)
    pub = pd.DataFrame(PUBLISHED).rename(columns={"source": "estimate"})
    out = pd.concat([out, pub], ignore_index=True)
    out["published"] = out["estimate"].str.contains("et al")
    wide = out.pivot_table(index="window", columns="estimate", values="an").reset_index()
    return {"benchmark_published": out, "benchmark_wide": wide}
