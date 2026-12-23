"""Projected temperature-related deaths under climate change and population ageing.

Method (delta change, as in Gasparrini et al. 2017 Lancet Planet Health and Martínez-Solanas et al. 2021):
  1. Future daily temperature = the observed daily series of each province (complete years of the study period,
     the same exposure the DLNM was fitted on, e.g. the 65+-weighted mean temperature for the older strata)
     + the CMIP6 change of the matching calendar month (period mean minus base-period mean, per GCM and SSP).
  2. Expected deaths: the observed average deaths of each day of the year (smoothed, COVID years excluded) for
     every age stratum, scaled with that stratum's projected population (age-specific rates held constant).
  3. Attributable deaths with the province × stratum BLUP exposure–response curve (overall cumulative, lag
     0–21, forward perspective), split at the MMT into heat and cold; net = heat + cold.
  4. Uncertainty: the same Monte Carlo draws of the BLUP coefficients for every scenario (common random numbers),
     pooled across GCMs for the ensemble (equal weights); the ensemble point estimate is the GCM mean.
Adaptation scenarios: none; heat_reduced_<x> (log RR above the MMT multiplied by heat_factor, e.g. -50%);
mmt_shift (the whole curve moves with the period's annual-mean warming, i.e. full acclimatisation).
Demography: fixed (observed population) or projected (Eurostat EUROPOP2025). Experiments: the SSPs, plus
"present" (no change; reference) and "no_climate_change" (projected population with today's climate) to
separate the contributions of warming and ageing.
Extrapolation: the share of future days hotter than the warmest observed day of the province (where the
curve is extrapolated linearly) is reported; results driven by those days rest on the extrapolation.

Array: task 0 = present + no_climate_change, task i = SSP experiment i-1 (all GCMs and periods) ->
outputs/projections/_parts; consolidate -> outputs/projections/impacts.parquet (+ decomposition, warming).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from .. import panel as PN
from .. import provinces as P
from ..epi import risk
from ..models.dlnm import forward_mean
from ..utils import atomic_write_parquet, consolidate_parts, get_logger, write_json
from . import cmip6, demography

log = get_logger("projections.impact")
AGE_STRATA = list(demography.STRATA)
COMPONENTS = ("heat", "cold", "net")


def tasks(cfg) -> list[str]:
    return ["reference"] + list(cfg["projections"]["experiments"])


def _complete_years(g: pd.DataFrame) -> list[int]:
    n = g.dropna(subset=["tmean"]).groupby(g["date"].dt.year).size()
    return sorted(int(y) for y, k in n.items() if k >= 360)


def baseline_doy(dates: pd.Series, deaths: np.ndarray, use: np.ndarray, window: int = 31) -> np.ndarray:
    """Average deaths per day of year (1..366) over the usable days, circularly smoothed."""
    doy = np.minimum(pd.to_datetime(dates).dt.dayofyear.to_numpy(), 365)
    s = pd.Series(np.where(use, deaths, np.nan)).groupby(doy).mean().reindex(np.arange(1, 366))
    v = s.to_numpy(float)
    ext = np.concatenate([v[-window:], v, v[:window]])
    sm = pd.Series(ext).rolling(window, center=True, min_periods=max(3, window // 4)).mean().to_numpy()[window:-window]
    sm = np.where(np.isfinite(sm), sm, np.nanmean(v))
    return np.concatenate([sm, sm[-1:]])          # index doy-1; day 366 = day 365


class Stratum:
    """Observed temperature days, expected deaths and the BLUP curve of one province × stratum."""

    def __init__(self, row, g: pd.DataFrame, years: list[int], L: int, n_sim: int, seed: int, window: int,
                 Z: np.ndarray | None = None, mmt_uncertainty: bool = False, mmt_range=(1, 99)):
        self.row = row
        self.mmt = float(row["mmt"])
        self.tmax_obs = float(np.asarray(row["pcts"], float)[100])
        d = g[g["date"].dt.year.isin(years)].dropna(subset=["tmean"])
        self.x = d["tmean"].to_numpy(float)
        self.month = d["date"].dt.month.to_numpy()
        base = baseline_doy(g["date"], g["deaths"].to_numpy(float), g["use"].to_numpy(bool), window)
        b = base[np.minimum(d["date"].dt.dayofyear.to_numpy(), 366) - 1]
        self.fwd = forward_mean(b, L)
        self.ny = len(years)
        self.deaths_py = float(b.sum() / self.ny)
        self.ns = risk.basis(row)
        self.b0 = self.ns(np.array([self.mmt]))
        rng = np.random.default_rng(seed)
        # draws share the pooled meta-regression coefficients across provinces (Z), so national and regional
        # sums carry that common uncertainty; with mmt_uncertainty each draw has its own MMT and heat/cold split
        self.draws = risk.joint_row_draws(row, n_sim, rng, Z)
        if mmt_uncertainty:
            self.mj, self.cj = risk.draw_mmt(row, self.draws, mmt_range)
        else:
            self.mj = np.full(len(self.draws), self.mmt)
            self.cj = self.b0[0] @ self.draws.T

    def attributable(self, delta_month: np.ndarray | None, adaptation: str, acfg: dict) -> dict:
        x = self.x + (delta_month[self.month - 1] if delta_month is not None else 0.0)
        if adaptation.startswith("mmt_shift") and delta_month is not None:
            x = x - float(acfg.get("shift_fraction", 1.0)) * float(np.mean(delta_month))
        B = self.ns(x) - self.b0
        lp = B @ self.row["blup"]
        lps = self.ns(x) @ self.draws.T - self.cj[None, :]          # each draw centred at its own MMT
        heat = x > self.mmt
        hs_ = x[:, None] > self.mj[None, :]                          # per-draw heat days
        f = float(acfg.get("heat_factor", 1.0))
        if f != 1.0:
            lp = np.where(heat, lp * f, lp)
            lps = np.where(hs_, lps * f, lps)
        an = (1 - np.exp(-lp)) * self.fwd
        ans = (1 - np.exp(-lps)) * self.fwd[:, None]
        hot = x > self.tmax_obs
        out = {"heat": (an[heat].sum() / self.ny, np.where(hs_, ans, 0.0).sum(0) / self.ny),
               "cold": (an[~heat].sum() / self.ny, np.where(hs_, 0.0, ans).sum(0) / self.ny)}
        out["net"] = (out["heat"][0] + out["cold"][0], out["heat"][1] + out["cold"][1])
        hs = an[heat].sum()
        out["extrap_days"] = float(hot.mean())
        out["extrap_heat_an"] = float(an[heat & hot].sum() / hs) if hs > 0 else 0.0
        return out


def load_strata(cfg) -> tuple[dict, list[int]]:
    """{(prov, stratum): Stratum} for the four disjoint age strata (fallback: 'all' only)."""
    b = risk.load_blup(cfg)
    if b is None:
        raise FileNotFoundError("no DLNM BLUPs: run heatmort dlnm first")
    pc = cfg["projections"]
    have = set(b["subgroup"])
    strata = AGE_STRATA if set(AGE_STRATA) <= have else ["all"]
    if strata == ["all"]:
        log.warning("age-specific DLNM curves missing (%s); projecting all ages together (ageing then only scales "
                    "the total population)", sorted(set(AGE_STRATA) - have))
    L = int(cfg["dlnm"]["lag_max"])
    out, years_all = {}, None
    joint = bool(cfg["dlnm"].get("joint_draws", True))
    mmt_unc = bool(cfg["dlnm"].get("mmt_uncertainty", False))
    mr = tuple(cfg["dlnm"].get("mmt_range_pct", [1, 99]))
    for si, st in enumerate(strata):
        Z = risk.common_z(b[b["subgroup"] == st], int(pc["n_sim"]), int(cfg.get("seed", 1)) + 7 * si + 3) if joint else None
        pan = PN.load(cfg, st, columns=["prov", "date", "tmean", "deaths", "use"])
        for pi, (p, g) in enumerate(pan.groupby("prov")):
            rr = b[(b["prov"] == p) & (b["subgroup"] == st)]
            if rr.empty:
                log.warning("no BLUP for province %s stratum %s: skipped", p, st)
                continue
            g = g.reset_index(drop=True)
            yrs = _complete_years(g)
            years_all = yrs if years_all is None else sorted(set(years_all) & set(yrs)) or years_all
            out[(int(p), st)] = Stratum(rr.iloc[0], g, yrs, L, int(pc["n_sim"]), int(cfg.get("seed", 1)) + 1000 * int(p) + si,
                                        int(pc.get("baseline_smooth_days", 31)), Z=Z, mmt_uncertainty=mmt_unc, mmt_range=mr)
    return out, years_all or []


def _units(prov: int, stratum: str) -> list[tuple[str, str, str]]:
    """(level, unit, stratum) keys a province × stratum result contributes to."""
    cc = P.ccaa_map().get(prov, "NA")
    sts = [stratum, "all"] if stratum != "all" else ["all"]
    if stratum in ("age_65_74", "age_75_84", "age_85p"):
        sts.append("age_65p")
    keys = []
    for s in sts:
        keys += [("province", str(prov), s), ("ccaa", cc, s), ("spain", "ES", s)]
    return keys


def aggregate(results: dict, strata: dict, pops: pd.DataFrame, period: str, demographies: list[str]) -> dict:
    """results[(prov, stratum)][adaptation] -> {(level, unit, stratum, adaptation, demography, component):
    [point, sims, deaths, pop, extrap_days*deaths, extrap_heat_an*heat]} summed over provinces / strata."""
    pk = pops.set_index(["prov", "stratum", "period"])
    acc: dict = {}
    for (p, st), byad in results.items():
        S = strata[(p, st)]
        for dem in demographies:
            per = period if dem == "projected" else "present"
            try:
                r = pk.loc[(p, st, per)]
            except KeyError:
                continue
            ratio, pop = float(r["ratio"]), float(r["pop_period"])
            for ad, res in byad.items():
                for comp in COMPONENTS:
                    pt, sims = res[comp]
                    for lv, unit, s2 in _units(p, st):
                        k = (lv, unit, s2, ad, dem, comp)
                        a = acc.get(k)
                        vals = [pt * ratio, sims * ratio, S.deaths_py * ratio, pop, res["extrap_days"] * S.deaths_py * ratio,
                                res["extrap_heat_an"] * res["heat"][0] * ratio]
                        if a is None:
                            acc[k] = [vals[0], vals[1].astype(np.float64).copy(), *vals[2:]]
                        else:
                            a[0] += vals[0]
                            a[1] += vals[1]
                            for i in range(2, 6):
                                a[i] += vals[i]
    return acc


def _rows(acc: dict, model: str, experiment: str, period: str, ci: float = 0.95) -> list[dict]:
    q = [(1 - ci) / 2, 1 - (1 - ci) / 2]
    rows = []
    for (lv, unit, st, ad, dem, comp), (pt, sims, deaths, pop, xd, xh) in acc.items():
        lo, hi = np.quantile(sims, q)
        heat_pt = acc.get((lv, unit, st, ad, dem, "heat"), [np.nan])[0]
        rows.append({"level": lv, "unit": unit, "stratum": st, "model": model, "experiment": experiment, "period": period,
                     "demography": dem, "adaptation": ad, "component": comp, "an": pt, "an_lo": lo, "an_hi": hi,
                     "deaths": deaths, "pop": pop, "af": pt / deaths, "af_lo": lo / deaths, "af_hi": hi / deaths,
                     "rate100k": pt / pop * 1e5, "rate100k_lo": lo / pop * 1e5, "rate100k_hi": hi / pop * 1e5,
                     "extrap_days": xd / deaths, "extrap_heat_an": (xh / heat_pt) if heat_pt and heat_pt > 0 else 0.0})
    return rows


def run_task(cfg, task: int) -> pd.DataFrame:
    pc = cfg["projections"]
    name = tasks(cfg)[task]
    strata, years = load_strata(cfg)
    pops = demography.strata_population(cfg, years)
    have_proj = (pops["period"] != "present").any()
    dems = ["fixed", "projected"] if have_proj else ["fixed"]
    adapt = {k: (v or {}) for k, v in pc["adaptation"].items()}
    rows = []
    if name == "reference":
        res = {k: {"none": S.attributable(None, "none", {})} for k, S in strata.items()}
        acc = aggregate(res, strata, pops, "present", ["fixed"])
        rows += _rows(acc, "none", "present", "present")
        if have_proj:
            for a, b in pc["periods"]:
                per = f"{a}-{b}"
                acc = aggregate(res, strata, pops, per, ["projected"])
                rows += _rows(acc, "none", "no_climate_change", per)
    else:
        dl = cmip6.load_deltas(cfg)
        if dl is None:
            raise FileNotFoundError("no CMIP6 deltas: run heatmort projections --step download first")
        dl = dl[(dl["experiment"] == name) & (dl["variable"] == "tas")]
        models = sorted(dl["model"].unique())
        if len(models) < int(pc.get("min_models", 3)):
            log.warning("%s: only %d GCMs available (min_models=%s): skipped", name, len(models), pc.get("min_models", 3))
            return pd.DataFrame()
        for a, b in pc["periods"]:
            per = f"{a}-{b}"
            ens: dict = defaultdict(list)
            for m in models:
                d = dl[(dl["model"] == m) & (dl["period"] == per)]
                if d.empty:
                    continue
                dm = {int(p): g.set_index("month")["delta"].reindex(range(1, 13)).interpolate(limit_direction="both").to_numpy(float)
                      for p, g in d.groupby("prov")}
                res = {}
                for (p, st), S in strata.items():
                    if p not in dm:
                        continue
                    res[(p, st)] = {ad: S.attributable(dm[p], ad, adapt[ad]) for ad in adapt}
                acc = aggregate(res, strata, pops, per, dems)
                rows += _rows(acc, m, name, per)
                for k, v in acc.items():
                    ens[k].append(v)
            if not ens:
                continue
            acc_e = {}
            for k, lst in ens.items():
                acc_e[k] = [float(np.mean([v[0] for v in lst])), np.concatenate([v[1] for v in lst]),
                            *[float(np.mean([v[i] for v in lst])) for i in range(2, 6)]]
            er = _rows(acc_e, "ensemble", name, per)
            for r in er:
                r["n_models"] = len(ens[(r["level"], r["unit"], r["stratum"], r["adaptation"], r["demography"], r["component"])])
            rows += er
            log.info("%s %s: %d GCMs", name, per, len(models))
    out = pd.DataFrame(rows)
    part = cfg.path("outputs") / "projections" / "_parts" / f"impacts_{name}.parquet"
    atomic_write_parquet(out, part)
    return out


def consolidate(cfg) -> pd.DataFrame | None:
    d = cfg.path("outputs") / "projections"
    df = consolidate_parts(d / "_parts", d / "impacts.parquet", pattern="impacts_*.parquet", delete=False)
    if df is None:
        return None
    key = ["level", "unit", "stratum", "model", "experiment", "period", "demography", "adaptation", "component"]
    df = df.drop_duplicates(key, keep="last").reset_index(drop=True)
    pres = df[df["experiment"] == "present"][["level", "unit", "stratum", "component", "an", "rate100k", "af"]]
    pres = pres.rename(columns={"an": "an_present", "rate100k": "rate100k_present", "af": "af_present"})
    df = df.drop(columns=[c for c in ("an_present", "rate100k_present", "af_present") if c in df]).merge(
        pres, on=["level", "unit", "stratum", "component"], how="left")
    df["unit_name"] = np.where(df["level"] == "province", df["unit"].map(lambda u: P.name(int(u)) if str(u).isdigit() else u),
                               np.where(df["level"] == "ccaa", df["unit"].map(P.CCAA_NAMES), "Spain"))
    atomic_write_parquet(df, d / "impacts.parquet")
    dec = decomposition(df)
    if dec is not None:
        atomic_write_parquet(dec, d / "decomposition.parquet")
    chk = check_present(cfg, df)
    if chk is not None:
        atomic_write_parquet(chk, d / "check_present.parquet")
    w = cmip6.warming_summary(cfg)
    if w is not None:
        atomic_write_parquet(w, d / "warming.parquet")
    write_json({"rows": len(df), "experiments": sorted(df["experiment"].unique().tolist()),
                "models": sorted(df["model"].unique().tolist()), "periods": sorted(df["period"].unique().tolist())},
               d / "summary.json")
    for f in (d / "_parts").glob("impacts_*.parquet"):
        f.unlink()
    return df


def decomposition(df: pd.DataFrame) -> pd.DataFrame | None:
    """Change in attributable deaths per year vs present = warming alone + ageing alone + their interaction
    (ensemble, no adaptation, all ages)."""
    base = ["level", "unit", "component"]
    e = df[(df["model"].isin(["ensemble", "none"])) & (df["adaptation"] == "none") & (df["stratum"] == "all")]
    pres = e[e["experiment"] == "present"].set_index(base)["an"]
    ncc = e[e["experiment"] == "no_climate_change"].set_index(base + ["period"])["an"]
    rows = []
    for (exp, per), g in e[~e["experiment"].isin(["present", "no_climate_change"])].groupby(["experiment", "period"]):
        cf = g[g["demography"] == "fixed"].set_index(base)["an"]
        cp = g[g["demography"] == "projected"].set_index(base)["an"]
        for k in cf.index:
            if k not in pres.index or k not in cp.index or (k + (per,)) not in ncc.index:
                continue
            p0, a_clim, a_both, a_age = pres[k], cf[k], cp[k], ncc[k + (per,)]
            rows.append(dict(zip(base, k), experiment=exp, period=per, an_present=p0, an_future=a_both,
                             change_total=a_both - p0, change_warming=a_clim - p0, change_ageing=a_age - p0,
                             change_interaction=(a_both - p0) - (a_clim - p0) - (a_age - p0)))
    return pd.DataFrame(rows) if rows else None


def check_present(cfg, df: pd.DataFrame) -> pd.DataFrame | None:
    """Internal consistency: the projection machinery run on today's climate and population ('present', smoothed
    expected deaths) against the DLNM attribution on the observed days (per year). Large gaps would point to a
    problem in the baseline or the curve transfer, not to climate change."""
    dd, eng = risk.engine_dir(cfg)
    f = dd / f"totals_{eng}.parquet"
    if not f.exists():
        return None
    t = pd.read_parquet(f)
    t = t[(t["period"] == "all") & t["component"].isin(["heat", "cold"])]
    years = risk._years_used(cfg)
    t = t.assign(level=np.where(t["prov"].astype(str) == "ES", "spain", "province"), unit=t["prov"].astype(str),
                 an_dlnm_per_year=t["an"] / years)
    pr = df[(df["experiment"] == "present") & df["level"].isin(["province", "spain"])]
    j = pr.merge(t[["level", "unit", "subgroup", "component", "an_dlnm_per_year"]].rename(columns={"subgroup": "stratum"}),
                 on=["level", "unit", "stratum", "component"], how="inner")
    if j.empty:
        return None
    j["ratio_projection_vs_dlnm"] = j["an"] / j["an_dlnm_per_year"]
    return j[["level", "unit", "stratum", "component", "an", "an_dlnm_per_year", "ratio_projection_vs_dlnm"]]
