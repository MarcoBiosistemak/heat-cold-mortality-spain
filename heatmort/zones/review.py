"""Alert rules with the plan's own decision algorithm, intervals that resample calendar
weeks across all provinces, a test that leaves out 2023 (the last year used to set the 2026 thresholds), and tiers at
several risk levels, on ERA5-Land and on AEMET station temperature.

* Plan algorithm (Plan Nacional 2026): for each zone and day, S = sum over the day and the next two days of
  max(Tmax - threshold, 0) (risk factor 1). Level 0 if S = 0, 1 if 0 < S <= 3.5, 2 if 3.5 < S <= 7, 3 if S > 7. We use
  observed temperature as a perfect three-day forecast. Province on alert at level >= 1 ("plan1") or >= 2 ("plan2")
  when zones holding at least half its residents are at that level; the province-day score is the population-weighted
  median of S (minus 3.5 for plan2), which orders days for the equal-days comparison.
* Date-block bootstrap: provinces in the same summer share heat waves, so the resampling unit is a calendar week
  (ISO year-week) with all provinces in it; 2,000 resamples.
* Periods: train (2015-2019), test (2023-2026) and test_no2023 (2024-2026).
* Tier levels: pre-alert-type tiers at relative risk 1.10, 1.15, 1.20, 1.25 and 1.30, on both temperature series.

    heatmort extend --part zones-review  -> outputs/zones/rule_boot_block.parquet, rule_boot_block_diff.parquet,
                                            zone_tier_levels.parquet, rule_daily_review.parquet
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from .. import panel as PN
from ..epi import risk
from ..utils import atomic_write_parquet, get_logger
from . import exposure as ZE
from . import thresholds as TH

log = get_logger("zones.review")
SEASON = [5, 6, 7, 8, 9]
THR_RULES = ["official", "prealert", "alert", "p95"]
LEVELS = {"rr110": 1.10, "rr115": 1.15, "rr120": 1.20, "rr125": 1.25, "rr130": 1.30}
DAYS_PER_SEASON = 153


def plan_score(zd: pd.DataFrame, thr: pd.Series) -> pd.DataFrame:
    """Per zone-day: S = sum_{k=0..2} max(T_{d+k} - threshold, 0) on a complete daily grid."""
    out = []
    for z, g in zd.groupby("zone_code"):
        c = thr.get(z, np.nan)
        if not np.isfinite(c):
            continue
        s = g.set_index("date")["tmax"].sort_index()
        s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="D"))
        e = np.clip(s.to_numpy(float) - c, 0, None)
        S = e + np.r_[e[1:], np.nan] + np.r_[e[2:], np.nan, np.nan]
        out.append(pd.DataFrame({"zone_code": z, "prov": int(g["prov"].iloc[0]), "date": s.index, "S": S}))
    return pd.concat(out, ignore_index=True)


def _wmedian(j: pd.DataFrame, col: str) -> pd.Series:
    jj = j.dropna(subset=[col]).sort_values(["prov", "date", col])
    grp = jj.groupby(["prov", "date"])["pop"]
    jj["c"] = grp.cumsum() / grp.transform("sum")
    return jj[jj["c"] >= 0.5 - 1e-12].groupby(["prov", "date"])[col].first()


def province_days(zd: pd.DataFrame, tz: pd.DataFrame) -> pd.DataFrame:
    """Per province-day (May-September): score of every rule (fires when >= 0 for thresholds, > 0 for the plan)."""
    zd = zd[["zone_code", "prov", "date", "tmax"]]
    j = zd.merge(tz[["zone_code", "pop", *[r for r in THR_RULES if r in tz]]], on="zone_code", how="inner")
    j = j[j["date"].dt.month.isin(SEASON)]
    out = j[["prov", "date"]].drop_duplicates().set_index(["prov", "date"])
    for r in THR_RULES:
        if r in j:
            out[f"score_{r}"] = _wmedian(j.assign(m=j["tmax"] - j[r]), "m").reindex(out.index)
    ps = plan_score(zd, tz.set_index("zone_code")["official"])
    ps = ps.merge(tz[["zone_code", "pop"]], on="zone_code")
    ps = ps[ps["date"].dt.month.isin(SEASON)]
    med = _wmedian(ps, "S").reindex(out.index)
    out["score_plan1"] = med - 1e-9          # level >= 1 for half the residents  <=>  weighted median of S > 0
    out["score_plan2"] = med - 3.5 - 1e-9    # level >= 2  <=>  weighted median of S > 3.5
    return out.reset_index()


def day_table(cfg, pdays: pd.DataFrame, pan: pd.DataFrame, dan: pd.DataFrame) -> pd.DataFrame:
    rules = [c[6:] for c in pdays.columns if c.startswith("score_")]
    j = pdays.merge(pan, on=["prov", "date"], how="left").merge(dan, on=["prov", "date"], how="left")
    j = j[j["use"].fillna(False).astype(bool) & j["base"].notna() & j["deaths"].notna()].copy()
    j["season"] = j["date"].dt.year
    j["an_heat"] = j["an_heat"].fillna(0).clip(lower=0)
    iso = j["date"].dt.isocalendar()
    j["block"] = iso["year"].astype(int) * 100 + iso["week"].astype(int)
    for r in rules:
        j[f"half_{r}"] = (j[f"score_{r}"] >= 0).fillna(False)
    j["k_off"] = j.groupby(["prov", "season"])["half_official"].transform("sum").astype(int)
    for r in rules:
        rank = j.groupby(["prov", "season"])[f"score_{r}"].rank(method="first", ascending=False, na_option="bottom")
        j[f"equal_days_{r}"] = (rank <= j["k_off"]) & j[f"score_{r}"].notna()
    return j


def _block_sums(j: pd.DataFrame, flags: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    blocks = np.sort(j["block"].unique())
    bi = pd.Index(blocks).get_indexer(j["block"])
    nb = len(blocks)
    base = np.zeros((nb, 2))   # n province-days, total heat AN
    np.add.at(base, bi, np.c_[np.ones(len(j)), j["an_heat"].to_numpy(float)])
    F = np.zeros((nb, len(flags), 4))  # k, obs, exp, an on alert days
    for i, f in enumerate(flags):
        a = j[f].to_numpy(bool)
        np.add.at(F[:, i, :], bi[a], np.c_[np.ones(a.sum()), j.loc[a, ["deaths", "base", "an_heat"]].to_numpy(float)])
    return blocks, base, F


def _metrics(base: np.ndarray, F: np.ndarray) -> np.ndarray:
    """base: (..., 2), F: (..., n_flags, 4) summed over blocks -> (..., n_flags, 4) metrics."""
    n, tot = base[..., 0:1], base[..., 1:2]
    k, obs, exp, an = F[..., 0], F[..., 1], F[..., 2], F[..., 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.stack([DAYS_PER_SEASON * k / n, an / tot, obs / exp, (obs - exp) / k], axis=-1)


METRICS = ["days_per_season", "share_heat_an", "oe", "excess_per_day"]


def block_boot(j: pd.DataFrame, flags: list[str], n_boot: int, rng) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    blocks, base, F = _block_sums(j, flags)
    nb = len(blocks)
    W = rng.multinomial(nb, np.full(nb, 1 / nb), size=n_boot).astype(float)       # block weights per resample
    pt = _metrics(base.sum(0), F.sum(0))
    bs = _metrics(np.einsum("rb,bc->rc", W, base), np.einsum("rb,bfc->rfc", W, F))
    rows = []
    for i, f in enumerate(flags):
        mode, rule = ("equal_days", f[11:]) if f.startswith("equal_days_") else ("half", f[5:])
        for m, met in enumerate(METRICS):
            lo, hi = np.nanquantile(bs[:, i, m], [0.025, 0.975])
            rows.append({"rule": rule, "mode": mode, "metric": met, "value": pt[i, m], "lo": lo, "hi": hi})
    return pd.DataFrame(rows), pt, bs


def _diffs(flags, pt, bs, pairs) -> pd.DataFrame:
    ix = {f: i for i, f in enumerate(flags)}
    rows = []
    for a, b, mode in pairs:
        fa, fb = f"{mode}_{a}", f"{mode}_{b}"
        if fa not in ix or fb not in ix:
            continue
        for m, met in enumerate(METRICS):
            d = bs[:, ix[fa], m] - bs[:, ix[fb], m]
            lo, hi = np.nanquantile(d, [0.025, 0.975])
            rows.append({"rule_a": a, "rule_b": b, "mode": mode, "metric": met, "diff": pt[ix[fa], m] - pt[ix[fb], m],
                         "lo": lo, "hi": hi, "p_two_sided": float(2 * min(np.nanmean(d <= 0), np.nanmean(d >= 0))),
                         # a tier that is not reached in a province gives no days there: "equal days" is then not equal
                         "days_ratio": pt[ix[fa], METRICS.index("days_per_season")] / pt[ix[fb], METRICS.index("days_per_season")]})
    return pd.DataFrame(rows)


def _station_zone_daily(cfg) -> pd.DataFrame | None:
    from . import stations as ST

    try:
        st = ST.stations_table(cfg)
        zs, _ = ST.zone_station_daily(cfg, st, ST.station_daily(cfg), int(cfg.get_path("zones.train_last_year", 2019)))
    except Exception as e:  # noqa: BLE001
        log.warning("no station series (%s): station part skipped", e)
        return None
    return zs[["zone_code", "prov", "date", "tmax"]]


def run(cfg, n_boot: int | None = None, series: tuple = ("era5", "station")) -> dict[str, pd.DataFrame]:
    od = ZE.out_dir(cfg)
    n_boot = int(n_boot or cfg.get_path("zones.n_boot", 2000))
    rng = np.random.default_rng(int(cfg.get("seed", 1)) + 11)
    last = int(cfg.get_path("zones.train_last_year", 2019))
    pan = PN.load(cfg, "all", columns=["prov", "date", "tmean", "tmax", "deaths", "base", "use"])
    pan["prov"] = pan["prov"].astype(int)
    d_dir, eng = risk.engine_dir(cfg)
    dan = pd.read_parquet(d_dir / f"daily_{eng}.parquet")
    dan = dan[dan["subgroup"] == "all"][["prov", "date", "an_heat"]].assign(prov=lambda d: d["prov"].astype(int))
    bt = TH.training_blup(cfg)
    tz_era = pd.read_parquet(od / "zone_tiers.parquet")
    official = dict(zip(tz_era["zone_code"].astype(int), tz_era["official"]))
    cfg_lv = copy.deepcopy(cfg)
    cfg_lv["zones"]["tiers"] = {**LEVELS, "prealert": 1.20, "alert": 1.40}
    basque = [int(p) for p in cfg["basque"]["provinces"]]
    pairs = [(r, "official", m) for r in ("prealert", "alert", "p95", "plan1", "plan2") for m in ("half", "equal_days")]
    B, Dd, TL, RD = [], [], [], []
    for ser in series:
        zd = pd.read_parquet(od / "zone_daily.parquet") if ser == "era5" else _station_zone_daily(cfg)
        if zd is None or not len(zd):
            continue
        tz = TH.tiers(cfg_lv, zd[["zone_code", "prov", "date", "tmax"]], pan, bt, official)
        TL.append(tz.assign(series=ser))
        pdays = province_days(zd, tz)
        j = day_table(cfg, pdays, pan[["prov", "date", "deaths", "base", "use"]], dan)
        RD.append(j.drop(columns=[c for c in j.columns if c.startswith("score_")]).assign(series=ser))
        flags = [c for c in j.columns if c.startswith("half_") or c.startswith("equal_days_")]
        periods = {"train": j["season"] <= last, "test": j["season"] > last, "test_no2023": j["season"] >= 2024}
        for per, msk in periods.items():
            for unit, um in (("Spain", np.ones(len(j), bool)), ("Basque Country", j["prov"].isin(basque).to_numpy())):
                sub = j[msk.to_numpy() & um]
                if not len(sub):
                    continue
                b, pt, bs = block_boot(sub, flags, n_boot, rng)
                B.append(b.assign(series=ser, unit=unit, period=per))
                Dd.append(_diffs(flags, pt, bs, pairs).assign(series=ser, unit=unit, period=per))
        log.info("zones review: %s done", ser)
    res = {"rule_boot_block": pd.concat(B, ignore_index=True), "rule_boot_block_diff": pd.concat(Dd, ignore_index=True),
           "zone_tier_levels": pd.concat(TL, ignore_index=True), "rule_daily_review": pd.concat(RD, ignore_index=True)}
    for k, v in res.items():
        atomic_write_parquet(v, od / f"{k}.parquet")
    t = res["rule_boot_block_diff"]
    t = t[(t["unit"] == "Spain") & (t["period"] == "test") & (t["metric"] == "excess_per_day") & (t["mode"] == "equal_days")]
    log.info("zones review (test, Spain, equal days, excess/day minus official): %s",
             "; ".join(f"{r.series}/{r.rule_a} {r.diff:.2f} ({r.lo:.2f}-{r.hi:.2f})" for r in t.itertuples()))
    return res
