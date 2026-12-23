"""Confidence intervals for the threshold comparison that respect clustering, and a
comparison of rules at an equal number of alert days.

* Clusters: province-seasons (a province's May-September of one year). Days within a cluster are correlated (heat
  waves, the same epidemic, the same alert campaign) and provinces in the same season share the weather, so intervals
  come from resampling whole province-seasons (2,000 cluster bootstrap replicates), not days.
* Equal days: each rule ranks the days of a province-season by how far the zones where people live are above that
  rule's thresholds (population-weighted median of zone Tmax minus threshold; the rule fires when this is >= 0), and
  keeps as many days as the official thresholds fired in that province-season. This removes the advantage of rules
  that simply fire more often.

Metrics (pooled over clusters): alert days per season, share of heat-attributable deaths on alert days, observed /
MoMo-expected deaths on alert days, excess deaths per alert day; and differences between rules, with 95% intervals.

    heatmort extend --part zones-bootstrap   -> outputs/zones/rule_boot.parquet, rule_boot_diff.parquet
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import panel as PN
from ..epi import risk
from ..utils import atomic_write_parquet, get_logger
from . import exposure as ZE

log = get_logger("zones.bootstrap")
RULES = ["official", "prealert", "alert", "p95"]


def margins(zd: pd.DataFrame, tz: pd.DataFrame, rules: list[str]) -> pd.DataFrame:
    """Per province-day and rule: population-weighted median of (zone Tmax - zone threshold)."""
    j = zd[["zone_code", "prov", "date", "tmax"]].merge(tz[["zone_code", "pop", *rules]], on="zone_code", how="inner")
    j = j[j["date"].dt.month.isin([5, 6, 7, 8, 9])]
    out = j[["prov", "date"]].drop_duplicates().set_index(["prov", "date"])
    for r in rules:
        jj = j[j[r].notna()].assign(m=lambda d: d["tmax"] - d[r]).sort_values(["prov", "date", "m"])
        grp = jj.groupby(["prov", "date"])["pop"]
        jj["c"] = grp.cumsum() / grp.transform("sum")
        out[f"score_{r}"] = jj[jj["c"] >= 0.5 - 1e-12].groupby(["prov", "date"])["m"].first().reindex(out.index)
    return out.reset_index()


def clusters(cfg, rd: pd.DataFrame, sc: pd.DataFrame, pan: pd.DataFrame, dan: pd.DataFrame, rules: list[str]) -> pd.DataFrame:
    last = int(cfg.get_path("zones.train_last_year", 2019))
    j = rd.merge(sc, on=["prov", "date"], how="left").merge(pan, on=["prov", "date"], how="left").merge(dan, on=["prov", "date"], how="left")
    j = j[j["use"].fillna(False).astype(bool) & j["base"].notna()]
    j["season"] = j["date"].dt.year
    j["period"] = np.where(j["season"] <= last, "train", "test")
    j["an_heat"] = j["an_heat"].fillna(0).clip(lower=0)
    rows = []
    for (p, s), g in j.groupby(["prov", "season"]):
        k_off = int((g["share_official"] >= 0.5).sum())
        base = {"prov": p, "season": s, "period": g["period"].iloc[0], "an_total": g["an_heat"].sum(), "n_days": len(g)}
        for r in rules:
            for mode in ("half", "equal_days"):
                if mode == "half":
                    a = (g[f"share_{r}"] >= 0.5).to_numpy()
                else:
                    a = np.zeros(len(g), bool)
                    if k_off > 0 and g[f"score_{r}"].notna().any():
                        a[np.argsort(-g[f"score_{r}"].fillna(-np.inf).to_numpy(), kind="stable")[:k_off]] = True
                rows.append({**base, "rule": r, "mode": mode, "k": int(a.sum()), "obs": float(g.loc[a, "deaths"].sum()),
                             "exp": float(g.loc[a, "base"].sum()), "an_alert": float(g.loc[a, "an_heat"].sum())})
    return pd.DataFrame(rows)


def _metrics(c: pd.DataFrame) -> dict:
    k, obs, exp, an, tot = (c[v].sum() for v in ("k", "obs", "exp", "an_alert", "an_total"))
    n = c["season"].size
    return {"days_per_season": k / n if n else np.nan, "share_heat_an": an / tot if tot > 0 else np.nan,
            "oe": obs / exp if exp > 0 else np.nan, "excess_per_day": (obs - exp) / k if k > 0 else np.nan}


def boot(cl: pd.DataFrame, n_boot: int, rng, pairs: list[tuple[str, str, str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    keys = cl[["prov", "season"]].drop_duplicates().reset_index(drop=True)
    idx = {(r, m): g.set_index(["prov", "season"]) for (r, m), g in cl.groupby(["rule", "mode"])}
    draws = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    point = {rm: _metrics(g.reset_index()) for rm, g in idx.items()}
    samp: dict = {rm: [] for rm in idx}
    for b in range(n_boot):
        kk = pd.MultiIndex.from_frame(keys.iloc[draws[b]])
        for rm, g in idx.items():
            samp[rm].append(_metrics(g.reindex(kk).reset_index()))
    rows, drows = [], []
    for rm, pt in point.items():
        s = pd.DataFrame(samp[rm])
        for met, v in pt.items():
            lo, hi = np.nanquantile(s[met], [0.025, 0.975])
            rows.append({"rule": rm[0], "mode": rm[1], "metric": met, "value": v, "lo": lo, "hi": hi})
    for a, b, mode in pairs:
        if (a, mode) not in point or (b, mode) not in point:
            continue
        sa, sb = pd.DataFrame(samp[(a, mode)]), pd.DataFrame(samp[(b, mode)])
        for met in point[(a, mode)]:
            d = sa[met] - sb[met]
            lo, hi = np.nanquantile(d, [0.025, 0.975])
            drows.append({"rule_a": a, "rule_b": b, "mode": mode, "metric": met,
                          "diff": point[(a, mode)][met] - point[(b, mode)][met], "lo": lo, "hi": hi,
                          "p_two_sided": float(2 * min((d <= 0).mean(), (d >= 0).mean()))})
    return pd.DataFrame(rows), pd.DataFrame(drows)


def run(cfg, n_boot: int | None = None) -> dict[str, pd.DataFrame]:
    od = ZE.out_dir(cfg)
    n_boot = int(n_boot or cfg.get_path("zones.n_boot", 2000))
    rng = np.random.default_rng(int(cfg.get("seed", 1)) + 7)
    zd = pd.read_parquet(od / "zone_daily.parquet")
    tz = pd.read_parquet(od / "zone_tiers.parquet")
    rd = pd.read_parquet(od / "rule_daily.parquet")
    rules = [r for r in RULES if r in tz.columns and f"share_{r}" in rd.columns]
    sc = margins(zd, tz, rules)
    pan = PN.load(cfg, "all", columns=["prov", "date", "deaths", "base", "use"])
    pan["prov"] = pan["prov"].astype(int)
    d_dir, eng = risk.engine_dir(cfg)
    dan = pd.read_parquet(d_dir / f"daily_{eng}.parquet")
    dan = dan[dan["subgroup"] == "all"][["prov", "date", "an_heat"]].assign(prov=lambda d: d["prov"].astype(int))
    cl = clusters(cfg, rd, sc, pan, dan, rules)
    pairs = [("prealert", "official", "half"), ("prealert", "p95", "half"), ("p95", "official", "half"),
             ("prealert", "official", "equal_days"), ("prealert", "p95", "equal_days"), ("alert", "official", "equal_days")]
    basque = [int(p) for p in cfg["basque"]["provinces"]]
    out_b, out_d = [], []
    for per in ("train", "test"):
        for unit, sub in (("Spain", cl), ("Basque Country", cl[cl["prov"].isin(basque)])):
            sub = sub[sub["period"] == per]
            if not len(sub):
                continue
            b, d = boot(sub, n_boot, rng, pairs)
            out_b.append(b.assign(unit=unit, period=per))
            out_d.append(d.assign(unit=unit, period=per))
        for p in basque:
            sub = cl[(cl["prov"] == p) & (cl["period"] == per)]
            if len(sub):
                b, d = boot(sub, n_boot, rng, pairs)
                out_b.append(b.assign(unit=str(p), period=per))
                out_d.append(d.assign(unit=str(p), period=per))
    res = {"rule_boot": pd.concat(out_b, ignore_index=True), "rule_boot_diff": pd.concat(out_d, ignore_index=True),
           "rule_clusters": cl}
    for k, v in res.items():
        atomic_write_parquet(v, od / f"{k}.parquet")
    t = res["rule_boot"]
    t = t[(t["unit"] == "Spain") & (t["period"] == "test") & (t["metric"] == "share_heat_an")]
    log.info("threshold bootstrap (test, Spain, share of heat deaths on alert days): %s",
             "; ".join(f"{r.rule}/{r.mode} {r.value:.2f} ({r.lo:.2f}-{r.hi:.2f})" for r in t.itertuples()))
    return res
