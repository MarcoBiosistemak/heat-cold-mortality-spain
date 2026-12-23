"""The fixed budget of alert days with a threshold-plus-level baseline, heat-attributable
deaths on the chosen days, intervals that resample calendar weeks across provinces, and a test without 2023.

Selection (as in decision.run): forecasts issued 3 days ahead. TIGGE has Monday and Thursday issues, so the forecast
days are Thursdays and Sundays. In each province-season the official rule's budget k is the number of those days on
which it fires (the threshold is exceeded, by zones holding half the residents, in at least half of the ensemble
members); every other method chooses its k highest-scoring days among the same forecast days.
  dlnm_fc, gbm_direct, clim     probability of a high-mortality day
  rule_official_level           the official rule's probability times the recent observed/expected ratio (the level
                                the forecasters are re-levelled with): thresholds plus the recent level, no model
Metrics per method: observed excess deaths and model heat-attributable deaths per chosen day; ratio to the official rule.
Intervals: 2,000 resamples of calendar weeks (all provinces together).

    heatmort extend --part decision-review  -> outputs/forecast/decision_budget_days.parquet, decision_budget_block.parquet
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..utils import atomic_write_parquet, get_logger
from . import decision as DE

log = get_logger("forecast.review")
MODELS = ["dlnm_fc", "gbm_direct", "clim", "rule_official", "rule_official_level"]


def selected_days(allr: pd.DataFrame, lead: int = 3) -> pd.DataFrame:
    bl = allr[(allr["lead"] == lead)].copy()
    bl["season"] = pd.to_datetime(bl["date"]).dt.year
    bl["excess"] = bl["y"] - bl["base"]
    bl["score"] = bl["p_e2op"]
    off = bl[bl["model"] == "rule_official"].copy()
    if len(off):
        lvl = off.copy()
        lvl["model"] = "rule_official_level"
        ratio = (lvl["mu"] / lvl["base"]).clip(lower=0)
        lvl["score"] = lvl["p_e2op"] * ratio + 1e-6 * ratio   # ties broken by the recent level
        bl = pd.concat([bl, lvl], ignore_index=True)
    k_off = (off["score"] >= 0.5).groupby([off["prov"], off["season"]]).sum().to_dict() if len(off) else {}
    rows = []
    for (model, p, season), g in bl[bl["model"].isin(MODELS)].groupby(["model", "prov", "season"]):
        g = g.dropna(subset=["score", "excess"]).sort_values("score", ascending=False)
        ko = int(k_off.get((p, season), 0))
        if len(g) < 10 or ko == 0:
            continue
        top = g[g["score"] >= 0.5] if model == "rule_official" else g.head(ko)
        rows.append(top[["prov", "date", "season", "excess", "an_heat_obs"]].assign(model=model, k=ko))
        best = g.sort_values("excess", ascending=False).drop_duplicates(["prov", "date"]).head(ko)
        if model == "clim":
            rows.append(best[["prov", "date", "season", "excess", "an_heat_obs"]].assign(model="best", k=ko))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def block_boot(sel: pd.DataFrame, n_boot: int, rng) -> pd.DataFrame:
    sel = sel.copy()
    iso = pd.to_datetime(sel["date"]).dt.isocalendar()
    sel["block"] = iso["year"].astype(int) * 100 + iso["week"].astype(int)
    blocks = np.sort(sel["block"].unique())
    models = [m for m in [*MODELS, "best"] if m in set(sel["model"])]
    A = np.zeros((len(blocks), len(models), 3))     # days, excess, heat AN
    bi = pd.Index(blocks).get_indexer(sel["block"])
    mi = pd.Index(models).get_indexer(sel["model"])
    np.add.at(A, (bi, mi), np.c_[np.ones(len(sel)), sel["excess"].to_numpy(float), sel["an_heat_obs"].fillna(0).to_numpy(float)])
    W = rng.multinomial(len(blocks), np.full(len(blocks), 1 / len(blocks)), size=n_boot).astype(float)
    tot = A.sum(0)
    bs = np.einsum("rb,bmc->rmc", W, A)

    def per_day(x):
        with np.errstate(divide="ignore", invalid="ignore"):
            return x[..., 1] / x[..., 0], x[..., 2] / x[..., 0]
    ex_pt, an_pt = per_day(tot)
    ex_bs, an_bs = per_day(bs)
    out = []
    for i, m in enumerate(models):
        for stat, pt, b in (("excess_per_day", ex_pt[i], ex_bs[:, i]), ("heat_an_per_day", an_pt[i], an_bs[:, i])):
            lo, hi = np.nanquantile(b, [0.025, 0.975])
            out.append({"model": m, "stat": stat, "value": pt, "lo": lo, "hi": hi, "days": float(tot[i, 0])})
    io = models.index("rule_official") if "rule_official" in models else None
    if io is not None:
        for i, m in enumerate(models):
            if m in ("rule_official", "best"):
                continue
            for stat, pt, b in (("excess_ratio_to_official", ex_pt[i] / ex_pt[io], ex_bs[:, i] / ex_bs[:, io]),
                                ("heat_an_ratio_to_official", an_pt[i] / an_pt[io], an_bs[:, i] / an_bs[:, io])):
                lo, hi = np.nanquantile(b, [0.025, 0.975])
                out.append({"model": m, "stat": stat, "value": pt, "lo": lo, "hi": hi, "days": float(tot[i, 0])})
    if {"dlnm_fc", "gbm_direct"} <= set(models):
        a, b_ = models.index("dlnm_fc"), models.index("gbm_direct")
        d = ex_bs[:, a] - ex_bs[:, b_]
        lo, hi = np.nanquantile(d, [0.025, 0.975])
        out.append({"model": "dlnm_fc", "stat": "excess_diff_to_gbm", "value": ex_pt[a] - ex_pt[b_], "lo": lo, "hi": hi, "days": float(tot[a, 0])})
    return pd.DataFrame(out).assign(n_blocks=len(blocks))


def run(cfg, sources=("perfect", "tigge", "tigge_lag60"), n_boot: int | None = None) -> dict[str, pd.DataFrame]:
    n_boot = int(n_boot or cfg.get_path("decision.n_boot", 2000))
    rng = np.random.default_rng(int(cfg.get("seed", 1)) + 13)
    basque = set(int(p) for p in cfg["basque"]["provinces"])
    fdir = Path(cfg.path("outputs")) / "forecast"
    D_, B = [], []
    for src in sources:
        allr = DE.assemble(cfg, src)
        if allr is None:
            continue
        sel = selected_days(allr, int(cfg.get_path("decision.budget_lead", 3)))
        if not len(sel):
            continue
        D_.append(sel.assign(source=src))
        for per, msk in (("all", np.ones(len(sel), bool)), ("no2023", (sel["season"] >= 2024).to_numpy())):
            for unit, um in (("Spain", np.ones(len(sel), bool)), ("Basque Country", sel["prov"].isin(basque).to_numpy())):
                sub = sel[msk & um]
                if sub["model"].nunique() < 2:
                    continue
                B.append(block_boot(sub, n_boot, rng).assign(source=src, period=per, unit=unit))
        log.info("decision review: %s done", src)
    res = {"decision_budget_days": pd.concat(D_, ignore_index=True) if D_ else pd.DataFrame(),
           "decision_budget_block": pd.concat(B, ignore_index=True) if B else pd.DataFrame()}
    for k, v in res.items():
        atomic_write_parquet(v, fdir / f"{k}.parquet")
    t = res["decision_budget_block"]
    if len(t):
        t = t[(t["unit"] == "Spain") & (t["period"] == "all") & (t["stat"] == "excess_ratio_to_official")]
        log.info("decision review, excess per day / official: %s",
                 "; ".join(f"{r.source}/{r.model} {r.value:.2f} ({r.lo:.2f}-{r.hi:.2f})" for r in t.itertuples()))
    return res
