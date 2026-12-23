"""Heat-wave episodes, day by day.

Episode (per province): at least ``episodes.min_days`` (3) consecutive days of May-September with a population-
weighted daily maximum at or above the province's P95 of May-September maxima on the training years (2015-2019) -
the percentile criterion AEMET uses for heat waves, applied to where people live. Every year with deaths is
covered, including 2020-2022 (excluded from model fitting but not from description).

For each episode:
  - observed deaths and MoMo's expected deaths over the episode and the following ``episodes.after_days`` days,
    observed excess and O/E ratio (exact Poisson interval): model-free;
  - heat-attributable deaths of the episode days (forward perspective, full-period BLUP curves; 95% interval from
    joint draws shared across provinces) and their share of the observed excess;
  - what the forecasts said before it: for origins 1-3, 4-7 and 8-10 days before each episode day, predicted vs
    observed deaths (DLNM forecaster and climatology, ECMWF ensembles) and the largest probability of a
    high-mortality day (E2op) issued for the episode.
Outputs: outputs/epi/episodes.parquet, episode_days.parquet, episode_forecasts.parquet
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .. import panel as PN
from .. import provinces as P
from ..models import dlnm as D
from ..utils import atomic_write_parquet, get_logger
from . import risk

log = get_logger("epi.episodes")
SEASON = (5, 6, 7, 8, 9)


def _e(cfg, k, d):
    return cfg.get_path(f"episodes.{k}", d)


def find_episodes(g: pd.DataFrame, thr: float, min_days: int) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    g = g.sort_values("date")
    hot = (g["tmax"] >= thr) & g["date"].dt.month.isin(SEASON)
    out, start, prev = [], None, None
    for d, h in zip(g["date"], hot):
        if h and start is None:
            start = d
        if h:
            prev = d
        if (not h) and start is not None:
            if (prev - start).days + 1 >= min_days:
                out.append((start, prev))
            start = None
    if start is not None and (prev - start).days + 1 >= min_days:
        out.append((start, prev))
    return out


def _poisson_ci(k, e):
    from scipy.stats import chi2

    if e <= 0:
        return np.nan, np.nan
    return (chi2.ppf(0.025, 2 * k) / 2 if k > 0 else 0.0) / e, chi2.ppf(0.975, 2 * (k + 1)) / 2 / e


def run(cfg) -> dict[str, pd.DataFrame]:
    last = int(_e(cfg, "train_last_year", 2019))
    min_days = int(_e(cfg, "min_days", 3))
    after = int(_e(cfg, "after_days", 7))
    pct = float(_e(cfg, "pct", 95))
    n_sim = int(_e(cfg, "n_sim", 500))
    L = int(cfg["dlnm"]["lag_max"])
    pan = PN.load(cfg, "all", columns=["prov", "date", "tmax", "tmean", "deaths", "base", "use", "provisional"])
    pan["prov"] = pan["prov"].astype(int)
    b = risk.load_blup(cfg)
    if b is None:
        raise FileNotFoundError("outputs/dlnm/blup_python.parquet missing: run the DLNM first")
    b = b[b["subgroup"] == "all"].set_index("prov")
    Z = risk.common_z(b.reset_index(), n_sim, int(cfg.get("seed", 1)) + 77)
    rng = np.random.default_rng(int(cfg.get("seed", 1)) + 78)
    ep_rows, day_rows = [], []
    for p, g in pan.groupby("prov"):
        if p not in b.index:
            continue
        g = g.sort_values("date").reset_index(drop=True)
        tr = g[g["date"].dt.month.isin(SEASON) & (g["date"].dt.year <= last)]["tmax"].dropna()
        if len(tr) < 100:
            continue
        thr = float(np.percentile(tr, pct))
        eps = find_episodes(g.dropna(subset=["tmax"]), thr, min_days)
        if not eps:
            continue
        row = b.loc[p]
        draws = risk.joint_row_draws(row, n_sim, rng, Z)
        x = g["tmean"].to_numpy(float)
        valid_y = g["deaths"].notna() & ~g.get("provisional", pd.Series(False, index=g.index)).fillna(False).astype(bool)
        y = np.where(valid_y, g["deaths"].to_numpy(float), np.nan)
        fwd = D.forward_mean(y, L)
        lrr = risk.log_rr(row, x)
        ns = risk.basis(row)
        Bx = ns(x) - ns(np.array([float(row["mmt"])]))
        lrr_s = Bx @ draws.T                                   # (n_days, n_sim)
        heat = x > float(row["mmt"])
        an = np.where(heat, (1 - np.exp(-lrr)) * fwd, 0.0)
        an_s = np.where(heat[:, None], (1 - np.exp(-lrr_s)) * fwd[:, None], 0.0)
        for k, (s, e) in enumerate(eps):
            m = ((g["date"] >= s) & (g["date"] <= e)).to_numpy()
            w = ((g["date"] >= s) & (g["date"] <= e + pd.Timedelta(days=after))).to_numpy()
            ok_w = w & np.isfinite(y) & g["base"].notna().to_numpy()
            if not (m & np.isfinite(y)).any():
                continue                                   # episode after the last day with deaths
            k_obs, e_exp = float(np.nansum(y[ok_w])), float(g.loc[ok_w, "base"].sum())
            lo, hi = _poisson_ci(k_obs, e_exp)
            sims = np.nansum(an_s[m], axis=0)
            complete = bool(np.isfinite(fwd[m]).all())
            eid = f"{p}-{s:%Y%m%d}"
            ep_rows.append({"episode": eid, "prov": p, "province": P.name(p), "ccaa": P.ccaa_map().get(p), "start": s, "end": e,
                            "days": int(m.sum()), "year": s.year, "threshold_tmax": thr,
                            "tmax_peak": float(g.loc[m, "tmax"].max()), "tmax_mean": float(g.loc[m, "tmax"].mean()),
                            "tmean_mean": float(g.loc[m, "tmean"].mean()), "rr_peak": float(np.exp(lrr[m].max())),
                            "deaths_obs": k_obs, "deaths_expected": e_exp, "excess": k_obs - e_exp,
                            "oe": k_obs / e_exp if e_exp > 0 else np.nan, "oe_lo": lo, "oe_hi": hi,
                            "heat_an": float(np.nansum(an[m])), "heat_an_lo": float(np.percentile(sims, 2.5)),
                            "heat_an_hi": float(np.percentile(sims, 97.5)), "an_complete": complete,
                            "covid_year": s.year in (2020, 2021, 2022)})
            dw = ((g["date"] >= s - pd.Timedelta(days=7)) & (g["date"] <= e + pd.Timedelta(days=after))).to_numpy()
            for i in np.flatnonzero(dw):
                day_rows.append({"episode": eid, "prov": p, "date": g.loc[i, "date"], "in_episode": bool(m[i]),
                                 "tmax": g.loc[i, "tmax"], "tmean": x[i], "deaths": y[i], "base": g.loc[i, "base"],
                                 "rr": float(np.exp(lrr[i])), "heat_an": float(an[i]),
                                 "heat_an_lo": float(np.percentile(an_s[i], 2.5)), "heat_an_hi": float(np.percentile(an_s[i], 97.5))})
    ep, days = pd.DataFrame(ep_rows), pd.DataFrame(day_rows)
    if len(ep):
        ep["an_share_of_excess"] = ep["heat_an"] / ep["excess"].where(ep["excess"] > 0)
    fc = forecasts_before(cfg, ep, days)
    out = {"episodes": ep, "episode_days": days, "episode_forecasts": fc}
    od = Path(cfg.path("outputs")) / "epi"
    for k, v in out.items():
        atomic_write_parquet(v, od / f"{k}.parquet")
    log.info("episodes: %d in %d provinces", len(ep), ep["prov"].nunique() if len(ep) else 0)
    return out


def forecasts_before(cfg, ep: pd.DataFrame, days: pd.DataFrame) -> pd.DataFrame:
    f = Path(cfg.path("outputs")) / "forecast" / "rows_tigge.parquet"
    if not f.exists() or not len(ep):
        return pd.DataFrame()
    rows = pd.read_parquet(f, columns=["model", "prov", "origin", "date", "lead", "y", "base", "mu", "p_e2op", "samp_q05", "samp_q95"])
    rows = rows[rows["model"].isin(["dlnm_fc", "clim"])]
    rows["origin"] = pd.to_datetime(rows["origin"])
    groups = {"1-3": (1, 3), "4-7": (4, 7), "8-10": (8, 10)}
    out = []
    ind = days[days["in_episode"]][["episode", "prov", "date"]]
    j = ind.merge(rows, on=["prov", "date"], how="inner")
    for (eid, model), g in j.groupby(["episode", "model"]):
        for lab, (a, b_) in groups.items():
            gg = g[(g["lead"] >= a) & (g["lead"] <= b_)]
            if not len(gg):
                continue
            # one forecast per target day: the latest origin within the lead window
            gg = gg.sort_values("origin").groupby("date").tail(1)
            out.append({"episode": eid, "model": model, "leads": lab, "n_days_covered": len(gg),
                        "pred": float(gg["mu"].sum()), "obs": float(gg["y"].sum()), "expected": float(gg["base"].sum()),
                        "pred_obs_ratio": float(gg["mu"].sum() / gg["y"].sum()) if gg["y"].sum() > 0 else np.nan,
                        "pred_excess": float((gg["mu"] - gg["base"]).sum()), "obs_excess": float((gg["y"] - gg["base"]).sum()),
                        "max_p_high": float(gg["p_e2op"].max()), "first_origin": gg["origin"].min()})
    return pd.DataFrame(out)
