"""The health-system lens: Spain's 17 autonomous communities (+ Ceuta, Melilla) each run their own health
service, so risk, future burden and capacity are compared at that level.

Inputs (optional, filled in by the user; rows without a value are ignored):
  inputs/health_system_indicators.csv  long format: level (prov|ccaa), code (INE province number or CCAA code
                                       such as PV), indicator, value, year, unit, source — e.g. hospital beds per
                                       1,000, primary-care physicians per 1,000, public health spending per
                                       capita, income, share of 65+ living alone, air conditioning, energy poverty.
  inputs/heat_alert_thresholds.csv     official heat-health alert thresholds (Plan Nacional de Actuaciones
                                       Preventivas de los Efectos de los Excesos de Temperaturas: 182
                                       "meteosalud" zones): prov, zone, threshold_tmax_c, pop_share.
Analyses:
  burden_capacity  — per autonomous community: current heat/cold attributable deaths per 100,000 (DLNM),
                     projected heat deaths per 100,000 (if projections ran), and the capacity indicators.
  alert_coverage   — per province: alert days per year (population-weighted ERA5-Land Tmax ≥ official threshold),
                     share of heat-attributable deaths falling on alert days, the temperature where the
                     province's heat RR reaches 1.10 (and its percentile) vs the official threshold's percentile.
                     Caveat: official thresholds refer to AEMET forecasts for each zone, the exposure here is a
                     population-weighted reanalysis Tmax; differences of ±1 °C are expected (see the AEMET check).
  peer_groups      — autonomous communities clustered on risk + context profiles (heatmort.epi.similarity).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .. import panel as PN
from .. import provinces as P
from ..utils import get_logger
from . import risk

log = get_logger("epi.health_system")


def _input(cfg, key: str, default: str) -> Path | None:
    from ..config import PROJECT_ROOT

    p = Path(cfg.get_path(f"inputs.{key}", default))
    p = p if p.is_absolute() else PROJECT_ROOT / p
    return p if p.exists() else None


def load_indicators(cfg) -> pd.DataFrame | None:
    f = _input(cfg, "health_system", "inputs/health_system_indicators.csv")
    if f is None:
        return None
    d = pd.read_csv(f, dtype=str, keep_default_na=False, na_values=[""], comment="#")
    d.columns = [c.strip().lower() for c in d.columns]
    if not {"level", "code", "indicator", "value"} <= set(d.columns):
        key = "ccaa" if "ccaa" in d.columns else "prov" if "prov" in d.columns else None
        if key is None:
            log.warning("%s: expected a wide table (ccaa or prov + indicator columns) or long columns level, code, "
                        "indicator, value", f.name)
            return None
        labels = {"ccaa", "prov", "ccaa_name", "province", "health_service", "name"}
        d = d.melt(id_vars=[key], value_vars=[c for c in d.columns if c not in labels], var_name="indicator",
                   value_name="value").rename(columns={key: "code"}).assign(level=key)
    d["value"] = pd.to_numeric(d["value"], errors="coerce")
    d = d[d["value"].notna() & d["code"].notna()]
    if d.empty:
        return None
    d["level"] = d["level"].str.strip().str.lower()
    d["indicator"] = d["indicator"].str.strip().str.replace(r"[^A-Za-z0-9_]+", "_", regex=True).str.lower()
    return d


def indicators_by_province(cfg) -> pd.DataFrame | None:
    d = load_indicators(cfg)
    if d is None:
        return None
    provs = pd.DataFrame({"prov": P.all_codes()})
    provs["ccaa"] = provs["prov"].map(P.ccaa_map())
    out = provs.copy()
    for ind, g in d.groupby("indicator"):
        cc = g[g["level"] == "ccaa"].set_index(g.loc[g["level"] == "ccaa", "code"].str.upper())["value"]
        pv = g[g["level"] == "prov"]
        pv = pv.set_index(pv["code"].map(lambda s: P.resolve(s)))["value"]
        v = out["ccaa"].map(cc) if len(cc) else pd.Series(np.nan, index=out.index)
        if len(pv):
            v = out["prov"].map(pv).where(out["prov"].map(pv).notna(), v)
        out[ind] = v.astype(float)
    return out.drop(columns=["ccaa"])


def indicators_by_ccaa(cfg) -> pd.DataFrame | None:
    d = load_indicators(cfg)
    if d is None:
        return None
    pop = None
    try:
        pop = risk.mean_population(cfg, "all")
    except Exception:  # noqa: BLE001
        pass
    rows = {}
    for ind, g in d.groupby("indicator"):
        cc = g[g["level"] == "ccaa"]
        for _, r in cc.iterrows():
            rows.setdefault(r["code"].upper(), {})[ind] = float(r["value"])
        pv = g[g["level"] == "prov"].copy()
        if len(pv):
            pv["prov"] = pv["code"].map(P.resolve)
            pv["ccaa"] = pv["prov"].map(P.ccaa_map())
            pv["w"] = pv["prov"].map(pop) if pop is not None else 1.0
            pv["w"] = pv["w"].fillna(1.0)
            for c, h in pv.groupby("ccaa"):
                rows.setdefault(c, {}).setdefault(ind, float(np.average(h["value"], weights=h["w"])))
    if not rows:
        return None
    out = pd.DataFrame.from_dict(rows, orient="index").rename_axis("ccaa").reset_index()
    out["ccaa_name"] = out["ccaa"].map(P.CCAA_NAMES)
    return out


def burden_capacity(cfg) -> pd.DataFrame | None:
    ci = risk.ccaa_indicators(cfg)
    if ci is None:
        return None
    b = ci[ci["subgroup"] == "all"][[c for c in ["ccaa", "ccaa_name", "rr_heat", "rr_cold", "af_heat", "af_cold",
                                                   "rate100k_heat", "rate100k_cold", "mmt_pct"] if c in ci]].copy()
    # elderly burden: heat deaths among 65+ per 100,000 residents aged 65+
    e = ci[ci["subgroup"] == "age_65p"]
    if len(e) and "rate100k_heat" in e:
        b = b.merge(e[["ccaa", "rate100k_heat"]].rename(columns={"rate100k_heat": "rate100k_heat_65p"}), on="ccaa", how="left")
    pf = cfg.path("outputs") / "projections" / "impacts.parquet"
    if pf.exists():
        pj = pd.read_parquet(pf)
        sel = pj[(pj["level"] == "ccaa") & (pj["component"] == "heat") & (pj["model"] == "ensemble") &
                 (pj["adaptation"] == "none") & (pj["demography"] == "projected") & (pj["stratum"] == "all")]
        mp = cfg.get_path("projections.map_periods", None)
        if mp:
            sel = sel[sel["period"].isin(mp)]
        for (exp, per), g in sel.groupby(["experiment", "period"]):
            b = b.merge(g[["unit", "rate100k"]].rename(columns={"unit": "ccaa", "rate100k": f"proj_rate100k_heat_{exp}_{per}"}),
                        on="ccaa", how="left")
    cap = indicators_by_ccaa(cfg)
    if cap is not None:
        b = b.merge(cap.drop(columns=["ccaa_name"]), on="ccaa", how="left")
    b["health_service"] = b["ccaa"].map(P.CCAA_HEALTH_SERVICE)
    return b


def load_thresholds(cfg) -> pd.DataFrame | None:
    f = _input(cfg, "heat_alert_thresholds", "inputs/heat_alert_thresholds.csv")
    if f is None:
        return None
    d = pd.read_csv(f, dtype=str, keep_default_na=False, na_values=[""], comment="#")
    d.columns = [c.strip().lower() for c in d.columns]
    if "threshold_tmax_c" not in d or "prov" not in d:
        return None
    d["threshold_tmax_c"] = pd.to_numeric(d["threshold_tmax_c"], errors="coerce")
    d = d[d["threshold_tmax_c"].notna()].copy()
    if d.empty:
        return None
    d["prov"] = d["prov"].map(P.resolve)
    d["pop_share"] = pd.to_numeric(d.get("pop_share", pd.Series(np.nan, index=d.index)), errors="coerce")
    rows = []
    for p, g in d.groupby("prov"):
        w = g["pop_share"].fillna(1.0 / len(g)).to_numpy(float)
        rows.append({"prov": int(p), "threshold_tmax_c": float(np.average(g["threshold_tmax_c"], weights=w)),
                     "threshold_min_c": float(g["threshold_tmax_c"].min()), "n_zones": len(g)})
    return pd.DataFrame(rows)


def alert_coverage(cfg) -> pd.DataFrame | None:
    thr = load_thresholds(cfg)
    if thr is None:
        return None
    d_dir, eng = risk.engine_dir(cfg)
    fd = d_dir / f"daily_{eng}.parquet"
    b = risk.load_blup(cfg)
    if not fd.exists() or b is None:
        return None
    daily = pd.read_parquet(fd)
    daily = daily[daily["subgroup"] == "all"]
    pan = PN.load(cfg, "all", columns=["prov", "date", "tmax", "tmean", "use"])
    j = daily.merge(pan[["prov", "date", "tmax"]], on=["prov", "date"], how="left")
    rows = []
    for _, t in thr.iterrows():
        p = int(t["prov"])
        g = j[j["prov"] == p]
        if g.empty:
            continue
        ny = g["date"].nunique() / 365.25
        alert = g["tmax"] >= t["threshold_tmax_c"]
        heat = g["an_heat"].clip(lower=0)
        all_tmax = pan.loc[pan["prov"] == p, "tmax"].dropna()
        r = {"prov": p, "threshold_tmax_c": t["threshold_tmax_c"], "n_zones": t["n_zones"],
             "alert_days_per_year": float(alert.sum() / ny), "heat_an_per_year": float(heat.sum() / ny),
             "share_heat_an_on_alert_days": float(heat[alert].sum() / heat.sum()) if heat.sum() > 0 else np.nan,
             "threshold_pct_tmax": float((all_tmax < t["threshold_tmax_c"]).mean() * 100) if len(all_tmax) else np.nan}
        bb = b[(b["prov"] == p) & (b["subgroup"] == "all")]
        if len(bb):
            row = bb.iloc[0]
            pc = np.asarray(row["pcts"], float)
            grid = np.linspace(float(row["mmt"]), pc[100] + 3, 400)
            lr = risk.log_rr(row, grid)
            hit = np.where(np.exp(lr) >= 1.10)[0]
            if len(hit):
                x10 = float(grid[hit[0]])
                r["tmean_rr110"] = x10
                r["tmean_rr110_pct"] = float(np.interp(x10, pc, np.arange(101)))
                # the Tmax at the same percentile of the province's Tmax distribution: comparable with the threshold
                r["tmax_at_rr110_pct"] = float(np.nanpercentile(all_tmax, min(r["tmean_rr110_pct"], 100))) if len(all_tmax) else np.nan
        rows.append(r)
    out = pd.DataFrame(rows)
    if len(out):
        out["province"] = out["prov"].map(P.name)
        out["ccaa"] = out["prov"].map(P.ccaa_map())
    return out


def future_alert_days(cfg) -> pd.DataFrame | None:
    """Days per year above the official heat-alert threshold today and under each SSP/period (observed daily Tmax +
    the CMIP6 monthly change in daily maximum temperature; ensemble mean and GCM range): how much more often
    each province's prevention plan would be activated with today's thresholds."""
    thr = load_thresholds(cfg)
    if thr is None:
        return None
    try:
        from ..projections import cmip6
        dl = cmip6.load_deltas(cfg)
    except Exception:  # noqa: BLE001
        dl = None
    if dl is None or dl.empty:
        return None
    var = "tasmax" if (dl["variable"] == "tasmax").any() else "tas"
    dl = dl[dl["variable"] == var]
    pan = PN.load(cfg, "all", columns=["prov", "date", "tmax"])
    pan = pan[pan["date"].dt.year.isin(_complete_years(pan))]
    rows = []
    for _, t in thr.iterrows():
        p = int(t["prov"])
        g = pan[pan["prov"] == p].dropna(subset=["tmax"])
        if g.empty:
            continue
        ny = g["date"].dt.year.nunique()
        x, mon = g["tmax"].to_numpy(float), g["date"].dt.month.to_numpy()
        rows.append({"prov": p, "experiment": "present", "period": "present", "model": "observed",
                     "alert_days_per_year": float((x >= t["threshold_tmax_c"]).sum() / ny)})
        for (m, e, per), d in dl[dl["prov"] == p].groupby(["model", "experiment", "period"]):
            dm = d.set_index("month")["delta"].reindex(range(1, 13)).interpolate(limit_direction="both").to_numpy(float)
            rows.append({"prov": p, "experiment": e, "period": per, "model": m,
                         "alert_days_per_year": float(((x + dm[mon - 1]) >= t["threshold_tmax_c"]).sum() / ny)})
    out = pd.DataFrame(rows)
    if out.empty:
        return None
    fut = out[out["model"] != "observed"]
    ens = fut.groupby(["prov", "experiment", "period"])["alert_days_per_year"].agg(["mean", "min", "max", "count"]).reset_index()
    ens = ens.rename(columns={"mean": "alert_days_per_year", "min": "gcm_min", "max": "gcm_max", "count": "n_models"}).assign(model="ensemble")
    out = pd.concat([out, ens], ignore_index=True)
    out["delta_variable"] = var
    out["province"] = out["prov"].map(P.name)
    out["ccaa"] = out["prov"].map(P.ccaa_map())
    return out


def _complete_years(pan: pd.DataFrame) -> list[int]:
    n = pan.dropna(subset=["tmax"]).groupby(pan["date"].dt.year)["prov"].size() / max(pan["prov"].nunique(), 1)
    return [int(y) for y, k in n.items() if k >= 360]


# ------------------------------------------------------------------ alert thresholds: evaluation and proposals
SEASON_MONTHS = (5, 6, 7, 8, 9)       # the national plan is active from mid-May to 30 September
TRAIN_LAST_YEAR = 2019                 # proposals are chosen on 2015-2019 and checked on 2023-2026


def load_threshold_zones(cfg) -> pd.DataFrame | None:
    f = _input(cfg, "heat_alert_thresholds", "inputs/heat_alert_thresholds.csv")
    if f is None:
        return None
    d = pd.read_csv(f, dtype=str, keep_default_na=False, na_values=[""], comment="#")
    d.columns = [c.strip().lower() for c in d.columns]
    d["threshold_tmax_c"] = pd.to_numeric(d["threshold_tmax_c"], errors="coerce")
    d = d[d["threshold_tmax_c"].notna()].copy()
    d["prov"] = d["prov"].map(P.resolve).astype(int)
    return d


def _alert_stats(tmax, an, rr, years, c, n_season_years):
    a = tmax >= c
    tot = an.sum()
    return {"days_per_year": float(a.sum() / n_season_years),
            "share_heat_an": float(an[a].sum() / tot) if tot > 0 else np.nan,
            "mean_rr_alert_days": float(rr[a].mean()) if a.any() else np.nan}


def threshold_evaluation(cfg) -> dict[str, pd.DataFrame] | None:
    """For every province: where the official zone thresholds sit in the local distribution of daily maximum
    temperature, the model's daily relative risk below and above them, the share of heat-attributable deaths they
    capture, and two data-driven proposals chosen on 2015-2019 and checked on 2023-2026:
    - risk-based: the lowest Tmax c such that days with Tmax >= c carry on average a relative risk >= 1.10;
    - balanced: the c maximising (share of heat-attributable deaths on alert days) - (share of season days on alert).
    Daily relative risk = exp(overall cumulative log RR at that day's mean temperature vs the MMT), the quantity the
    forward attribution uses. Province-average Tmax is compared with zone thresholds (summarised as the unweighted mean
    and the minimum of the province's zones, because zone populations are not published)."""
    zones = load_threshold_zones(cfg)
    d_dir, eng = risk.engine_dir(cfg)
    fd = d_dir / f"daily_{eng}.parquet"
    b = risk.load_blup(cfg)
    if zones is None or not fd.exists() or b is None:
        return None
    daily = pd.read_parquet(fd)
    daily = daily[daily["subgroup"] == "all"][["prov", "date", "an_heat"]]
    daily["prov"] = daily["prov"].astype(int)
    pan = PN.load(cfg, "all", columns=["prov", "date", "tmax", "tmean", "use"])
    pan["prov"] = pan["prov"].astype(int)
    j = pan.merge(daily, on=["prov", "date"], how="left")
    j = j[j["use"] & j["tmax"].notna() & j["tmean"].notna() & j["date"].dt.month.isin(SEASON_MONTHS)].copy()
    j["year"] = j["date"].dt.year
    bb = b[b["subgroup"] == "all"].copy()
    bb["prov"] = bb["prov"].astype(int)
    bb = bb.set_index("prov")
    ev_rows, curve_rows, bin_rows = [], [], []
    for p, g in j.groupby("prov"):
        if p not in bb.index:
            continue
        row = bb.loc[p]
        tmax = g["tmax"].to_numpy(float)
        rr = np.exp(risk.log_rr(row, g["tmean"].to_numpy(float)))
        an = g["an_heat"].fillna(0).clip(lower=0).to_numpy(float)
        yrs = g["year"].to_numpy()
        tr, te = yrs <= TRAIN_LAST_YEAR, yrs > TRAIN_LAST_YEAR
        nsy = {k: max(m.sum() / 153.0, 1e-9) for k, m in (("all", np.ones(len(g), bool)), ("train", tr), ("test", te))}
        # 1-degree bins of Tmax: mean daily RR and heat-attributable deaths per season
        fl = np.floor(tmax)
        for v in np.unique(fl):
            m = fl == v
            bin_rows.append({"prov": p, "tmax_bin": float(v), "n_days": int(m.sum()), "mean_rr": float(rr[m].mean()),
                             "heat_an_per_season": float(an[m].sum() / nsy["all"])})
        cands = np.arange(np.floor(np.percentile(tmax, 50)), np.ceil(tmax.max()) + 0.25, 0.25)
        cur = []
        for c in cands:
            r = {"prov": p, "threshold": float(c)}
            for k, m in (("all", np.ones(len(g), bool)), ("train", tr), ("test", te)):
                if m.any():
                    st = _alert_stats(tmax[m], an[m], rr[m], yrs[m], c, nsy[k])
                    r.update({f"{kk}_{k}": vv for kk, vv in st.items()})
                    r[f"share_days_{k}"] = float((tmax[m] >= c).mean())
            cur.append(r)
        cur = pd.DataFrame(cur)
        curve_rows.append(cur)
        ok = cur["mean_rr_alert_days_train"].ge(1.10) if "mean_rr_alert_days_train" in cur else pd.Series(False, index=cur.index)
        prop_risk = float(cur.loc[ok, "threshold"].min()) if ok.any() else np.nan
        if "share_heat_an_train" in cur:
            jstat = cur["share_heat_an_train"] - cur["share_days_train"]
            prop_bal = float(cur.loc[jstat.idxmax(), "threshold"]) if jstat.notna().any() else np.nan
        else:
            prop_bal = np.nan
        z = zones[zones["prov"] == p]
        r = {"prov": p, "n_zones": int(len(z)), "thr_mean": float(z["threshold_tmax_c"].mean()) if len(z) else np.nan,
             "thr_min": float(z["threshold_tmax_c"].min()) if len(z) else np.nan,
             "thr_max": float(z["threshold_tmax_c"].max()) if len(z) else np.nan,
             "tmax_p50": float(np.percentile(tmax, 50)), "tmax_p95": float(np.percentile(tmax, 95)),
             "tmax_p99": float(np.percentile(tmax, 99)), "season_years": nsy["all"],
             "proposed_risk": prop_risk, "proposed_balanced": prop_bal}
        for lab in ("mean", "min"):
            c = r[f"thr_{lab}"]
            if not np.isfinite(c):
                continue
            r[f"pct_season_{lab}"] = float((tmax < c).mean() * 100)
            r[f"rr_below2_{lab}"] = float(rr[(tmax >= c - 2) & (tmax < c)].mean()) if ((tmax >= c - 2) & (tmax < c)).any() else np.nan
            r[f"rr_above2_{lab}"] = float(rr[(tmax >= c) & (tmax < c + 2)].mean()) if ((tmax >= c) & (tmax < c + 2)).any() else np.nan
            for k, m in (("all", np.ones(len(g), bool)), ("test", te)):
                if m.any():
                    st = _alert_stats(tmax[m], an[m], rr[m], yrs[m], c, nsy[k])
                    r.update({f"official_{lab}_{kk}_{k}": vv for kk, vv in st.items()})
        for lab in ("risk", "balanced"):
            c = r[f"proposed_{lab}"]
            if np.isfinite(c):
                r[f"pct_season_{lab}"] = float((tmax < c).mean() * 100)
                for k, m in (("all", np.ones(len(g), bool)), ("test", te)):
                    if m.any():
                        st = _alert_stats(tmax[m], an[m], rr[m], yrs[m], c, nsy[k])
                        r.update({f"proposed_{lab}_{kk}_{k}": vv for kk, vv in st.items()})
        # Tmax bin where the mean daily RR first reaches 1.10 / 1.20 (all years)
        bins = pd.DataFrame([x for x in bin_rows if x["prov"] == p]).sort_values("tmax_bin")
        for lvl in (1.10, 1.20):
            hit = bins[(bins["mean_rr"] >= lvl) & (bins["n_days"] >= 5)]
            r[f"tmax_rr{int(round(lvl * 100))}"] = float(hit["tmax_bin"].min()) if len(hit) else np.nan
        ev_rows.append(r)
    if not ev_rows:
        return None
    ev = pd.DataFrame(ev_rows)
    for t in (ev,):
        t["province"] = t["prov"].map(P.name)
        t["ccaa"] = t["prov"].map(P.ccaa_map())
    zones = zones.assign(province=zones["prov"].map(P.name), ccaa=zones["prov"].map(P.ccaa_map()))
    return {"thresholds_eval": ev, "thresholds_curve": pd.concat(curve_rows, ignore_index=True),
            "thresholds_rrbins": pd.DataFrame(bin_rows), "thresholds_zones": zones}


def run(cfg) -> dict[str, pd.DataFrame]:
    out = {}
    fa = future_alert_days(cfg)
    if fa is not None:
        out["alert_days_future"] = fa
    bc = burden_capacity(cfg)
    if bc is not None:
        out["burden_capacity"] = bc
    ac = alert_coverage(cfg)
    if ac is not None:
        out["alert_coverage"] = ac
    hs = indicators_by_province(cfg)
    if hs is not None:
        out["health_system_inputs_province"] = hs
    te = threshold_evaluation(cfg)
    if te is not None:
        out.update(te)
    return out
