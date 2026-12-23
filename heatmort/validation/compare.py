"""Out-of-sample comparison of every model on the shared folds, DLNM–ML agreement, and external benchmarks
(MoMo's own temperature-attributable deaths; INE EDeS weekly deaths).

Scores (per model; pooled, per province, Basque Country, climate zone):
  Poisson deviance, CRPS, log score, PIT uniformity, 90% interval coverage — raw and LEVEL-ADJUSTED (each
  province-test-year rescaled by its O/E, which isolates short-term skill from annual-level extrapolation);
  calibration O/E on the hottest and coldest 5% of days (province-specific percentiles) with exact CIs;
  skill vs the no-temperature baseline; Diebold–Mariano tests vs the reference DLNM on daily national losses
  (HAC, Holm-adjusted) and moving-block-bootstrap CIs for mean CRPS differences.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import metrics as M
from .. import panel as PN
from .. import provinces as P
from ..predstore import load as load_pred
from ..predstore import nb_size
from ..utils import atomic_write_parquet, get_logger, write_json

log = get_logger("compare")
REFERENCE = "dlnm_blup"


def _scored(cfg) -> pd.DataFrame:
    pred = load_pred(cfg)
    if not len(pred):
        return pred
    pan = PN.load(cfg, "all", columns=["prov", "date", "tmean", "use", "base"])
    pred = pred.merge(pan[["prov", "date", "tmean"] + (["base"] if "base" in pan else [])], on=["prov", "date"], how="left")
    pred["size"] = nb_size(pred)
    sc = M.score_frame(pred["y"].to_numpy(), pred["mu"].to_numpy(), pred["size"].to_numpy())
    pred = pd.concat([pred.reset_index(drop=True), sc], axis=1)
    lo90, hi90 = M.nb_quantile(0.05, pred["mu"], pred["size"]), M.nb_quantile(0.95, pred["mu"], pred["size"])
    pred["cov90"] = ((np.rint(pred["y"]) >= lo90) & (np.rint(pred["y"]) <= hi90)).astype(float)
    # level-adjusted: rescale mu per (model, province, test year) by O/E
    oe = pred.groupby(["model", "prov", "test_year"])[["y", "mu"]].transform("sum")
    mu_adj = pred["mu"] * (oe["y"] / oe["mu"])
    pred["dev_adj"] = M.poisson_deviance(pred["y"], mu_adj)
    pred["crps_adj"] = M.crps_nb(pred["y"].to_numpy(), mu_adj.to_numpy(), M.size_from_phi(mu_adj.to_numpy(), pred.get("phi", pd.Series(1.0, index=pred.index)).fillna(1.0).to_numpy()))
    # extremes: province-specific P95/P5 of tmean over the scored days
    q = pred.drop_duplicates(["prov", "date"]).groupby("prov")["tmean"].quantile([0.05, 0.95]).unstack()
    pred["hot5"] = pred["tmean"] >= pred["prov"].map(q[0.95])
    pred["cold5"] = pred["tmean"] <= pred["prov"].map(q[0.05])
    tab = P.table().set_index("ine_code")
    pred["climate_zone"] = pred["prov"].map(tab["climate_zone"])
    pred["basque"] = pred["prov"].isin(P.BASQUE)
    pred["ccaa"] = pred["prov"].map(P.ccaa_map())
    return pred


def _r2(g: pd.DataFrame) -> dict:
    """R² three ways. pooled: around the overall mean — dominated by the differences in size between
    provinces (Madrid vs Soria), so it looks excellent and says little; r2 (reported): around each province's mean;
    r2_dev: share of the day-to-day DEVIATIONS from MoMo's expected deaths (y - base) that the model explains, the
    scale of Boudreault et al. 2023 (their response was deaths minus a seasonal baseline)."""
    err2 = float(np.sum((g["mu"] - g["y"]) ** 2))
    y = g["y"].to_numpy(float)
    pooled = 1 - err2 / float(np.sum((y - y.mean()) ** 2))
    within = g["y"] - g.groupby("prov")["y"].transform("mean")
    r2w = 1 - err2 / float(np.sum(within ** 2))
    r2d = np.nan
    if "base" in g and g["base"].notna().any():
        h = g[g["base"].notna()]
        d = h["y"] - h["base"]
        dd = d - d.groupby(h["prov"]).transform("mean")
        r2d = 1 - float(np.sum((h["mu"] - h["y"]) ** 2)) / float(np.sum(dd ** 2))
    return {"r2": float(r2w), "r2_pooled": float(pooled), "r2_dev": float(r2d)}


def _summary(g: pd.DataFrame) -> pd.Series:
    err = g["mu"] - g["y"]
    out = {"n": len(g), "rmse": float(np.sqrt(np.mean(err ** 2))), "mae": float(np.mean(np.abs(err))),
           **(_r2(g) if len(g) > 1 else {"r2": np.nan, "r2_pooled": np.nan, "r2_dev": np.nan}),
           "dev": g["dev"].mean(), "crps": g["crps"].mean(), "logs": g["logs"].mean(),
           "dev_adj": g["dev_adj"].mean(), "crps_adj": g["crps_adj"].mean(), "cov90": g["cov90"].mean(),
           "pit_dev": float(np.abs(M.pit_hist(g["pit"].dropna()) - 0.1).sum()), "OE": g["y"].sum() / g["mu"].sum()}
    for k in ("hot5", "cold5"):
        s = g[g[k]]
        r = M.oe_ratio(s["y"], s["mu"])
        out.update({f"OE_{k}": r["OE"], f"OE_{k}_lo": r["lo"], f"OE_{k}_hi": r["hi"], f"crps_{k}": s["crps"].mean(),
                    f"dev_{k}": s["dev"].mean()})
    return pd.Series(out)


def cv_tables(cfg) -> dict[str, pd.DataFrame]:
    allpred = _scored(cfg)
    if not len(allpred):
        return {}
    tables = {}
    held = allpred["model"].str.endswith(("_lopo", "_loco"))
    pred = allpred[~held]
    for suffix, name in (("_lopo", "transfer"), ("_loco", "transfer_ccaa")):
        tr = allpred[allpred["model"].str.endswith(suffix)]
        if not len(tr):
            continue
        last = tr["fold"].max()
        sub = allpred[(allpred["fold"] == last) & allpred["model"].isin(["dlnm_prov", "dlnm_blup", "gbm"] + sorted(tr["model"].unique()))]
        c = sub.groupby(["prov", "date"])["model"].nunique()
        sub = sub.set_index(["prov", "date"]).loc[c[c == sub["model"].nunique()].index].reset_index()
        tables[name] = sub.groupby("model").apply(_summary).reset_index()
        if suffix == "_loco":
            tables["transfer_ccaa_by_ccaa"] = sub.groupby(["model", "ccaa"]).apply(_summary).reset_index()
    common = pred.groupby(["prov", "date"])["model"].nunique()
    nmod = pred["model"].nunique()
    keep = common[common == nmod].index           # score every model on the SAME days
    cov = pred.groupby(["model", "fold"]).size().rename("n_rows").reset_index()
    cov["n_common"] = cov["fold"].map(pred.set_index(["prov", "date"]).loc[keep].reset_index().groupby("fold")["date"].size()
                                      / max(nmod, 1))
    cov["share_of_common"] = cov["n_common"] / cov["n_rows"]
    tables["coverage"] = cov
    if len(keep) < 0.99 * len(common):
        log.warning("only %d of %d province-days are predicted by every model: see cv_coverage", len(keep), len(common))
    pred = pred.set_index(["prov", "date"]).loc[keep].reset_index()
    tables["pooled"] = pred.groupby("model").apply(_summary).reset_index()
    tables["by_province"] = pred.groupby(["model", "prov"]).apply(_summary).reset_index()
    tables["basque"] = pred[pred["basque"]].groupby("model").apply(_summary).reset_index()
    tables["by_zone"] = pred.groupby(["model", "climate_zone"]).apply(_summary).reset_index()
    tables["by_fold"] = pred.groupby(["model", "test_year"]).apply(_summary).reset_index()
    tables["by_ccaa"] = pred.groupby(["model", "ccaa"]).apply(_summary).reset_index()
    mo = pd.to_datetime(pred["date"]).dt.month
    pred["season"] = np.select([mo.isin([12, 1, 2]), mo.isin([3, 4, 5]), mo.isin([6, 7, 8])], ["DJF", "MAM", "JJA"], "SON")
    pred["month"] = mo.to_numpy()
    tables["by_season"] = pred.groupby(["model", "season"]).apply(_summary).reset_index()
    tables["by_month"] = pred.groupby(["model", "month"]).apply(_summary).reset_index()
    tables["by_province_year"] = pred.groupby(["model", "prov", "test_year"]).apply(_summary).reset_index()
    tables["annual"] = annual_accuracy(pred)
    tables["annual_summary"] = annual_summary(tables["annual"])
    tables["best_model"] = best_model(tables["by_province"], tables["by_ccaa"], tables["pooled"])
    base = tables["pooled"].set_index("model")
    if "baseline" in base.index:
        tables["pooled"]["skill_crps_vs_baseline"] = 1 - tables["pooled"]["crps"] / base.loc["baseline", "crps"]
        tables["pooled"]["skill_crps_hot5_vs_baseline"] = 1 - tables["pooled"]["crps_hot5"] / base.loc["baseline", "crps_hot5"]
    # DM tests on daily national mean losses vs the reference; block-bootstrap CI of the mean difference
    rows = []
    ref = REFERENCE if REFERENCE in pred["model"].unique() else pred["model"].unique()[0]
    daily = pred.groupby(["model", "date"])[["crps", "dev", "crps_adj"]].mean()
    hot = pred[pred["hot5"]].groupby(["model", "date"])[["crps"]].mean()
    for m in pred["model"].unique():
        if m == ref:
            continue
        for loss, D_ in (("crps", daily), ("dev", daily), ("crps_adj", daily), ("crps_hot5", hot.rename(columns={"crps": "crps_hot5"}))):
            a = D_.loc[m][loss] if loss in D_.loc[m] else None
            b = D_.loc[ref][loss] if loss in D_.loc[ref] else None
            if a is None or b is None:
                continue
            j = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna().sort_index()
            if len(j) < 20:
                continue
            dm = M.diebold_mariano(j["a"].to_numpy(), j["b"].to_numpy(), lag=int(cfg["validation"]["dm_lag"]))
            est, lo, hi = M.block_bootstrap_ci((j["a"] - j["b"]).to_numpy(), block=int(cfg["validation"]["block_days"]),
                                               n_boot=int(cfg["validation"]["n_boot"]))
            rows.append({"model": m, "reference": ref, "loss": loss, "mean_diff": est, "lo": lo, "hi": hi, "dm_stat": dm["stat"],
                         "p": dm["p"], "n_days": dm["n"]})
    dmt = pd.DataFrame(rows)
    if len(dmt):
        dmt["p_holm"] = M.holm(dmt["p"].fillna(1.0).tolist())
    tables["dm_tests"] = dmt
    return tables


SEASONS = {"year": list(range(1, 13)), "summer_JJAS": [6, 7, 8, 9], "winter_JFM_D": [1, 2, 3, 12]}


def annual_accuracy(pred: pd.DataFrame) -> pd.DataFrame:
    """Yearly precision, the scale at which health services plan: observed vs predicted deaths per test year (whole
    year, summer, winter) and on the hottest / coldest 5% of days, for every model, province, autonomous community
    and Spain; percentage error = 100 (pred - obs) / obs."""
    p = pred.copy()
    p["month"] = pd.to_datetime(p["date"]).dt.month
    rows = []
    for season, months in SEASONS.items():
        s = p[p["month"].isin(months)]
        for level, keys in (("province", ["prov"]), ("ccaa", ["ccaa"]), ("spain", [])):
            g = s.groupby(["model", "test_year"] + keys)[["y", "mu"]].sum().reset_index()
            g["unit"] = g[keys[0]].astype(str) if keys else "ES"
            rows.append(g.assign(level=level, season=season)[["model", "test_year", "level", "unit", "season", "y", "mu"]])
    for flag in ("hot5", "cold5"):
        s = p[p[flag]]
        for level, keys in (("province", ["prov"]), ("ccaa", ["ccaa"]), ("spain", [])):
            g = s.groupby(["model", "test_year"] + keys)[["y", "mu"]].sum().reset_index()
            g["unit"] = g[keys[0]].astype(str) if keys else "ES"
            rows.append(g.assign(level=level, season=f"{flag}_days")[["model", "test_year", "level", "unit", "season", "y", "mu"]])
    out = pd.concat(rows, ignore_index=True).rename(columns={"y": "observed", "mu": "predicted"})
    out["pct_error"] = 100 * (out["predicted"] - out["observed"]) / out["observed"].where(out["observed"] > 0)
    out["abs_pct_error"] = out["pct_error"].abs()
    return out


def annual_summary(an: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute percentage error of the yearly totals and the share of province-years within ±5%."""
    if not len(an):
        return an
    g = an.groupby(["model", "level", "season"])
    out = g["abs_pct_error"].agg(mape="mean", median_ape="median").reset_index()
    out["bias_pct"] = g["pct_error"].mean().to_numpy()
    out["share_within_5pct"] = g["abs_pct_error"].apply(lambda v: float((v <= 5).mean())).to_numpy()
    out["n"] = g.size().to_numpy()
    return out


def best_model(by_prov: pd.DataFrame, by_ccaa: pd.DataFrame, pooled: pd.DataFrame) -> pd.DataFrame:
    """Which model predicts best in each province / autonomous community (lowest level-adjusted CRPS, i.e. short-term
    skill), with the runner-up and the gain over the reference DLNM; ties within 1% are flagged."""
    rows = []
    for level, tab, key in (("province", by_prov, "prov"), ("ccaa", by_ccaa, "ccaa"), ("spain", pooled.assign(unit="ES"), "unit")):
        for unit, g in tab.groupby(key):
            for metric in ("crps_adj", "crps", "crps_hot5"):
                if metric not in g or g[metric].isna().all():
                    continue
                o = g.dropna(subset=[metric]).sort_values(metric)
                ref = o.loc[o["model"] == REFERENCE, metric]
                b = o.iloc[0]
                rec = {"level": level, "unit": str(unit), "metric": metric, "best": b["model"], "best_value": b[metric],
                       "runner_up": o.iloc[1]["model"] if len(o) > 1 else None,
                       "gain_vs_runner_up_pct": 100 * (1 - b[metric] / o.iloc[1][metric]) if len(o) > 1 else np.nan,
                       "gain_vs_dlnm_pct": 100 * (1 - b[metric] / ref.iloc[0]) if len(ref) else np.nan}
                rec["tie_within_1pct"] = bool(rec["gain_vs_runner_up_pct"] < 1) if np.isfinite(rec["gain_vs_runner_up_pct"]) else False
                rows.append(rec)
    return pd.DataFrame(rows)


def agreement(cfg) -> pd.DataFrame:
    """Attributable fractions (heat, cold) per province: DLNM (MC CI) vs each ML model (block-bootstrap CI)."""
    d_dir = cfg.path("outputs") / "dlnm"
    fd = d_dir / "totals_r.parquet" if (d_dir / "totals_r.parquet").exists() else d_dir / "totals_python.parquet"
    fm = cfg.path("outputs") / "ml" / "totals.parquet"
    if not fd.exists() or not fm.exists():
        return pd.DataFrame()
    dl = pd.read_parquet(fd)
    dl = dl[(dl["subgroup"] == "all") & (dl["period"] == "all") & dl["component"].isin(["heat", "cold"])]
    ml = pd.read_parquet(fm)
    ml = ml[(ml["period"] == "all") & ml["component"].isin(["heat", "cold"])]
    nat = ml.groupby(["model", "boot", "component"], as_index=False)[["an", "deaths"]].sum().assign(prov="ES")
    ml = pd.concat([ml, nat], ignore_index=True)
    ml["af"] = ml["an"] / ml["deaths"]
    pt = ml[ml["boot"] == 0].set_index(["model", "prov", "component"])["af"]
    bs = ml[ml["boot"] > 0].groupby(["model", "prov", "component"])["af"].quantile([0.025, 0.975]).unstack()
    rows = []
    for (m, p, c), af in pt.items():
        d = dl[(dl["prov"] == str(p)) & (dl["component"] == c)]
        if not len(d):
            continue
        d = d.iloc[0]
        lo, hi = (bs.loc[(m, p, c)].tolist() if (m, p, c) in bs.index else [np.nan, np.nan])
        se_d = (d["af_hi"] - d["af_lo"]) / 3.92
        se_m = (hi - lo) / 3.92 if np.isfinite(lo) else np.nan
        diff = af - d["af"]
        se = np.sqrt(se_d ** 2 + (se_m if np.isfinite(se_m) else 0) ** 2)
        rows.append({"model": m, "prov": str(p), "component": c, "af_dlnm": d["af"], "af_dlnm_lo": d["af_lo"], "af_dlnm_hi": d["af_hi"],
                     "af_ml": af, "af_ml_lo": lo, "af_ml_hi": hi, "diff": diff, "diff_lo": diff - 1.96 * se, "diff_hi": diff + 1.96 * se,
                     "ci_overlap": bool(max(lo, d["af_lo"]) <= min(hi, d["af_hi"])) if np.isfinite(lo) else np.nan})
    return pd.DataFrame(rows)


def ccc(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3:
        return np.nan
    sxy = np.cov(x, y, ddof=0)[0, 1]
    return float(2 * sxy / (x.var() + y.var() + (x.mean() - y.mean()) ** 2))


def agreement_summary(ag: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(seed)
    for (m, c), g in ag[ag["prov"] != "ES"].groupby(["model", "component"]):
        x, y = g["af_dlnm"].to_numpy(), g["af_ml"].to_numpy()
        boots = [ccc(x[i], y[i]) for i in (rng.integers(0, len(x), len(x)) for _ in range(n_boot))] if len(x) >= 3 else []
        d = y - x
        rows.append({"model": m, "component": c, "n_prov": len(g), "ccc": ccc(x, y),
                     "ccc_lo": np.nanquantile(boots, 0.025) if boots else np.nan, "ccc_hi": np.nanquantile(boots, 0.975) if boots else np.nan,
                     "ba_bias": float(np.mean(d)), "ba_loa_lo": float(np.mean(d) - 1.96 * np.std(d, ddof=1)) if len(d) > 1 else np.nan,
                     "ba_loa_hi": float(np.mean(d) + 1.96 * np.std(d, ddof=1)) if len(d) > 1 else np.nan,
                     "share_ci_overlap": float(np.nanmean(g["ci_overlap"].astype(float)))})
    return pd.DataFrame(rows)


def momo_compare(cfg) -> dict[str, pd.DataFrame]:
    """Our heat/cold attributable deaths vs MoMo's own (defunciones_atrib_exc_temp / _def_temp): daily
    correlation per province, seasonal totals per year (JJAS heat, DJFM cold), national monthly totals."""
    out = {}
    d_dir = cfg.path("outputs") / "dlnm"
    fd = d_dir / "daily_r.parquet" if (d_dir / "daily_r.parquet").exists() else d_dir / "daily_python.parquet"
    if not fd.exists():
        return out
    dl = pd.read_parquet(fd)
    dl = dl[dl["subgroup"] == "all"]
    pan = PN.load(cfg, "all", columns=["prov", "date", "momo_heat", "momo_cold", "use"])
    j = dl.merge(pan, on=["prov", "date"], how="left")
    srcs = {"dlnm": j}
    fm = cfg.path("outputs") / "ml" / "daily.parquet"
    if fm.exists():
        ml = pd.read_parquet(fm)
        for m, g in ml.groupby("model"):
            srcs[m] = g.merge(pan, on=["prov", "date"], how="left")
    rows, seas, mon = [], [], []
    for name, d in srcs.items():
        for p, g in d.groupby("prov"):
            for comp, mcol in (("heat", "momo_heat"), ("cold", "momo_cold")):
                a, b = g[f"an_{comp}"], g[mcol]
                ok = a.notna() & b.notna()
                rows.append({"source": name, "prov": p, "component": comp, "r_daily": float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 10 and b[ok].std() > 0 else np.nan,
                             "ours": float(a[ok].sum()), "momo": float(b[ok].sum())})
        d = d.copy()
        d["season_year"] = np.where(d["date"].dt.month == 12, d["date"].dt.year + 1, d["date"].dt.year)
        for comp, months, mcol in (("heat", [6, 7, 8, 9], "momo_heat"), ("cold", [12, 1, 2, 3], "momo_cold")):
            s = d[d["date"].dt.month.isin(months)].groupby(["prov", "season_year"])[[f"an_{comp}", mcol]].sum().reset_index()
            s.columns = ["prov", "season_year", "ours", "momo"]
            seas.append(s.assign(source=name, component=comp))
        d["month"] = d["date"].dt.strftime("%Y-%m")
        mm = d.groupby("month")[["an_heat", "an_cold", "momo_heat", "momo_cold"]].sum().reset_index()
        mon.append(mm.assign(source=name))
    out["momo_daily"] = pd.DataFrame(rows)
    out["momo_seasonal"] = pd.concat(seas, ignore_index=True)
    out["momo_monthly_national"] = pd.concat(mon, ignore_index=True)
    return out


def edes_check(cfg) -> pd.DataFrame:
    f = cfg.path("interim") / "edes_weekly.parquet"
    if not f.exists():
        return pd.DataFrame()
    e = pd.read_parquet(f)
    pan = PN.load(cfg, "all", columns=["prov", "date", "deaths", "iso_year", "iso_week"])
    w = pan.groupby(["prov", "iso_year", "iso_week"])["deaths"].agg(["sum", "count"]).reset_index()
    w = w[w["count"] == 7].merge(e, on=["prov", "iso_year", "iso_week"])
    return w.groupby("prov").apply(lambda g: pd.Series({"weeks": len(g), "ratio_momo_edes": g["sum"].sum() / g["edes_deaths"].sum(),
                                                        "r": np.corrcoef(g["sum"], g["edes_deaths"])[0, 1] if len(g) > 3 else np.nan})).reset_index()


def run(cfg) -> None:
    out = cfg.path("outputs") / "validation"
    out.mkdir(parents=True, exist_ok=True)
    tabs = cv_tables(cfg)
    for k, v in tabs.items():
        if len(v):
            atomic_write_parquet(v, out / f"cv_{k}.parquet")
    ag = agreement(cfg)
    if len(ag):
        atomic_write_parquet(ag, out / "agreement_af.parquet")
        atomic_write_parquet(agreement_summary(ag, int(cfg["validation"]["n_boot"])), out / "agreement_summary.parquet")
    for k, v in momo_compare(cfg).items():
        atomic_write_parquet(v, out / f"{k}.parquet")
    e = edes_check(cfg)
    if len(e):
        atomic_write_parquet(e, out / "edes_check.parquet")
    from . import leakage

    try:
        leakage.cases_audit(cfg)
    except Exception as ex:  # noqa: BLE001
        log.warning("cases audit skipped: %s", ex)
    log.info("comparison tables written to %s", out)
