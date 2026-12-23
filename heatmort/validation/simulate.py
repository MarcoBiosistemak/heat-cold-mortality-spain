"""Semi-synthetic validation with a KNOWN truth — what neither paper does.

Each replicate keeps the REAL exposures, calendar and population of the panel and replaces deaths by draws
from a known model (baseline level calibrated to each province's observed mean deaths; MMT set to the
province's estimated MMT when a real-data DLNM run exists). Scenarios:
  dlnm_truth            smooth J/U-shaped cumulative curve, heat lags 0–4, cold lags 1–21 (DLNM is well specified)
  hockey_stick          flat until MMT+3 °C then linear (sharp threshold)
  night_heat            extra risk from hot nights (P90 of night temperature), beyond daily mean temperature
  humidity_interaction  extra heat risk when Humidex is high (P85), beyond temperature
  null_compound         = dlnm_truth; used to measure FALSE POSITIVES of Wu's compound-heat contrast
  latent_epidemic       unmeasured winter epidemics triggered after cold spells (confounding by season)
Methods scored against the truth (heat, cold; province and national totals): two-stage DLNM (BLUP), LightGBM
counterfactual, Wu daily vs weekly designs (summer heat AN). Metrics: bias, relative bias, RMSE, 95% CI
coverage and width (MC standard errors across replicates). One array task = one (scenario, replicate chunk).
"""
from __future__ import annotations

import math
import zlib

import numpy as np
import pandas as pd

from .. import panel as PN
from ..data import holidays_es
from ..models import dlnm as D
from ..synthetic import simulate_deaths
from ..utils import atomic_write_parquet, get_logger

log = get_logger("validation.sim")


def tasks(cfg) -> list[dict]:
    v = cfg["validation"]["sim"]
    chunk = int(v.get("reps_per_task", 5))
    out = []
    for sc in v["scenarios"] + (["latent_epidemic"] if "latent_epidemic" not in v["scenarios"] else []):
        for c in range(math.ceil(int(v["n_rep"]) / chunk)):
            out.append({"scenario": sc, "reps": list(range(c * chunk, min((c + 1) * chunk, int(v["n_rep"]))))})
    return out


def _base_panel(cfg) -> tuple[pd.DataFrame, pd.DataFrame, dict, dict, dict]:
    df = PN.load(cfg, "all")
    v = cfg["validation"]["sim"]
    years = set(int(y) for y in v["years"])
    provs = sorted(df["prov"].unique())
    if len(provs) > int(v["provinces_per_rep"]):
        rng = np.random.default_rng(int(cfg.get("seed", 1)))
        provs = sorted(rng.choice(provs, int(v["provinces_per_rep"]), replace=False).tolist())
    df = df[df["prov"].isin(provs)]
    pop = pd.read_parquet(cfg.path("interim") / "population.parquet")
    mmt = {}
    f = cfg.path("outputs") / "dlnm" / "blup_python.parquet"
    if f.exists():
        b = pd.read_parquet(f)
        b = b[b["subgroup"] == "all"]
        mmt = {int(r.prov): float(r.mmt) for r in b.itertuples()}
    # the true exposure-response curve of each province is its FITTED (BLUP) all-ages curve, so the
    # simulated burden has realistic size (a generic curve, tuned for an MMT near P78, gave a heat AF
    # of ~60% with the real MMTs near P59)
    curves = {}
    fc = cfg.path("outputs") / "dlnm" / "curves_python.parquet"
    if fc.exists() and v.get("truth", "fitted") == "fitted":
        c = pd.read_parquet(fc)
        c = c[(c["subgroup"] == "all") & np.isfinite(c["rr"]) & (c["rr"] > 0)]
        curves = {int(p_): (g["temp"].to_numpy(float), np.log(g["rr"].to_numpy(float))) for p_, g in c.groupby("prov")}
    lvl = {}
    obs_mean = df[df["use"]].groupby("prov")["deaths"].mean()
    for p_ in provs:
        lvl[p_] = float(obs_mean.get(p_, np.nan))
    keep = df["year"].isin(years) | (df["date"] < pd.Timestamp(f"{min(years)}-01-01"))
    return df[keep].copy(), pop, mmt, lvl, curves


def simulate_panel(cfg, df: pd.DataFrame, pop, mmt, lvl, scenario: str, seed: int,
                   curves: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    sc = "dlnm" if scenario in ("dlnm_truth", "null_compound") else scenario
    exp = df[["prov", "date", "tmean", "tnight", "humidex_mean"]].drop_duplicates(["prov", "date"])
    hol = holidays_es.table(sorted(exp["prov"].unique()), sorted(exp["date"].dt.year.unique()))
    # calibrate the baseline level: first pass at level 1, then scale to the province's observed mean
    probe = simulate_deaths(exp, pop, seed=seed, scenario=sc, hol=hol, mmt_by_prov=mmt or None, curve_by_prov=curves or None)
    m0 = probe.groupby("prov")["mu0"].sum() / probe.groupby("prov")["date"].nunique()
    scale = {p: (lvl[p] / m0[p]) if np.isfinite(lvl.get(p, np.nan)) and m0[p] > 0 else 1.0 for p in m0.index}
    sim = simulate_deaths(exp, pop, seed=seed, scenario=sc, hol=hol, mmt_by_prov=mmt or None, level_by_prov=scale,
                          curve_by_prov=curves or None)
    tot = sim.groupby(["prov", "date"], as_index=False)[["obs", "mu", "mu0", "an_heat_true", "an_cold_true",
                                                         "an_heat_true_fwd", "an_cold_true_fwd"]].sum()
    out = df.drop(columns=["deaths"]).merge(tot.rename(columns={"obs": "deaths"}), on=["prov", "date"], how="left")
    out["use"] = out["use"] & out["deaths"].notna()
    return out, tot


def truth_totals(tot: pd.DataFrame, use_dates: pd.DataFrame, perspective: str = "back") -> dict:
    """True attributable totals. perspective 'forw' (cumulative curve at the exposure day × mean future deaths,
    what the DLNM and Wu designs estimate) or 'back' (lag contributions to the deaths of each day, what the
    GBM counterfactual estimates). Both are reported; each method is scored against its own perspective."""
    t = tot.merge(use_dates, on=["prov", "date"])
    jjas = t["date"].dt.month.isin([6, 7, 8, 9])
    sfx = "_fwd" if perspective == "forw" else ""
    out = {}
    for p, g in t.groupby("prov"):
        out[(str(p), "all", "heat")] = g[f"an_heat_true{sfx}"].sum()
        out[(str(p), "all", "cold")] = g[f"an_cold_true{sfx}"].sum()
        out[(str(p), "summer", "heat")] = g.loc[jjas.loc[g.index], f"an_heat_true{sfx}"].sum()
    for k in ("heat", "cold"):
        out[("ES", "all", k)] = t[f"an_{k}_true{sfx}"].sum()
    out[("ES", "summer", "heat")] = t.loc[jjas, f"an_heat_true{sfx}"].sum()
    return out


def run_rep(cfg, scenario: str, rep: int, methods: list[str]) -> list[dict]:
    df0, pop, mmt, lvl, curves = _base_panel(cfg)
    seed = int(cfg.get("seed", 1)) * 7 + zlib.crc32(scenario.encode()) % 997 + 101 * rep
    df, tot = simulate_panel(cfg, df0, pop, mmt, lvl, scenario, seed % (2 ** 31), curves=curves)
    ud = df.loc[df["use"], ["prov", "date"]]
    truths = {"forw": truth_totals(tot, ud, "forw"), "back": truth_totals(tot, ud, "back")}
    persp = {"dlnm": "forw", "wu_daily": "forw", "wu_weekly": "forw", "gbm": "back"}
    rows = []

    def add(method, key, est, lo=np.nan, hi=np.nan):
        tr = truths[persp.get(method, "forw")].get(key)
        if tr is None or not np.isfinite(est):
            return
        rows.append({"scenario": scenario, "rep": rep, "method": method, "prov": key[0], "period": key[1],
                     "component": key[2], "est": float(est), "lo": float(lo), "hi": float(hi), "truth": float(tr)})

    if "dlnm" in methods:
        spec = D.Spec.from_cfg(cfg)
        res = D.two_stage(df, spec, list(cfg["dlnm"]["meta_predictors"]), np.random.default_rng(seed),
                          n_sim=int(cfg.get_path("validation.sim.dlnm_n_sim", 200)), with_periods=False)
        t = res["totals"]
        for r in t[t["component"].isin(["heat", "cold"])].itertuples():
            add("dlnm", (r.prov, "all", r.component), r.an, r.an_lo, r.an_hi)
        dd = res["daily"]
        js = dd["date"].dt.month.isin([6, 7, 8, 9])
        for p, g in dd[js].groupby("prov"):
            add("dlnm", (str(p), "summer", "heat"), g["an_heat"].sum())
        add("dlnm", ("ES", "summer", "heat"), dd.loc[js, "an_heat"].sum())
    if "gbm" in methods:
        from ..models import ml_runner as MR

        class _Data(MR.Data):
            def __init__(self, cfg, frames):
                self.cfg = cfg
                self.frames = frames
                from .. import features as FE

                self.spec = FE.FeatureSpec.from_cfg(cfg)

        data = _Data(cfg, D.province_frames(df))
        F, G, refs = data.build()
        use = G["use"].to_numpy(bool) & G["deaths"].notna().to_numpy()
        m = MR.fit_model(cfg, "gbm", F, G, use)
        att = MR.attribution(cfg, "gbm", m, data, refs, boot=1, curve_step=5)
        tt = att["totals"]
        for comp in ("heat", "cold"):
            sub = tt[(tt["period"] == "all") & (tt["component"] == comp)]
            for r in sub.itertuples():
                add("gbm", (r.prov, "all", comp), r.an)
            add("gbm", ("ES", "all", comp), sub["an"].sum())
        js = [p for p in tt["period"].unique() if p.endswith("JJAS")]
        sub = tt[tt["period"].isin(js) & (tt["component"] == "heat")]
        for p, g in sub.groupby("prov"):
            add("gbm", (p, "summer", "heat"), g["an"].sum())
        add("gbm", ("ES", "summer", "heat"), sub["an"].sum())
    if "wu" in methods:
        rows += wu_rep(cfg, df, truths["forw"], scenario, rep)
    return rows


def wu_rep(cfg, df, truth, scenario, rep) -> list[dict]:
    """Summer heat AN of Wu's designs vs truth, and the compound-vs-daytime contrast (false positives under
    null_compound) with Wu's IN-SAMPLE thresholds."""
    from ..wu import design as W
    from ..wu import indicators as I

    frames = D.province_frames(df)
    thr = I.thresholds(frames, cfg).set_index("prov")
    rows = []
    fits_d, fits_w, wks = [], [], []
    for p, g in frames.items():
        if p not in thr.index:
            continue
        th = thr.loc[p].to_dict()
        fd = W.fit_daily(g, th, cfg)
        wk = W.to_weekly(g, th)
        fw = W.fit_weekly(wk, cfg)
        if fd is not None:
            fits_d.append(fd)
        if fw is not None:
            fw["prov"] = p
            fits_w.append(fw)
            wks.append(wk)
    out = []
    for design, fits in (("wu_daily", fits_d), ("wu_weekly", fits_w)):
        if len(fits) < 2:
            continue
        _, blups = W.pool_curve(fits)
        st = W.pool_strata(fits).set_index("term")
        tot_es = 0.0
        for f, b in zip(fits, blups):
            mh = W.mmh(f["cb"], b, f["h_pcts"])
            p = f["prov"]
            if design == "wu_daily":
                g = frames[p]
                sl = f["ST"].to_numpy(float) @ np.nan_to_num(st.loc[f["strata_names"], "est"].to_numpy())
                an = W.heat_an(g["humidex_mean"].to_numpy(float), np.where(f["rows"], g["deaths"].to_numpy(float), np.nan),
                               f["cb"], b, mh, sl, int(cfg["wu"]["daily_lag_max"]))
                est = float(np.nansum(an[f["rows"]]))
            else:
                wk = wks[[int(x["prov"].iloc[0]) for x in wks].index(p)]
                sidx = [f["names"].index(n) for n in f["strata_names"]]
                sl = f["X"][:, sidx] @ f["coef"][sidx]
                an = W.heat_an(wk["humidex"].to_numpy(float), np.where(f["rows"], wk["deaths"].to_numpy(float), np.nan),
                               f["cb"], b, mh, sl, int(cfg["wu"]["weekly_lags"]))
                est = float(np.nansum(an[f["rows"]]))
            tot_es += est
            tr = truth.get((str(p), "summer", "heat"))
            if tr is not None:
                out.append({"scenario": scenario, "rep": rep, "method": design, "prov": str(p), "period": "summer",
                            "component": "heat", "est": est, "lo": np.nan, "hi": np.nan, "truth": float(tr)})
        tr = truth.get(("ES", "summer", "heat"))
        out.append({"scenario": scenario, "rep": rep, "method": design, "prov": "ES", "period": "summer",
                    "component": "heat", "est": tot_es, "lo": np.nan, "hi": np.nan, "truth": float(tr)})
        a, b_ = ("CH_2d+", "DH_2d+") if design == "wu_daily" else ("CCH_3", "CDH_3")
        if a in st.index and b_ in st.index and np.isfinite(st.loc[a, "est"]) and np.isfinite(st.loc[b_, "est"]):
            d = st.loc[a, "est"] - st.loc[b_, "est"]
            se = math.sqrt(st.loc[a, "se"] ** 2 + st.loc[b_, "se"] ** 2)
            out.append({"scenario": scenario, "rep": rep, "method": design, "prov": "ES", "period": "summer",
                        "component": "CH_vs_DH_logratio", "est": float(d), "lo": float(d - 1.96 * se), "hi": float(d + 1.96 * se),
                        "truth": 0.0})
    return out


def run_task(cfg, task: dict) -> None:
    methods = list(cfg.get_path("validation.sim.methods", ["dlnm", "gbm", "wu"]))
    rows = []
    for rep in task["reps"]:
        try:
            rows += run_rep(cfg, task["scenario"], rep, methods)
        except Exception as e:  # noqa: BLE001
            log.error("sim %s rep %d failed: %s", task["scenario"], rep, e)
        log.info("sim %s rep %d done", task["scenario"], rep)
    if rows:
        atomic_write_parquet(pd.DataFrame(rows), cfg.path("outputs") / "validation" / "_parts" /
                             f"sim_{task['scenario']}_{task['reps'][0]}.parquet")


def summarise(sim: pd.DataFrame) -> pd.DataFrame:
    """Bias, relative bias, RMSE, coverage (with Monte Carlo SEs) per scenario × method × component × level."""
    sim = sim.copy()
    sim["level"] = np.where(sim["prov"] == "ES", "national", "province")
    sim["err"] = sim["est"] - sim["truth"]
    sim["rel_err"] = sim["err"] / sim["truth"].abs().replace(0, np.nan)
    sim["covered"] = np.where(sim["lo"].notna(), (sim["lo"] <= sim["truth"]) & (sim["truth"] <= sim["hi"]), np.nan)
    sim["width_rel"] = (sim["hi"] - sim["lo"]) / sim["truth"].abs().replace(0, np.nan)
    sim["signif"] = np.where(sim["lo"].notna(), (sim["lo"] > 0) | (sim["hi"] < 0), np.nan)
    g = sim.groupby(["scenario", "method", "component", "period", "level"])
    out = g.agg(n=("err", "size"), truth_mean=("truth", "mean"), bias=("err", "mean"), rel_bias=("rel_err", "median"), rmse=("err", lambda e: float(np.sqrt(np.mean(e ** 2)))),
                mae_rel=("rel_err", lambda e: float(np.nanmean(np.abs(e)))), coverage=("covered", "mean"),
                width_rel=("width_rel", "median"), rejection_rate=("signif", "mean")).reset_index()
    out["coverage_mcse"] = np.sqrt(out["coverage"] * (1 - out["coverage"]) / out["n"].clip(lower=1))
    return out
