"""What the negative control implies, and whether unfinished simulation replicates are
missing at random.

negative_control_burden: the negative control adds FUTURE temperature (mean of days t+1..t+7) to each province's
  stage-1 model. Future temperature cannot cause today's deaths, so any 'burden' it carries measures residual seasonal
  confounding. Per province we compute the deaths 'attributable' to future temperature above its median (placebo
  heat) and below it (placebo cold), with 1,000 draws from each province's coefficients, and sum them. The companion
  part ``negctl-burden`` re-estimates the real heat and cold burden with future temperature in the model.

    heatmort extend --part negctl-placebo   -> outputs/validation/negative_control_burden.parquet

sim_missingness: some replicates of the simulation stop with an error (their messages are in slurms/logs/50_validation_sim_*);
  this part checks whether they differ from the finished ones, by re-generating the TRUE burden (no model fitting, which is what takes time) of every unfinished
  replicate and of an equal number of finished ones, and comparing the two groups scenario by scenario.

    heatmort extend --part sim-missingness  -> outputs/validation/sim_missingness.parquet
"""
from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from .. import panel as PN
from ..models import dlnm as D
from ..models import glm, splines
from ..utils import atomic_write_parquet, get_logger
from . import simulate as SIM
from .checks import future_mean

log = get_logger("validation.review")


def negative_control_burden(cfg, n_draw: int = 1000) -> pd.DataFrame:
    spec = D.Spec.from_cfg(cfg)
    df = PN.load(cfg, "all")
    frames = D.province_frames(df)
    k = int(cfg.get_path("validation.negative_control_lead", 7))
    rng = np.random.default_rng(int(cfg.get("seed", 1)) + 44)
    rows, draws_h, draws_c = [], [], []
    for p, g in frames.items():
        x = g[spec.exposure].to_numpy(float)
        fut = future_mean(x, k)
        y = g["deaths"].to_numpy(float)
        rows_ = g["use"].to_numpy(bool) & np.isfinite(y) & np.isfinite(fut)
        if rows_.sum() < 200:
            continue
        cb = splines.dlnm_temperature_basis(x[rows_], spec.knots_pct, spec.L, spec.lag_nk)
        CB = cb(x)
        rows_ &= np.isfinite(CB).all(1)
        fb = splines.NS(np.percentile(fut[rows_], [33, 67]), (np.nanmin(fut[rows_]), np.nanmax(fut[rows_])))
        FB = fb(fut)
        B = D._baseline_attr(g, rows_, spec)
        X = np.column_stack([np.ones(len(g)), CB, FB, B])[rows_]
        keep = X.std(0) > 0
        keep[0] = True
        f = glm.fit_quasipoisson(X[:, keep], y[rows_], ridge=1e-8)
        coef = np.zeros(X.shape[1])
        coef[keep] = f.coef
        V = np.zeros((X.shape[1],) * 2)
        V[np.ix_(keep, keep)] = f.vcov
        idx = slice(1 + cb.ncol, 1 + cb.ncol + fb.df)
        b, Vb = coef[idx], V[idx, idx]
        fu, yy = fut[rows_], y[rows_]
        p50 = float(np.median(fu))
        dB = fb(fu) - fb(np.array([p50]))
        sims = rng.multivariate_normal(b, Vb, size=n_draw, method="svd")
        af = 1 - np.exp(-(dB @ b))
        afs = 1 - np.exp(-(dB @ sims.T))
        hot = fu > p50
        an_h, an_c = float((af * yy)[hot].sum()), float((af * yy)[~hot].sum())
        dh, dc = (afs[hot] * yy[hot, None]).sum(0), (afs[~hot] * yy[~hot, None]).sum(0)
        draws_h.append(dh)
        draws_c.append(dc)
        rows.append({"prov": str(p), "deaths": float(yy.sum()), "placebo_heat": an_h, "placebo_heat_lo": float(np.quantile(dh, 0.025)),
                     "placebo_heat_hi": float(np.quantile(dh, 0.975)), "placebo_cold": an_c,
                     "placebo_cold_lo": float(np.quantile(dc, 0.025)), "placebo_cold_hi": float(np.quantile(dc, 0.975))})
    t = pd.DataFrame(rows)
    th, tc = np.sum(draws_h, axis=0), np.sum(draws_c, axis=0)
    t = pd.concat([t, pd.DataFrame([{"prov": "ES", "deaths": t["deaths"].sum(), "placebo_heat": t["placebo_heat"].sum(),
                                      "placebo_heat_lo": float(np.quantile(th, 0.025)), "placebo_heat_hi": float(np.quantile(th, 0.975)),
                                      "placebo_cold": t["placebo_cold"].sum(), "placebo_cold_lo": float(np.quantile(tc, 0.025)),
                                      "placebo_cold_hi": float(np.quantile(tc, 0.975))}])], ignore_index=True)
    atomic_write_parquet(t, Path(cfg.path("outputs")) / "validation" / "negative_control_burden.parquet")
    es = t[t["prov"] == "ES"].iloc[0]
    log.info("negative control, Spain: placebo heat %.0f (%.0f to %.0f), placebo cold %.0f (%.0f to %.0f) deaths",
             es.placebo_heat, es.placebo_heat_lo, es.placebo_heat_hi, es.placebo_cold, es.placebo_cold_lo, es.placebo_cold_hi)
    return t


def sim_missingness(cfg, max_finished: int = 25) -> pd.DataFrame:
    from scipy import stats

    v = cfg["validation"]["sim"]
    n_rep = int(v["n_rep"])
    vdir = Path(cfg.path("outputs")) / "validation"
    # the parts are deleted once consolidated: read the consolidated file, or the parts of a run still in progress
    parts = [vdir / "sim_results.parquet"] if (vdir / "sim_results.parquet").exists() else sorted((vdir / "_parts").glob("sim_*.parquet"))
    if not parts:
        raise FileNotFoundError(f"no simulation results in {vdir}: run the validation-sim step first")
    done: dict = {}
    for f in parts:
        d = pd.read_parquet(f, columns=["scenario", "rep", "method"])
        d = d[d["method"] == "dlnm"]
        for (sc, r) in d[["scenario", "rep"]].drop_duplicates().itertuples(index=False):
            done.setdefault(sc, set()).add(int(r))
    scen = list(v["scenarios"]) + (["latent_epidemic"] if "latent_epidemic" not in v["scenarios"] else [])
    df0, pop, mmt, lvl, curves = SIM._base_panel(cfg)
    rng = np.random.default_rng(int(cfg.get("seed", 1)) + 45)
    rows = []
    for sc in scen:
        fin = sorted(done.get(sc, set()))
        miss = [r for r in range(n_rep) if r not in set(fin)]
        pick = list(rng.choice(fin, min(max_finished, len(fin)), replace=False)) if fin else []
        for rep, status in [(r, "unfinished") for r in miss] + [(int(r), "finished") for r in pick]:
            seed = int(cfg.get("seed", 1)) * 7 + zlib.crc32(sc.encode()) % 997 + 101 * rep
            df, tot = SIM.simulate_panel(cfg, df0, pop, mmt, lvl, sc, seed % (2 ** 31), curves=curves)
            ud = df.loc[df["use"], ["prov", "date"]]
            tr = SIM.truth_totals(tot, ud, "forw")
            rows.append({"scenario": sc, "rep": rep, "status": status, "n_finished": len(fin), "n_unfinished": len(miss),
                         "true_heat": float(tr[("ES", "all", "heat")]), "true_cold": float(tr[("ES", "all", "cold")]),
                         "deaths": float(df.loc[df["use"], "deaths"].sum())})
        log.info("sim missingness: %s, %d finished, %d unfinished", sc, len(fin), len(miss))
    t = pd.DataFrame(rows)
    tests = []
    for sc, g in t.groupby("scenario"):
        a, b = g[g["status"] == "finished"], g[g["status"] == "unfinished"]
        for c in ("true_heat", "true_cold", "deaths"):
            p_ = float(stats.mannwhitneyu(a[c], b[c]).pvalue) if len(a) > 2 and len(b) > 2 else np.nan
            tests.append({"scenario": sc, "quantity": c, "finished_mean": a[c].mean(), "unfinished_mean": b[c].mean(),
                          "rel_diff": b[c].mean() / a[c].mean() - 1 if len(a) and len(b) else np.nan, "mannwhitney_p": p_})
    out = Path(cfg.path("outputs")) / "validation"
    atomic_write_parquet(t, out / "sim_missingness.parquet")
    atomic_write_parquet(pd.DataFrame(tests), out / "sim_missingness_tests.parquet")
    return t
