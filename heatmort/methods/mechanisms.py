"""Why tree ensembles under-estimate heat-attributable deaths: learned vs true exposure-response.

On semi-synthetic data with a KNOWN truth (real exposures, calendar and population; deaths drawn from the fitted
province curves, scenario dlnm_truth of heatmort.validation.simulate), every replicate fits
  - the two-stage DLNM (BLUP curves), and
  - LightGBM and monotone LightGBM, whose "learned curve" is the mean prediction with the temperature of every
    day and lag held at a constant value (the counterfactual used for their attribution), relative to its minimum.
Per province and temperature percentile the module stores the true, DLNM and tree log relative risks and the
number of days at or above that percentile, so the shrinkage of the tree curve at the hot end can be related to
how few days the trees have there.

It then decomposes the error of the heat burden (forward perspective, the same formula for every curve):
  curve_true  + mmt_true   = the truth
  curve_tree  + mmt_tree   = what the tree implies
  curve_tree  + mmt_true   -> error due to the curve's shape
  curve_true  + mmt_tree   -> error due to the optimum's location
and keeps the trees' own (backward, counterfactual) estimate for reference.
Outputs: outputs/methods/_parts -> outputs/methods/tree_curves.parquet, tree_decomposition.parquet
"""
from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from ..models import dlnm as D
from ..models import ml_runner as MR
from ..synthetic import true_log_rr
from ..utils import atomic_write_parquet, get_logger
from ..validation import simulate as S

log = get_logger("methods.mechanisms")
PCTS = np.r_[np.arange(1, 96, 2), np.arange(96, 99.6, 0.5)]


def mdir(cfg) -> Path:
    d = Path(cfg.path("outputs")) / "methods"
    (d / "_parts").mkdir(parents=True, exist_ok=True)
    return d


class _Data(MR.Data):
    def __init__(self, cfg, frames):
        from .. import features as FE

        self.cfg, self.frames = cfg, frames
        self.spec = FE.FeatureSpec.from_cfg(cfg)


def true_curve(x: np.ndarray, mmt: float, curve, L: int) -> np.ndarray:
    heat = 0.050 + 0.01 * (mmt < 20)
    const = np.repeat(np.asarray(x, float)[:, None], L + 1, axis=1)
    h, c, _ = true_log_rr(const, mmt, heat=heat, shape="dlnm", curve=curve)
    return np.nan_to_num(h + c)


def forward_heat(x, fwd, f, cen) -> float:
    """Sum over days warmer than cen of (1 - exp(-(f(x) - f(cen)))) * mean future deaths."""
    lr = f(x) - f(np.array([cen]))[0]
    m = (x > cen) & np.isfinite(fwd)
    return float(np.sum((1 - np.exp(-lr[m])) * fwd[m]))


def run_rep(cfg, rep: int, models=("gbm", "gbm_monotone")) -> tuple[pd.DataFrame, pd.DataFrame]:
    df0, pop, mmt, lvl, curves = S._base_panel(cfg)
    seed = (int(cfg.get("seed", 1)) * 13 + zlib.crc32(b"mech") % 997 + 101 * rep) % (2 ** 31)
    df, tot = S.simulate_panel(cfg, df0, pop, mmt, lvl, "dlnm_truth", seed, curves=curves)
    L = int(cfg["dlnm"]["lag_max"])
    spec = D.Spec.from_cfg(cfg)
    res = D.two_stage(df, spec, list(cfg["dlnm"]["meta_predictors"]), np.random.default_rng(seed), n_sim=50, with_periods=False)
    blup = res["blup"].set_index("prov")
    frames = D.province_frames(df)
    data = _Data(cfg, frames)
    F, G, refs = data.build()
    use = G["use"].to_numpy(bool) & G["deaths"].notna().to_numpy()
    learned = {}
    for model in models:
        Fm = MR._transform(model, F, refs, cfg)
        m = MR.fit_model(cfg, model, Fm, G, use)
        att = MR.attribution(cfg, model, m, data, refs, boot=0, curve_step=2)
        learned[model] = (att["curves"], att["totals"], att["mmt"].set_index("prov")["mmt"])
    crows, drows = [], []
    for p, g in frames.items():
        if p not in blup.index:
            continue
        x = g["tmean"].to_numpy(float)
        u = g["use"].to_numpy(bool)
        xs = x[u & np.isfinite(x)]
        grid = np.percentile(xs, PCTS)
        mt = float(mmt.get(p, np.nanpercentile(xs, 60)))
        cur = curves.get(p)
        ft = lambda v: true_curve(v, mt, cur, L)                                     # noqa: E731
        tgrid = np.linspace(xs.min(), xs.max(), 400)
        t_true = ft(tgrid)
        mmt_true = float(tgrid[np.argmin(t_true)])
        lr_true = ft(grid) - t_true.min()
        r = blup.loc[p]
        s1 = [s for s in res["stage1"] if s.prov == p][0]
        lr_dl = D.curve(s1, np.asarray(r["blup"], float), spec, cen=float(r["mmt"]), grid=grid)[1]
        rec = pd.DataFrame({"rep": rep, "prov": p, "pct": PCTS, "temp": grid, "lr_true": lr_true, "lr_dlnm": lr_dl,
                            "days_above": [(xs >= v).sum() for v in grid]})
        y = np.where(u, g["deaths"].to_numpy(float), np.nan)
        fwd = D.forward_mean(y, L)
        tt_p = tot[tot["prov"] == p].merge(g.loc[u, ["date"]], on="date")
        truth = float(tt_p["an_heat_true_fwd"].sum())
        d = {"rep": rep, "prov": p, "truth_fwd": truth, "truth_back": float(tt_p["an_heat_true"].sum()), "mmt_true": mmt_true,
             "true_true": forward_heat(x[u], fwd[u], ft, mmt_true),
             "dlnm": forward_heat(x[u], fwd[u], lambda v: D.curve(s1, np.asarray(r["blup"], float), spec, cen=float(r["mmt"]), grid=v)[1],
                                  float(r["mmt"])), "mmt_dlnm": float(r["mmt"])}
        for model, (cv, tt, mm) in learned.items():
            c = cv[cv["prov"] == p].sort_values("temp")
            if not len(c):
                continue
            tl, ll = c["temp"].to_numpy(float), np.log(c["rr"].to_numpy(float))
            fg = lambda v, tl=tl, ll=ll: np.interp(v, tl, ll)                         # noqa: E731
            rec[f"lr_{model}"] = fg(grid) - ll.min()
            mg = float(mm.get(p, np.nan))
            d.update({f"mmt_{model}": mg,
                      f"{model}_curve_own": forward_heat(x[u], fwd[u], fg, mg),
                      f"{model}_curve_truemmt": forward_heat(x[u], fwd[u], fg, mmt_true),
                      f"true_curve_{model}mmt": forward_heat(x[u], fwd[u], ft, mg),
                      f"{model}_backward": float(tt[(tt["prov"] == str(p)) & (tt["period"] == "all") & (tt["component"] == "heat")]["an"].sum())})
        crows.append(rec)
        drows.append(d)
    return pd.concat(crows, ignore_index=True), pd.DataFrame(drows)


def run_task(cfg, reps: list[int]) -> None:
    C, Dd = [], []
    for rep in reps:
        try:
            c, d = run_rep(cfg, rep)
            C.append(c)
            Dd.append(d)
        except Exception as e:  # noqa: BLE001
            log.error("mechanism rep %d failed: %s", rep, e)
    if C:
        atomic_write_parquet(pd.concat(C, ignore_index=True), mdir(cfg) / "_parts" / f"treecurves_{reps[0]}.parquet")
        atomic_write_parquet(pd.concat(Dd, ignore_index=True), mdir(cfg) / "_parts" / f"treedecomp_{reps[0]}.parquet")


def consolidate(cfg) -> dict[str, pd.DataFrame]:
    out = {}
    for stem, name in (("treecurves", "tree_curves"), ("treedecomp", "tree_decomposition")):
        files = sorted((mdir(cfg) / "_parts").glob(f"{stem}_*.parquet"))
        if files:
            d = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
            dest = mdir(cfg) / f"{name}.parquet"
            if dest.exists():
                old = pd.read_parquet(dest)
                d = pd.concat([old[~old["rep"].isin(d["rep"].unique())], d], ignore_index=True)
            atomic_write_parquet(d, dest)
            for f in files:
                f.unlink()
            out[name] = d
    return out
