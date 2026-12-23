"""Risk indicators from the two-stage DLNM, for provinces, autonomous communities, sexes and age groups.

Per province × subgroup (from the BLUP of the overall cumulative lag 0–21 curve):
  RR_heat  = RR at the province's P99 of daily mean temperature vs the MMT (95% CI, delta method)
  RR_cold  = RR at P1 vs the MMT; RR_xheat / RR_xcold at P97.5 / P2.5
  MMT (°C) and its percentile; heat/cold attributable fractions and numbers (Monte Carlo CIs) and the rate of
  attributable deaths per 100,000 residents and year.
Stage-1 (province-only, not shrunk) log RRs with their variances are kept for the effect-modification
meta-regression (heatmort.epi.modifiers).
Per autonomous community: attributable deaths are draw-wise sums of the provinces (outputs/dlnm/totals_ccaa_*);
the exposure–response curve is the population-weighted average of the member provinces' curves on the
temperature-percentile scale (each province's own climate), with Monte Carlo CIs.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .. import panel as PN
from .. import provinces as P
from ..models import splines
from ..utils import get_logger

log = get_logger("epi.risk")
PCT_GRID = np.arange(1, 100)


def engine_dir(cfg) -> tuple[Path, str]:
    """The DLNM outputs used here are the Python mirror's: its BLUP coefficients belong to heatmort's spline basis.
    The R reference (dlnm/mixmeta) spans the same space but R's QR parametrises ns() differently (an orthogonal
    rotation), so R coefficients must never be combined with the Python basis. Curves, MMTs and attributable
    numbers of the two engines agree (tests/test_dlnm_meta.py); dlnm.always_python (default true) guarantees the
    Python outputs exist when R ran."""
    d = cfg.path("outputs") / "dlnm"
    return d, "python"


def load_blup(cfg, engine: str | None = None) -> pd.DataFrame | None:
    d, _ = engine_dir(cfg)
    f = d / "blup_python.parquet"
    if not f.exists():
        if (d / "blup_r.parquet").exists():
            raise FileNotFoundError("outputs/dlnm/blup_python.parquet is missing (only the R engine ran): the epidemiological "
                                    "layer and the projections need the Python mirror's coefficients — rerun the DLNM with "
                                    "dlnm.always_python=true (default)")
        return None
    b = pd.read_parquet(f)
    for c in ("blup", "blup_vcov", "red_coef", "red_vcov", "knots", "boundary", "pcts", "blup_loading", "vcov_beta"):
        if c in b:
            b[c] = b[c].map(lambda v: None if v is None else np.asarray(v, float))
    b["prov"] = b["prov"].astype(int)
    return b


# ------------------------------------------------------------------ joint draws across provinces
def _has_loading(row) -> bool:
    v = row.get("blup_loading") if hasattr(row, "get") else None
    return v is not None and np.size(v) > 0 and np.isfinite(np.asarray(v, float)).all()


def common_z(rows: pd.DataFrame, n_sim: int, seed: int) -> np.ndarray | None:
    """Draws of the pooled meta-regression coefficients, shared by every province of one subgroup (None if the
    BLUP table has no loadings or was fitted with dlnm.joint_draws=false: then draws stay independent)."""
    if not len(rows) or "vcov_beta" not in rows or not all(_has_loading(r) for _, r in rows.iterrows()):
        return None
    vb = np.asarray(rows.iloc[0]["vcov_beta"], float)
    p = int(round(np.sqrt(vb.size)))
    return np.random.default_rng(seed).multivariate_normal(np.zeros(p), vb.reshape(p, p), size=n_sim, method="svd")


def joint_row_draws(row, n_sim: int, rng, Z: np.ndarray | None = None) -> np.ndarray:
    """Coefficient draws for one BLUP row: blup + A z + e with z common to all provinces (Z) and
    e ~ N(0, Vblup - A Vbeta A'), as in heatmort.models.dlnm.joint_draws; independent N(blup, Vblup) without Z."""
    b = np.asarray(row["blup"], float)
    k = len(b)
    V = np.asarray(row["blup_vcov"], float).reshape(k, k)
    if Z is None or not _has_loading(row):
        return rng.multivariate_normal(b, V, size=n_sim, method="svd")
    p = Z.shape[1]
    A = np.asarray(row["blup_loading"], float).reshape(k, p)
    Vb = np.asarray(row["vcov_beta"], float).reshape(p, p)
    C = V - A @ Vb @ A.T
    C = 0.5 * (C + C.T)
    w, v = np.linalg.eigh(C)
    C = (v * np.clip(w, 0, None)) @ v.T
    return b[None, :] + Z @ A.T + rng.multivariate_normal(np.zeros(k), C, size=len(Z), method="svd")


def draw_mmt(row, draws: np.ndarray, mmt_range=(1, 99)) -> tuple[np.ndarray, np.ndarray]:
    """Per-draw MMT (minimum within the P1-P99 range of the province) and the per-draw centring constant."""
    pc = np.asarray(row["pcts"], float)
    ns = basis(row)
    grid = np.linspace(pc[int(mmt_range[0])], pc[int(mmt_range[1])], 400)
    mj = grid[np.argmin(ns(grid) @ draws.T, axis=0)]
    return mj, np.einsum("ij,ij->i", ns(mj), draws)


def basis(row) -> splines.NS:
    return splines.NS(np.asarray(row["knots"], float), tuple(np.asarray(row["boundary"], float)), intercept=False)


def log_rr(row, x, coef=None, cen: float | None = None) -> np.ndarray:
    """log RR at temperature(s) x vs ``cen`` (default the MMT) for a BLUP row (or another coefficient vector)."""
    ns = basis(row)
    b = np.asarray(row["blup"] if coef is None else coef, float)
    c = float(row["mmt"]) if cen is None else cen
    return (ns(np.atleast_1d(np.asarray(x, float))) - ns(np.array([c]))) @ b


def lrr_with_se(row, x: float, coef_key: str = "blup", vcov_key: str = "blup_vcov", cen: float | None = None):
    ns = basis(row)
    c = float(row["mmt"]) if cen is None else cen
    d = (ns(np.array([x])) - ns(np.array([c])))[0]
    b = np.asarray(row[coef_key], float)
    k = len(b)
    V = np.asarray(row[vcov_key], float).reshape(k, k)
    return float(d @ b), float(np.sqrt(max(d @ V @ d, 0.0)))


def mean_population(cfg, subgroup: str = "all") -> pd.Series:
    p = PN.load(cfg, subgroup, columns=["prov", "pop", "use"])
    return p[p["use"]].groupby("prov")["pop"].mean()


def indicators(cfg) -> pd.DataFrame | None:
    """Province × subgroup risk indicators (RRs with CIs, MMT, AF/AN, rate per 100k) + stage-1 log RRs."""
    b = load_blup(cfg)
    if b is None:
        return None
    d, eng = engine_dir(cfg)
    tf = d / f"totals_{eng}.parquet"
    tot = pd.read_parquet(tf) if tf.exists() else None
    rows = []
    for _, r in b.iterrows():
        pc = np.asarray(r["pcts"], float)
        rec = {"prov": int(r["prov"]), "subgroup": r["subgroup"], "mmt": float(r["mmt"]), "mmt_pct": float(r.get("mmt_pct", np.nan)),
               "t_p1": pc[1], "t_p99": pc[99]}
        for name, p in (("heat", 99), ("cold", 1), ("xheat", 97.5), ("xcold", 2.5)):
            x = float(np.interp(p, np.arange(101), pc))
            lr, se = lrr_with_se(r, x)
            rec.update({f"rr_{name}": np.exp(lr), f"rr_{name}_lo": np.exp(lr - 1.96 * se), f"rr_{name}_hi": np.exp(lr + 1.96 * se)})
            if name in ("heat", "cold") and "red_coef" in r and r["red_coef"] is not None and len(np.atleast_1d(r["red_coef"])):
                # stage-1 (unshrunk) estimate for the meta-regression of effect modifiers
                lr1, se1 = lrr_with_se(r, x, "red_coef", "red_vcov", cen=float(r["mmt"]))     # common reference: the MMT
                rec.update({f"lrr1_{name}": lr1, f"se1_{name}": se1})
        rows.append(rec)
    out = pd.DataFrame(rows)
    if tot is not None:
        t = tot[(tot["period"] == "all") & tot["component"].isin(["heat", "cold"]) & (tot["prov"] != "ES")].copy()
        t["prov"] = t["prov"].astype(int)
        piv = t.pivot_table(index=["prov", "subgroup"], columns="component", values=["an", "an_lo", "an_hi", "af", "af_lo", "af_hi"])
        piv.columns = [f"{a}_{c}" for a, c in piv.columns]
        out = out.merge(piv.reset_index(), on=["prov", "subgroup"], how="left")
        years = _years_used(cfg)
        for sg, g in out.groupby("subgroup"):
            try:
                pop = mean_population(cfg, sg)
            except Exception:  # noqa: BLE001
                continue
            m = out["subgroup"] == sg
            for comp in ("heat", "cold"):
                if f"an_{comp}" in out:
                    out.loc[m, f"rate100k_{comp}"] = out.loc[m, f"an_{comp}"] / out.loc[m, "prov"].map(pop) / years * 1e5
    out["ccaa"] = out["prov"].map(P.ccaa_map())
    out["province"] = out["prov"].map(P.name)
    return out


def _years_used(cfg) -> float:
    p = PN.load(cfg, "all", columns=["prov", "date", "use"])
    n = p[p["use"]].groupby("prov")["date"].nunique()
    return float(n.median() / 365.25) if len(n) else 1.0


def ccaa_curves(cfg, subgroups: list[str] | None = None, n_sim: int = 300, seed: int = 1) -> pd.DataFrame | None:
    """Population-weighted average province curve per autonomous community on the percentile scale, with MC CIs;
    returns one row per (ccaa, subgroup, percentile) plus summary rows (pct = -1 for MMT percentile)."""
    b = load_blup(cfg)
    if b is None:
        return None
    rng = np.random.default_rng(seed)
    cmap = P.ccaa_map()
    b["ccaa"] = b["prov"].map(cmap)
    out = []
    for si, (sg, gs) in enumerate(b.groupby("subgroup")):
        if subgroups and sg not in subgroups:
            continue
        Z = common_z(gs, n_sim, seed + 7 * si + 1)
        try:
            pop = mean_population(cfg, sg)
        except Exception:  # noqa: BLE001
            pop = pd.Series(1.0, index=gs["prov"])
        for cc, g in gs.groupby("ccaa"):
            w = g["prov"].map(pop).fillna(0).to_numpy(float)
            if w.sum() <= 0:
                w = np.ones(len(g))
            w = w / w.sum()
            pts, sims = [], []
            for (_, r), wi in zip(g.iterrows(), w):
                pc = np.asarray(r["pcts"], float)
                x = np.interp(PCT_GRID, np.arange(101), pc)
                ns = basis(r)
                B = ns(x)
                draws = joint_row_draws(r, n_sim, rng, Z)
                lp = B @ r["blup"]
                lps = B @ draws.T                       # (99, n_sim)
                pts.append(wi * lp)
                sims.append(wi * lps)
            lp = np.sum(pts, axis=0)
            ls = np.sum(sims, axis=0)
            i0 = int(np.argmin(lp))
            lp_c, ls_c = lp - lp[i0], ls - ls[i0][None, :]
            out.append(pd.DataFrame({"ccaa": cc, "subgroup": sg, "pct": PCT_GRID, "rr": np.exp(lp_c),
                                     "rr_lo": np.exp(np.quantile(ls_c, 0.025, axis=1)), "rr_hi": np.exp(np.quantile(ls_c, 0.975, axis=1)),
                                     "mmt_pct": float(PCT_GRID[i0]), "n_prov": len(g)}))
    return pd.concat(out, ignore_index=True) if out else None


def ccaa_indicators(cfg, curves: pd.DataFrame | None = None) -> pd.DataFrame | None:
    """Autonomous-community indicators: pooled-curve RR at P99/P1, MMT percentile, AF/AN with CIs, rate per 100k."""
    cur = ccaa_curves(cfg, n_sim=int(cfg.get_path("epi.curve_n_sim", 300))) if curves is None else curves
    if cur is None:
        return None
    s = []
    for (cc, sg), g in cur.groupby(["ccaa", "subgroup"]):
        r99, r1 = g[g["pct"] == 99].iloc[0], g[g["pct"] == 1].iloc[0]
        s.append({"ccaa": cc, "subgroup": sg, "mmt_pct": float(g["mmt_pct"].iloc[0]), "n_prov": int(g["n_prov"].iloc[0]),
                  "rr_heat": r99["rr"], "rr_heat_lo": r99["rr_lo"], "rr_heat_hi": r99["rr_hi"],
                  "rr_cold": r1["rr"], "rr_cold_lo": r1["rr_lo"], "rr_cold_hi": r1["rr_hi"]})
    out = pd.DataFrame(s)
    d, _ = engine_dir(cfg)
    f = d / "totals_ccaa_python.parquet"
    if f.exists():
        t = pd.read_parquet(f)
        t = t[(t["period"] == "all") & t["component"].isin(["heat", "cold"])]
        piv = t.pivot_table(index=["ccaa", "subgroup"], columns="component", values=["an", "an_lo", "an_hi", "af", "af_lo", "af_hi"])
        piv.columns = [f"{a}_{c}" for a, c in piv.columns]
        out = out.merge(piv.reset_index(), on=["ccaa", "subgroup"], how="left")
        years = _years_used(cfg)
        cmap = P.ccaa_map()
        for sg in out["subgroup"].unique():
            try:
                pop = mean_population(cfg, sg)
            except Exception:  # noqa: BLE001
                continue
            pcc = pop.groupby(pop.index.map(cmap)).sum()
            m = out["subgroup"] == sg
            for comp in ("heat", "cold"):
                if f"an_{comp}" in out:
                    out.loc[m, f"rate100k_{comp}"] = out.loc[m, f"an_{comp}"] / out.loc[m, "ccaa"].map(pcc) / years * 1e5
    out["ccaa_name"] = out["ccaa"].map(P.CCAA_NAMES)
    return out
