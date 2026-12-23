"""Is the mortality forecast worth acting on?

Starting from the forecast rows already produced (outputs/forecast/rows_{perfect,tigge}.parquet: one row per model,
province, origin and lead with the predictive distribution's event probabilities and the observed outcome), this
module asks the questions a health service asks before using a forecast:

  1. Can the probabilities be taken at face value?  Reliability diagrams and the Murphy decomposition of the
     Brier score (reliability, resolution, uncertainty), with a leave-one-year-out climatological reference.
  2. Does acting on them pay?  Relative economic value V(alpha) of the cost-loss model (Richardson 2000): for an
     action costing C that prevents a loss L on event days, alpha = C/L; V = 1 for a perfect forecast and 0 for
     climatology. Probabilistic forecasts act when p >= alpha; deterministic rules act when they fire.
     Also decision curves (net benefit, Vickers & Elkin 2006).
  3. Given a fixed number of alert days per season, which rule picks the days with the most deaths?  For budgets
     of k days per province and season, the k days with the highest score are compared by the OBSERVED excess
     deaths (deaths minus MoMo's expected deaths) and the model's heat-attributable deaths that fall on them.

Rules compared with the probabilistic models (clim, dlnm_fc, gbm_direct; deep models with observed weather):
  official   the plan's zone thresholds applied to the forecast zone maxima (province ensemble maxima downscaled
             to each zone with the training-years regression of outputs/zones/zone_downscale.parquet; without it,
             the province maximum against the unweighted mean of its zone thresholds). P = share of ensemble
             members in which zones holding at least half the residents exceed their threshold.
  prealert   the same with the zone pre-alert tier of outputs/zones/zone_tiers.parquet (when available).
Events: E3 (deaths above MoMo's 99% band) and E2op (excess above the training-years top quartile).
Outputs: outputs/forecast/decision_{scores,reliability,value,netbenefit,budget}.parquet
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .. import metrics as M
from .. import panel as PN
from .. import provinces as P
from ..utils import atomic_write_parquet, get_logger
from . import ecmwf

log = get_logger("forecast.decision")
EVENTS = ("e3", "e2op")
LEAD_GROUPS = {"1-3": (1, 3), "5-7": (5, 7), "10-15": (10, 15)}
ALPHAS = np.unique(np.r_[np.geomspace(0.005, 0.95, 60), 0.02, 0.05, 0.1, 0.2, 0.3, 0.5])
PBINS = np.array([0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 1.0001])


# ------------------------------------------------------------------------------------------------ verification
def murphy(y: np.ndarray, p: np.ndarray, bins=PBINS) -> dict:
    """Brier score and its decomposition BS = REL - RES + UNC (binned; the within-bin term is folded into REL)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    n = len(y)
    if n == 0:
        return {"n": 0}
    obar = y.mean()
    k = np.clip(np.digitize(p, bins) - 1, 0, len(bins) - 2)
    rel = res = 0.0
    for b in np.unique(k):
        m = k == b
        nk, pk, ok_ = m.sum(), p[m].mean(), y[m].mean()
        rel += nk * (pk - ok_) ** 2
        res += nk * (ok_ - obar) ** 2
    bs = float(np.mean((p - y) ** 2))
    return {"n": n, "base_rate": float(obar), "brier": bs, "rel": rel / n, "res": res / n, "unc": float(obar * (1 - obar))}


def reliability_table(y, p, bins=PBINS) -> pd.DataFrame:
    y, p = np.asarray(y, float), np.asarray(p, float)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    k = np.clip(np.digitize(p, bins) - 1, 0, len(bins) - 2)
    rows = []
    for b in range(len(bins) - 1):
        m = k == b
        if m.sum() == 0:
            continue
        n, e = int(m.sum()), int(y[m].sum())
        from scipy.stats import beta

        lo = beta.ppf(0.025, e, n - e + 1) if e > 0 else 0.0
        hi = beta.ppf(0.975, e + 1, n - e) if e < n else 1.0
        rows.append({"bin_lo": bins[b], "bin_hi": min(bins[b + 1], 1.0), "n": n, "p_mean": float(p[m].mean()),
                     "obs_freq": e / n, "obs_lo": float(lo), "obs_hi": float(hi)})
    return pd.DataFrame(rows)


def value_curve(y, p, alphas=ALPHAS, deterministic: bool = False) -> pd.DataFrame:
    """Relative economic value. Expense per occasion in units of L: alpha*P(act) + P(event, no action).
    Climatology: min(alpha, s); perfect: alpha*s. Probabilistic: act when p >= alpha."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok].astype(bool), p[ok]
    s = y.mean()
    rows = []
    for a in alphas:
        act = p >= (0.5 if deterministic else a)
        H = (act & y).sum() / max(y.sum(), 1)
        F = (act & ~y).sum() / max((~y).sum(), 1)
        e_f = a * (H * s + F * (1 - s)) + s * (1 - H)
        e_c, e_p = min(a, s), a * s
        rows.append({"alpha": float(a), "value": float((e_c - e_f) / (e_c - e_p)) if e_c > e_p else np.nan,
                     "hit_rate": float(H), "false_alarm_rate": float(F), "alert_rate": float(act.mean()), "base_rate": float(s)})
    return pd.DataFrame(rows)


def net_benefit(y, p, thresholds=np.arange(0.02, 0.61, 0.02), deterministic: bool = False) -> pd.DataFrame:
    y, p = np.asarray(y, float), np.asarray(p, float)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok].astype(bool), p[ok]
    n = len(y)
    rows = []
    for t in thresholds:
        act = p >= (0.5 if deterministic else t)
        tp, fp = (act & y).sum() / n, (act & ~y).sum() / n
        rows.append({"pt": float(t), "net_benefit": float(tp - fp * t / (1 - t)),
                     "treat_all": float(y.mean() - (1 - y.mean()) * t / (1 - t))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ threshold rules
def _zone_inputs(cfg):
    od = Path(cfg.path("outputs")) / "zones"
    ds, zt = od / "zone_downscale.parquet", od / "zone_tiers.parquet"
    if ds.exists() and zt.exists():
        return pd.read_parquet(ds), pd.read_parquet(zt)
    return None, None


def rule_probabilities(cfg, source: str, rows: pd.DataFrame) -> pd.DataFrame:
    """P(rule fires) per (prov, origin, lead): fraction of ensemble members (tigge) or 0/1 (perfect)."""
    ds, zt = _zone_inputs(cfg)
    rules = ["official"] + (["prealert", "alert"] if zt is not None else [])
    keys = rows[["prov", "origin", "date", "lead"]].drop_duplicates()
    if source == "perfect":
        zd_f = Path(cfg.path("outputs")) / "zones" / "rule_daily.parquet"
        if zt is not None and zd_f.exists():
            rd = pd.read_parquet(zd_f)
            out = keys.merge(rd, on=["prov", "date"], how="left")
            for r in rules:
                out[f"p_rule_{r}"] = (out[f"share_{r}"] >= 0.5).astype(float).where(out[f"share_{r}"].notna())
            return out[["prov", "origin", "date", "lead"] + [f"p_rule_{r}" for r in rules]]
        pan = PN.load(cfg, "all", columns=["prov", "date", "tmax"])
        thr = _province_thresholds(cfg)
        out = keys.merge(pan, on=["prov", "date"], how="left")
        out["p_rule_official"] = (out["tmax"] >= out["prov"].map(thr)).astype(float).where(out["prov"].map(thr).notna())
        return out[["prov", "origin", "date", "lead", "p_rule_official"]]
    ens = ecmwf.load_ensemble(cfg, "tigge")
    if not len(ens):
        return keys
    pan = PN.load(cfg, "all")
    obs = pan[pan["use"] | pan["deaths"].isna()][["prov", "date"] + [v for v in ecmwf.VARS if v in pan]].drop_duplicates(["prov", "date"])
    ens = ecmwf.bias_correct(ens, obs, cfg["forecast"]["bias_correction"])
    ens = ens[["prov", "origin", "date", "lead", "member", "tmax"]]
    ens["origin"] = pd.to_datetime(ens["origin"])
    out = []
    if zt is not None and ds is not None:
        z = zt.merge(ds[["zone_code", "a", "b"]], on="zone_code", how="inner")
        for p, e in ens.groupby("prov"):
            zz = z[z["prov"] == p]
            if not len(zz):
                continue
            Tz = zz["a"].to_numpy()[None, :] + zz["b"].to_numpy()[None, :] * e["tmax"].to_numpy(float)[:, None]
            w = zz["pop"].to_numpy(float)
            res = e[["prov", "origin", "date", "lead", "member"]].copy()
            for r in rules:
                c = zz[r].to_numpy(float)
                valid = np.isfinite(c)
                share = ((Tz[:, valid] >= c[valid]) * w[valid]).sum(1) / max(w[valid].sum(), 1e-9)
                res[f"f_{r}"] = (share >= 0.5).astype(float) if valid.any() else np.nan
            out.append(res)
    else:
        thr = _province_thresholds(cfg)
        res = ens[["prov", "origin", "date", "lead", "member"]].copy()
        res["f_official"] = (ens["tmax"] >= ens["prov"].map(thr)).astype(float).where(ens["prov"].map(thr).notna())
        out.append(res)
    f = pd.concat(out, ignore_index=True)
    agg = f.groupby(["prov", "origin", "date", "lead"])[[c for c in f.columns if c.startswith("f_")]].mean()
    agg.columns = [c.replace("f_", "p_rule_") for c in agg.columns]
    return keys.merge(agg.reset_index(), on=["prov", "origin", "date", "lead"], how="left")


def _province_thresholds(cfg) -> dict:
    from ..epi import health_system as HS

    t = HS.load_threshold_zones(cfg)
    return {} if t is None else t.groupby("prov")["threshold_tmax_c"].mean().to_dict()


# ------------------------------------------------------------------------------------------------ main
def _lead_group(lead: int) -> str | None:
    for k, (a, b) in LEAD_GROUPS.items():
        if a <= lead <= b:
            return k
    return None


def _clim_ref(g: pd.DataFrame, e: str) -> np.ndarray:
    """Leave-one-test-year-out event rate of the province (no information from the year being forecast)."""
    ev = g[f"event_{e}"].astype(float)
    ref = np.full(len(g), np.nan)
    for p, gp in g.groupby("prov"):
        for y in gp["test_year"].unique():
            m = (g["prov"] == p) & (g["test_year"] == y)
            other = (g["prov"] == p) & (g["test_year"] != y)
            ref[m.to_numpy()] = ev[other].mean() if other.any() else np.nan
    return ref


SOURCES = ("perfect", "tigge", "tigge_lag60")    # tigge_lag60: final-data test (heatmort extend --part decision-vintage)


def assemble(cfg, source: str) -> pd.DataFrame | None:
    """All forecast rows of one source plus the threshold rules as pseudo-models, with lead groups."""
    f = Path(cfg.path("outputs")) / "forecast" / f"rows_{source}.parquet"
    if not f.exists():
        return None
    rows = pd.read_parquet(f)
    if source == "perfect":
        from .pipeline import attach_deep

        rows = attach_deep(cfg, rows)
    rows["origin"] = pd.to_datetime(rows["origin"])
    rp = rule_probabilities(cfg, source.split("_")[0], rows[rows["model"] == "clim"])
    rule_cols = [c for c in rp.columns if c.startswith("p_rule_")]
    base = rows[rows["model"] == "clim"].merge(rp, on=["prov", "origin", "date", "lead"], how="left")
    frames = [rows]
    for rc in rule_cols:
        r = base.copy()
        r["model"] = rc.replace("p_", "")
        for e in EVENTS:
            r[f"p_{e}"] = r[rc]
        frames.append(r)
    allr = pd.concat(frames, ignore_index=True)
    allr["lead_group"] = allr["lead"].map(_lead_group)
    return allr[allr["lead_group"].notna()]


def run(cfg) -> dict[str, pd.DataFrame]:
    fdir = Path(cfg.path("outputs")) / "forecast"
    basque = set(int(p) for p in cfg["basque"]["provinces"])
    budgets = list(cfg.get_path("decision.budgets", [3, 5, 10, 20]))
    budget_lead = int(cfg.get_path("decision.budget_lead", 3))
    S, R, V, NB, B = [], [], [], [], []
    for source in SOURCES:
        allr = assemble(cfg, source)
        if allr is None:
            continue
        for e in EVENTS:
            if f"event_{e}" not in allr:
                continue
            ref_rows = allr[(allr["model"] == "clim")].copy()
            ref_rows["p_ref"] = _clim_ref(ref_rows, e)
            ref = ref_rows.set_index(["prov", "date", "lead"])["p_ref"]
            for (model, lg), g in allr.groupby(["model", "lead_group"]):
                g = g[g[f"p_{e}"].notna() & g[f"event_{e}"].notna()]
                if len(g) < 100 or g[f"event_{e}"].nunique() < 2:
                    continue
                det = model.startswith("rule_") and source == "perfect"
                for unit, gg in (("Spain", g), ("Basque Country", g[g["prov"].isin(basque)])):
                    if len(gg) < 50 or gg[f"event_{e}"].nunique() < 2:
                        continue
                    y, p = gg[f"event_{e}"].astype(float).to_numpy(), gg[f"p_{e}"].to_numpy(float)
                    pr = ref.reindex(pd.MultiIndex.from_frame(gg[["prov", "date", "lead"]])).to_numpy()
                    mu = murphy(y, p)
                    ok = np.isfinite(pr)
                    bs_ref = float(np.mean((pr[ok] - y[ok]) ** 2)) if ok.any() else np.nan
                    a = M.auc_delong(y.astype(bool), p) if len(np.unique(p)) > 1 else {"auc": 0.5, "lo": np.nan, "hi": np.nan}
                    tag = {"source": source, "model": model, "lead_group": lg, "event": e, "unit": unit}
                    S.append({**tag, **mu, "bss_clim": 1 - mu["brier"] / bs_ref if bs_ref and np.isfinite(bs_ref) else np.nan,
                              "auc": a["auc"], "auc_lo": a.get("lo"), "auc_hi": a.get("hi")})
                    R.append(reliability_table(y, p).assign(**tag))
                    V.append(value_curve(y, p, deterministic=det).assign(**tag))
                    NB.append(net_benefit(y, p, deterministic=det).assign(**tag))
        # budget-matched selection at one lead
        bl = allr[(allr["lead"] == budget_lead)].copy()
        bl["season"] = bl["date"].dt.year
        bl["excess"] = bl["y"] - bl["base"]
        bl["score"] = bl["p_e2op"]
        dl = bl[bl["model"] == "dlnm_fc"]
        if len(dl):
            # also rank by the DLNM forecaster's predicted excess ratio (mu / MoMo expected)
            r2 = dl.copy()
            r2["model"] = "dlnm_fc_ratio"
            r2["score"] = r2["mu"] / r2["base"]
            bl = pd.concat([bl, r2], ignore_index=True)
        off = bl[bl["model"] == "rule_official"]
        k_off = (off["score"] >= 0.5).groupby([off["prov"], off["season"]]).sum().to_dict() if len(off) else {}
        for (model, p, season), g in bl.groupby(["model", "prov", "season"]):
            g = g.dropna(subset=["score", "excess"]).sort_values("score", ascending=False)
            if len(g) < 10:
                continue
            ko = int(k_off.get((p, season), 0))
            for k in budgets + (["official_matched"] if ko > 0 else []):
                if k == "official_matched":
                    top = g[g["score"] >= 0.5] if model.startswith("rule_") else g.head(ko)
                    B.append({"source": source, "model": model, "prov": p, "season": int(season), "budget": "official_matched",
                              "k": ko, "k_selected": len(top), "lead": budget_lead, "n_days": len(g), "excess_selected": float(top["excess"].sum()),
                              "excess_best_possible": float(g.sort_values("excess", ascending=False).head(ko)["excess"].sum()),
                              "heat_an_selected": float(top["an_heat_obs"].sum()),
                              "events_e3_selected": int(top["event_e3"].fillna(False).sum()) if "event_e3" in top else np.nan})
                    continue
                top = g.head(k)
                B.append({"source": source, "model": model, "prov": p, "season": int(season), "budget": str(k), "k": k, "k_selected": min(k, len(g)), "lead": budget_lead,
                          "n_days": len(g), "excess_selected": float(top["excess"].sum()),
                          "excess_best_possible": float(g.sort_values("excess", ascending=False).head(k)["excess"].sum()),
                          "heat_an_selected": float(top["an_heat_obs"].sum()),
                          "events_e3_selected": int(top["event_e3"].fillna(False).sum()) if "event_e3" in top else np.nan})
    out = {"decision_scores": pd.DataFrame(S), "decision_reliability": pd.concat(R, ignore_index=True) if R else pd.DataFrame(),
           "decision_value": pd.concat(V, ignore_index=True) if V else pd.DataFrame(),
           "decision_netbenefit": pd.concat(NB, ignore_index=True) if NB else pd.DataFrame(),
           "decision_budget": pd.DataFrame(B)}
    if len(out["decision_budget"]):
        out["decision_budget"]["province"] = out["decision_budget"]["prov"].map(P.name)
    for k, v in out.items():
        atomic_write_parquet(v, fdir / f"{k}.parquet")
    log.info("decision analysis: %d score rows, %d budget rows", len(out["decision_scores"]), len(out["decision_budget"]))
    return out
