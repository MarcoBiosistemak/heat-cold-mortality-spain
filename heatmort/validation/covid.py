"""COVID stress test: do pre-pandemic temperature–mortality models still "see" heat and cold in 2020–2022?

The main analyses exclude 2020–2022 (covid.mode = exclude) because COVID waves dominate mortality then. This
test uses those years as an out-of-distribution check instead:

1. Freeze. Fit the DLNM (province cross-basis coefficients shrunk by multivariate meta-analysis) and the GBM on
   the pre-pandemic years only (covid.stress.train_years; a test year <= 2019 uses the years before it, so
   2018 and 2019 are normal-year references). Per province, the frozen temperature term is split into
       z_heat(t) = log RR of the actual temperature history vs a history capped at the MMT from above,
       z_cold(t) = the same for temperatures below the MMT        (DLNM: z_heat + z_cold = total log RR).
2. Test year by test year, with a flexible baseline re-estimated on that year only (province intercepts +
   ns(time, covid.stress.df_time_per_year df/year) + day of week + holidays), fit
       y ~ baseline                                   (D0: no temperature)
       y ~ baseline + offset(z_heat + z_cold)         (D1: the frozen pre-pandemic term, no free parameter)
       y ~ baseline + b_heat z_heat + b_cold z_cold   (calibration slopes)
   b = 1: the association is unchanged; b < 1: attenuated (e.g. depletion of the frail by COVID, or COVID
   deaths diluting the outcome); b > 1: amplified. CIs use a cluster-robust (sandwich) variance with calendar
   weeks as clusters (all provinces), robust to residual autocorrelation and spatial correlation.
   frozen_gain = (D0 - D1) / D0 is the out-of-sample share of baseline deviance explained by the frozen term;
   O/E on the hottest and coldest 5% of days compares the baseline-only and frozen predictions.
3. Targets: allcause (MoMo deaths); allcause_adj (plus a spline of same-day COVID deaths, ISCIII); noncovid
   (all-cause minus COVID deaths by date of death). COVID deaths are recorded by province of residence and
   date of death; where they are not available the adjusted targets are skipped.
4. Summer attribution: heat-attributable deaths in June–September of every test year from the frozen DLNM
   (with Monte Carlo CIs), the recalibrated DLNM (b_heat × z_heat) and the frozen GBM, next to MoMo's own
   estimate — e.g. summer 2022, the hottest on record, which fell in the COVID window.
Outputs: outputs/validation/covid_stress.parquet (per model × target × year), covid_stress_pooled.parquet
(inverse-variance pooled slopes: pre / covid / post, with the covid − pre difference), covid_stress_summer.parquet
and covid_stress_summary.json.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .. import panel as PN
from ..models import dlnm as D
from ..models import meta, splines
from ..utils import atomic_write_parquet, get_logger, write_json

log = get_logger("covid_stress")
TARGETS = ("allcause", "allcause_adj", "noncovid")


def _stress(cfg) -> dict:
    s = dict(cfg.get_path("covid.stress", {}) or {})
    s.setdefault("train_years", [2015, 2016, 2017, 2018, 2019])
    s.setdefault("test_years", [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025])
    s.setdefault("targets", list(TARGETS))
    s.setdefault("df_time_per_year", 12)
    s.setdefault("models", ["dlnm", "gbm"])
    s.setdefault("n_sim", 500)
    s.setdefault("subgroups", ["all"])
    s.setdefault("min_train_years", 2)
    return s


def train_years_for(st: dict, year: int) -> list[int]:
    return [y for y in st["train_years"] if y < year]


def group_of(year: int, covid_years: list[int]) -> str:
    if year in covid_years:
        return "covid"
    return "pre" if year < min(covid_years) else "post"


def eval_rows(g: pd.DataFrame) -> np.ndarray:
    ok = g["deaths"].notna() & g["tmean"].notna()
    if "provisional" in g:
        ok &= ~g["provisional"].astype("boolean").fillna(False).astype(bool)
    return ok.to_numpy()


# ------------------------------------------------------------------------------------------------ frozen terms
def frozen_dlnm(frames: dict, spec: D.Spec, train_years: list[int]) -> dict:
    pms = {}
    for p, g in frames.items():
        tr = g["use"].to_numpy(bool) & g["year"].isin(train_years).to_numpy()
        pm = D.fit_predictive(g, spec, tr)
        if pm is not None:
            pms[p] = pm
    provs = list(pms)
    if not provs:
        return {}
    B = np.array([pms[p].coef[1:1 + pms[p].ncb] for p in provs])
    V = np.array([pms[p].s1.vcov for p in provs])
    if len(provs) >= 3:
        try:
            mf = meta.mvmeta(B, V, None, method="reml", struct="diag")
            if np.isfinite(mf.blup).all():
                B, V = mf.blup, mf.vcov_blup
        except Exception as e:  # noqa: BLE001
            log.warning("meta-analysis of the frozen DLNM failed (%s): province coefficients used", e)
    out = {}
    for i, p in enumerate(provs):
        pm = pms[p]
        cb = pm.s1.basis(spec)
        mmt = D.find_mmt(pm.s1, cb.reduce_overall() @ B[i], spec)
        out[p] = {"cb": cb, "b": B[i], "V": V[i], "mmt": mmt, "p95": pm.s1.pcts[95], "p5": pm.s1.pcts[5]}
    return out


def dlnm_terms(entry: dict, x: np.ndarray, L: int, coefs: np.ndarray | None = None):
    """(z_heat, z_cold) for the exposure series x; ``coefs`` (n_sim, k) gives simulated terms (n, n_sim)."""
    cb, mmt = entry["cb"], entry["mmt"]
    b = entry["b"] if coefs is None else coefs.T
    ref = cb(np.full(L + 2, mmt))[-1]
    xh = np.where(np.isfinite(x), np.maximum(x, mmt), np.nan)
    xc = np.where(np.isfinite(x), np.minimum(x, mmt), np.nan)
    return (cb(xh) - ref) @ b, (cb(xc) - ref) @ b


def frozen_gbm(cfg, train_years: list[int], subgroup: str = "all") -> dict:
    from .. import features as FE
    from ..models import ml_runner as MR

    data = MR.Data(cfg, subgroup)
    rows = {p: g["use"].to_numpy(bool) & g["year"].isin(train_years).to_numpy() for p, g in data.frames.items()}
    F, G, refs = data.build(rows_for_refs=rows)
    train = G["use"].to_numpy(bool) & G["year"].isin(train_years).to_numpy() & G["deaths"].notna().to_numpy()
    m = MR.fit_model(cfg, "gbm", F, G, train)
    out = {}
    for p, g in data.frames.items():
        tr = rows[p] & g["deaths"].notna().to_numpy()
        if tr.sum() < 100:
            continue
        r = refs[p]
        grid = r["pcts"][np.arange(2, 99, 4)]
        means = []
        for c in grid:
            cf = FE.counterfactual_frame(g, c, FE.comfort_values(g, c, tr), "total")
            means.append(np.nanmean(MR._predict_frames(m, "gbm", data, {p: cf}, {p: r}, cfg)[tr]))
        mmt = float(grid[int(np.nanargmin(means))])
        comfort = FE.comfort_values(g, mmt, tr)
        mu = MR._predict_frames(m, "gbm", data, {p: g}, {p: r}, cfg)
        mu_h = MR._predict_frames(m, "gbm", data, {p: FE.counterfactual_frame(g, mmt, comfort, "heat")}, {p: r}, cfg)
        mu_c = MR._predict_frames(m, "gbm", data, {p: FE.counterfactual_frame(g, mmt, comfort, "cold")}, {p: r}, cfg)
        out[p] = {"date": g["date"].to_numpy(), "z_heat": np.log(mu) - np.log(mu_h), "z_cold": np.log(mu) - np.log(mu_c),
                  "mmt": mmt, "p95": r["pcts"][95], "p5": r["pcts"][5]}
    return out


# ------------------------------------------------------------------------------------------------ test-year fits
def covid_basis(c: np.ndarray) -> np.ndarray | None:
    """Natural spline of log1p(COVID deaths) with knots at the terciles of the non-zero days (many days are 0)."""
    x = np.log1p(np.clip(np.nan_to_num(c), 0, None))
    pos = x[x > 0]
    if len(np.unique(pos)) < 4:
        return x[:, None] if np.ptp(x) > 0 else None
    knots = np.unique(np.quantile(pos, [1 / 3, 2 / 3]))
    knots = knots[(knots > x.min()) & (knots < x.max())]
    return splines.NS(knots, (float(x.min()), float(x.max())), intercept=False)(x)


def baseline_design(d: pd.DataFrame, df_t: int, adj: bool):
    """Sparse design: province-specific intercept + ns(time) blocks (block-diagonal), shared day-of-week,
    holiday (+ the COVID-deaths spline). Returns a CSR matrix without all-zero columns."""
    import scipy.sparse as sp

    provs = d["prov"].to_numpy()
    t = d["time"].to_numpy(float)
    rows, cols, vals = [], [], []
    col0 = 0
    for p in np.unique(provs):
        idx = np.where(provs == p)[0]
        B = splines.ns_df(t[idx], df_t)(t[idx])
        blk = np.column_stack([np.ones(len(idx)), B])
        r, c = np.nonzero(blk)
        rows.append(idx[r]), cols.append(col0 + c), vals.append(blk[r, c])
        col0 += blk.shape[1]
    Xb = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(d), col0))
    shared = [D.dow_dummies(d["dow"].to_numpy()), d["holiday"].fillna(0).to_numpy(float)[:, None]]
    if adj and "covid_deaths" in d:
        cb = covid_basis(d["covid_deaths"].to_numpy(float))
        if cb is not None:
            shared.append(cb)
    S = np.column_stack(shared)
    S = S[:, np.any(S != 0, axis=0)]
    return sp.hstack([Xb, sp.csr_matrix(S)], format="csr")


def irls(X, y: np.ndarray, offset: np.ndarray | None = None, maxit: int = 60, tol: float = 1e-10, ridge: float = 1e-8):
    """Quasi-Poisson IRLS for a sparse design (the province blocks make X'WX cheap). Returns a dict with coef,
    mu, deviance, phi, vcov (quasi) and the information matrix."""
    import scipy.sparse as sp

    off = np.zeros(len(y)) if offset is None else np.asarray(offset, float)
    mu = np.maximum(y, 0.5)
    eta = np.log(mu)
    dev_old, beta = np.inf, np.zeros(X.shape[1])
    for _ in range(maxit):
        z = eta - off + (y - mu) / mu
        A = (X.T @ sp.diags(mu) @ X).toarray() + ridge * np.eye(X.shape[1])
        beta = np.linalg.solve(A, X.T @ (mu * z))
        eta = X @ beta + off
        mu = np.exp(np.clip(eta, -30, 30))
        with np.errstate(divide="ignore", invalid="ignore"):
            dev = 2 * float(np.sum(np.where(y > 0, y * np.log(y / mu), 0) - (y - mu)))
        if abs(dev - dev_old) / (abs(dev) + 0.1) < tol:
            break
        dev_old = dev
    A = (X.T @ sp.diags(mu) @ X).toarray()
    phi = float(np.sum((y - mu) ** 2 / mu) / max(len(y) - X.shape[1], 1))
    Ainv = np.linalg.pinv(A)
    return {"coef": beta, "mu": mu, "deviance": dev, "phi": phi, "vcov": phi * Ainv, "Ainv": Ainv}


def sandwich(X, y: np.ndarray, mu: np.ndarray, Ainv: np.ndarray, clusters: np.ndarray, which: list[int]) -> np.ndarray:
    """Cluster-robust covariance of the coefficients ``which`` (clusters = calendar weeks across provinces)."""
    import scipy.sparse as sp

    _, inv = np.unique(clusters, return_inverse=True)
    G = inv.max() + 1
    C = sp.csr_matrix((np.ones(len(inv)), (inv, np.arange(len(inv)))), shape=(G, len(inv)))
    Ug = np.asarray((C @ X.multiply((y - mu)[:, None])).todense())
    Bm = Ug.T @ Ug * (G / max(G - 1, 1))
    R = Ainv[which]
    return R @ Bm @ R.T


def fit_year(d: pd.DataFrame, df_t: int, adj: bool) -> dict:
    """Baseline-only, frozen-offset and recalibrated fits for one test year (all provinces jointly)."""
    import scipy.sparse as sp

    y = d["y"].to_numpy(float)
    zh, zc = d["z_heat"].to_numpy(float), d["z_cold"].to_numpy(float)
    Xb = baseline_design(d, df_t, adj)
    f0 = irls(Xb, y)
    f1 = irls(Xb, y, offset=zh + zc)
    X2 = sp.hstack([Xb, sp.csr_matrix(np.column_stack([zh, zc]))], format="csr")
    f2 = irls(X2, y)
    mu0, mu1, mu2 = f0["mu"], f1["mu"], f2["mu"]
    iso = d["date"].dt.isocalendar()
    wk = (iso["year"].astype(int) * 100 + iso["week"].astype(int)).to_numpy()
    k = X2.shape[1]
    Vr = sandwich(X2, y, mu2, f2["Ainv"], wk, [k - 2, k - 1])
    bh, bc = f2["coef"][-2], f2["coef"][-1]
    seh, sec = np.sqrt(max(Vr[0, 0], 0)), np.sqrt(max(Vr[1, 1], 0))
    seh_q, sec_q = np.sqrt(max(f2["vcov"][-2, -2], 0)), np.sqrt(max(f2["vcov"][-1, -1], 0))
    hot, cold = d["hot"].to_numpy(bool), d["cold"].to_numpy(bool)

    def oe(mask, mu):
        return float(y[mask].sum() / mu[mask].sum()) if mask.any() and mu[mask].sum() > 0 else np.nan

    D0, D1, D2 = f0["deviance"], f1["deviance"], f2["deviance"]
    return {"n_days": int(len(d)), "n_hot": int(hot.sum()), "n_cold": int(cold.sum()), "deaths": float(y.sum()),
            "beta_heat": float(bh), "beta_heat_se": float(seh), "beta_heat_lo": float(bh - 1.96 * seh), "beta_heat_hi": float(bh + 1.96 * seh),
            "beta_heat_se_quasi": float(seh_q), "p_heat_eq1": float(2 * stats.norm.sf(abs(bh - 1) / seh)) if seh > 0 else np.nan,
            "beta_cold": float(bc), "beta_cold_se": float(sec), "beta_cold_lo": float(bc - 1.96 * sec), "beta_cold_hi": float(bc + 1.96 * sec),
            "beta_cold_se_quasi": float(sec_q), "p_cold_eq1": float(2 * stats.norm.sf(abs(bc - 1) / sec)) if sec > 0 else np.nan,
            "dev_baseline": D0, "dev_frozen": D1, "dev_recal": D2,
            "frozen_gain": float((D0 - D1) / D0) if D0 > 0 else np.nan, "recal_gain": float((D0 - D2) / D0) if D0 > 0 else np.nan,
            "phi": f2["phi"], "oe_hot_baseline": oe(hot, mu0), "oe_hot_frozen": oe(hot, mu1), "oe_hot_recal": oe(hot, mu2),
            "oe_cold_baseline": oe(cold, mu0), "oe_cold_frozen": oe(cold, mu1), "oe_cold_recal": oe(cold, mu2)}


def target_y(d: pd.DataFrame, target: str) -> pd.Series | None:
    if target == "allcause":
        return d["deaths"]
    if target == "allcause_adj":       # needs the COVID series for the whole year (ISCIII stopped in 2023)
        if "covid_deaths" not in d or d["covid_deaths"].isna().any():
            return None
        return d["deaths"]
    if target == "noncovid":
        if "covid_deaths" not in d or d["covid_deaths"].isna().any():
            return None
        return (d["deaths"] - d["covid_deaths"]).clip(lower=0)
    raise ValueError(target)


# ------------------------------------------------------------------------------------------------ orchestration
def year_frame(frames: dict, terms: dict, year: int, model: str) -> pd.DataFrame:
    rows = []
    for p, g in frames.items():
        if p not in terms:
            continue
        sel = eval_rows(g) & (g["year"] == year).to_numpy()
        if sel.sum() < 30:
            continue
        e = terms[p]
        zh, zc = e["z_heat_all"], e["z_cold_all"]
        x = g["tmean"].to_numpy(float)
        d = g.loc[sel, ["prov", "date", "time", "dow", "holiday", "deaths"] +
                  [c for c in ("covid_deaths", "momo_heat", "momo_cold") if c in g]].copy()
        d["z_heat"], d["z_cold"] = zh[sel], zc[sel]
        d["hot"], d["cold"] = x[sel] > e["p95"], x[sel] < e["p5"]
        d["model"] = model
        rows.append(d)
    if not rows:
        return pd.DataFrame()
    d = pd.concat(rows, ignore_index=True)
    return d[np.isfinite(d["z_heat"]) & np.isfinite(d["z_cold"])]


def run(cfg) -> dict:
    st = _stress(cfg)
    out = cfg.path("outputs") / "validation"
    out.mkdir(parents=True, exist_ok=True)
    spec = D.Spec.from_cfg(cfg)
    covid_years = [int(y) for y in cfg.get_path("covid.years", [2020, 2021, 2022])]
    rng = np.random.default_rng(int(cfg.get("seed", 1)) + 2020)
    res, summer = [], []
    for sg in st["subgroups"]:
        df = PN.load(cfg, sg)
        frames = D.province_frames(df)
        years_avail = set(int(y) for y in df.loc[df["deaths"].notna(), "year"].unique())
        test_years = [int(y) for y in st["test_years"] if int(y) in years_avail and train_years_for(st, int(y))]
        train_sets = {tuple(train_years_for(st, y)) for y in test_years}
        for model in st["models"]:
            cache: dict = {}
            for ts in sorted(train_sets):
                if len(ts) < int(st["min_train_years"]):
                    continue
                log.info("COVID stress: %s frozen on %s (subgroup %s)", model, list(ts), sg)
                try:
                    if model == "dlnm":
                        terms = frozen_dlnm(frames, spec, list(ts))
                        for p, e in terms.items():
                            x = frames[p]["tmean"].to_numpy(float)
                            e["z_heat_all"], e["z_cold_all"] = dlnm_terms(e, x, spec.L)
                    elif model == "gbm":
                        terms = frozen_gbm(cfg, list(ts), sg)
                        for p, e in terms.items():      # align on dates with the DLNM frames
                            idx = pd.Index(e["date"])
                            dates = frames[p]["date"]
                            e["z_heat_all"] = pd.Series(e["z_heat"], index=idx).reindex(dates).to_numpy(float)
                            e["z_cold_all"] = pd.Series(e["z_cold"], index=idx).reindex(dates).to_numpy(float)
                    else:
                        raise ValueError(model)
                except ImportError as e:
                    log.warning("model %s skipped: %s", model, e)
                    terms = {}
                cache[ts] = terms
            for y in test_years:
                terms = cache.get(tuple(train_years_for(st, y)), {})
                d = year_frame(frames, terms, y, model)
                if d.empty:
                    continue
                for target in st["targets"]:
                    if y < min(covid_years) and target != "allcause":
                        continue           # identical to allcause before the pandemic (copied below)
                    yy = target_y(d, target)
                    if yy is None:
                        continue
                    dd = d.assign(y=yy.to_numpy(float))
                    dd = dd[np.isfinite(dd["y"])]
                    try:
                        r = fit_year(dd, int(st["df_time_per_year"]), adj=(target == "allcause_adj"))
                    except Exception as e:  # noqa: BLE001
                        log.warning("fit failed for %s %s %d: %s", model, target, y, e)
                        continue
                    base = {"subgroup": sg, "model": model, "target": target, "test_year": y,
                            "group": group_of(y, covid_years), "train_years": ",".join(map(str, train_years_for(st, y)))}
                    res.append({**base, **r})
                    if y < min(covid_years):
                        for t2 in st["targets"]:
                            if t2 != "allcause":
                                res.append({**base, **r, "target": t2})
                    summer.append({**base, **summer_attribution(dd, model, terms, frames, spec, r, rng, int(st["n_sim"]))})
                    if y < min(covid_years):
                        for t2 in st["targets"]:
                            if t2 != "allcause":
                                summer.append({**summer[-1], "target": t2})
    if not res:
        log.warning("COVID stress test: nothing to evaluate (no test years with data)")
        return {}
    R = pd.DataFrame(res)
    S = pd.DataFrame(summer)
    P = pooled(R)
    atomic_write_parquet(R, out / "covid_stress.parquet")
    atomic_write_parquet(S, out / "covid_stress_summer.parquet")
    atomic_write_parquet(P, out / "covid_stress_pooled.parquet")
    summary = summarise(R, P, S)
    write_json(summary, out / "covid_stress_summary.json")
    log.info("COVID stress test: %s", summary.get("headline"))
    return summary


def summer_attribution(d: pd.DataFrame, model: str, terms: dict, frames: dict, spec, fit: dict, rng, n_sim: int) -> dict:
    """June–September heat-attributable deaths (target outcome) in the test year: frozen, recalibrated, MoMo."""
    jjas = d["date"].dt.month.isin([6, 7, 8, 9]).to_numpy()
    y = d["y"].to_numpy(float)
    zh = d["z_heat"].to_numpy(float)
    an_frozen = float(np.sum((y * (1 - np.exp(-zh)))[jjas]))
    an_recal = float(np.sum((y * (1 - np.exp(-fit["beta_heat"] * zh)))[jjas]))
    lo = hi = np.nan
    if model == "dlnm" and n_sim > 0:
        tot = np.zeros(n_sim)
        for p, idx in d.groupby("prov").indices.items():
            e = terms[p]
            sims = rng.multivariate_normal(e["b"], e["V"], size=n_sim, method="svd")
            g = frames[p]
            zh_s, _ = dlnm_terms(e, g["tmean"].to_numpy(float), spec.L, sims)
            pos = pd.Index(g["date"]).get_indexer(d["date"].iloc[idx])
            m = jjas[idx]
            tot += np.nansum(y[idx][m][:, None] * (1 - np.exp(-zh_s[pos][m])), axis=0)
        lo, hi = np.quantile(tot, [0.025, 0.975])
    momo = float(d.loc[jjas, "momo_heat"].sum()) if "momo_heat" in d else np.nan    # MoMo: all-cause
    return {"deaths_jjas": float(y[jjas].sum()), "an_heat_frozen": an_frozen, "an_heat_frozen_lo": float(lo),
            "an_heat_frozen_hi": float(hi), "an_heat_recal": an_recal, "momo_heat_jjas": momo}


def pooled(R: pd.DataFrame) -> pd.DataFrame:
    """Inverse-variance pooled slopes by period group, and the covid − pre difference."""
    rows = []
    for (sg, model, target), g in R.groupby(["subgroup", "model", "target"]):
        pooled_g = {}
        for grp, h in g.groupby("group"):
            rec = {"subgroup": sg, "model": model, "target": target, "group": grp, "years": ",".join(map(str, sorted(h["test_year"])))}
            for comp in ("heat", "cold"):
                b, se = h[f"beta_{comp}"].to_numpy(float), h[f"beta_{comp}_se"].to_numpy(float)
                ok = np.isfinite(b) & np.isfinite(se) & (se > 0)
                if not ok.any():
                    continue
                w = 1 / se[ok] ** 2
                bp, sp = float(np.sum(w * b[ok]) / w.sum()), float(np.sqrt(1 / w.sum()))
                rec.update({f"beta_{comp}": bp, f"beta_{comp}_se": sp, f"beta_{comp}_lo": bp - 1.96 * sp, f"beta_{comp}_hi": bp + 1.96 * sp})
            rec["frozen_gain_mean"] = float(h["frozen_gain"].mean())
            pooled_g[grp] = rec
            rows.append(rec)
        if "pre" in pooled_g and "covid" in pooled_g:
            for comp in ("heat", "cold"):
                a, b = pooled_g["covid"], pooled_g["pre"]
                if f"beta_{comp}" in a and f"beta_{comp}" in b:
                    dlt = a[f"beta_{comp}"] - b[f"beta_{comp}"]
                    se = np.hypot(a[f"beta_{comp}_se"], b[f"beta_{comp}_se"])
                    a[f"diff_vs_pre_{comp}"] = dlt
                    a[f"diff_vs_pre_{comp}_p"] = float(2 * stats.norm.sf(abs(dlt) / se)) if se > 0 else np.nan
    return pd.DataFrame(rows)


def summarise(R: pd.DataFrame, P: pd.DataFrame, S: pd.DataFrame) -> dict:
    out: dict = {"years": sorted(R["test_year"].unique().tolist()), "targets": sorted(R["target"].unique().tolist()),
                 "models": sorted(R["model"].unique().tolist())}
    head = []
    for _, r in P[(P["target"] == "allcause") & (P["subgroup"] == "all")].iterrows():
        if "beta_heat" in r and np.isfinite(r.get("beta_heat", np.nan)):
            head.append(f"{r['model']} {r['group']}: b_heat {r['beta_heat']:.2f} [{r['beta_heat_lo']:.2f}, {r['beta_heat_hi']:.2f}]")
    out["headline"] = "; ".join(head)
    s22 = S[(S["test_year"] == 2022) & (S["target"] == "allcause")]
    if len(s22):
        out["summer_2022"] = s22[["model", "an_heat_frozen", "an_heat_frozen_lo", "an_heat_frozen_hi", "an_heat_recal", "momo_heat_jjas"]].to_dict("records")
    return out
