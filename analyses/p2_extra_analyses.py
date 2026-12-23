"""Paper 2: baselines, hot-day test and forecast skill (tables p2_budget_decomp, p2_hotdays, p2_metrics).

First version of the comparison, in which the day of the week was not matched; the main results of the paper come from p2_weekday.py.

Usage: python p2_extra_analyses.py LEAD3_DAYS.parquet DECISION_BUDGET_DAYS.parquet ROWS_TIGGE.parquet OUTDIR
  LEAD3_DAYS            one row per province and day forecast 3 days ahead (June-September 2023-2026): observed deaths y, expected deaths
                        base (MoMo), excess, an_heat_obs (model), events, probabilities of clim / dlnm_fc / gbm_direct, observed province
                        maximum tmax, its 2015-2019 P75/P90/P95, marg90 = tmax - P90, level = deaths forecast without
                        temperature / expected deaths, blk = ISO week
  DECISION_BUDGET_DAYS  outputs/forecast/decision_budget_days.parquet (job 97, heatmort extend --part decision-review)
  ROWS_TIGGE            outputs/forecast/rows_tigge.parquet (forecast rows, leads 1-3 are used)
Intervals: 2,000 resamples of calendar weeks with all provinces together.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logit

l3, bd = pd.read_parquet(sys.argv[1]), pd.read_parquet(sys.argv[2]); OUT = Path(sys.argv[4])
rng = np.random.default_rng(20251021); B = 2000
week = lambda d: d.dt.isocalendar().year.astype(int) * 100 + d.dt.isocalendar().week.astype(int)
l3["season"] = l3.date.dt.year; l3["blk"] = week(l3.date)


def weights(blk):
    u, inv = np.unique(blk, return_inverse=True)
    return u, inv, rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=B).astype(float)


def wauc(y, s, w):
    """AUC with day weights w (ties count one half)."""
    o = np.argsort(s, kind="stable"); s, y, w = s[o], y[o], w[o]
    _, g = np.unique(s, return_inverse=True); n1 = np.bincount(g, w * y); n0 = np.bincount(g, w * (1 - y))
    return float((n1 * (np.cumsum(n0) - n0 / 2)).sum() / (n1.sum() * n0.sum()))


def wap(y, s, w):
    o = np.argsort(-s, kind="stable"); y, w = y[o], w[o]; tp = np.cumsum(w * y); return float(((tp / np.maximum(np.cumsum(w), 1e-9)) * w * y).sum() / (w * y).sum())


def wslope(y, p, w):
    x = logit(np.clip(p, 0.0025, 0.9975)); X = np.column_stack([np.ones_like(x), x]); b = np.array([0.0, 1.0])
    for _ in range(12):
        m = expit(X @ b); W = w * m * (1 - m) + 1e-12; b = b + np.linalg.solve((X * W[:, None]).T @ X, X.T @ (w * (y - m)))
    return float(b[1])


# ---------------------------------------------------------------- fixed budget: baselines without a mortality model
k = bd[(bd.source == "tigge") & (bd.model == "rule_official")].groupby(["prov", "season"]).size()
g = l3.groupby(["prov", "season"]); l3["tl"] = g["marg90"].transform("rank") + g["level"].transform("rank")  # days ranked within province and summer
sel = {}
for m in ("dlnm_fc", "gbm_direct", "clim", "marg90", "tl"):
    sel[m] = pd.concat([q.sort_values(m, ascending=False, kind="stable").head(k[key]) for key, q in g if key in k.index])
off = bd[(bd.source == "tigge") & (bd.model == "rule_official")].copy(); off["blk"] = week(off.date); sel["official"] = off
u = np.unique(np.concatenate([d.blk for d in sel.values()])); Wk = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=B).astype(float)
agg = {m: d.groupby("blk").agg(n=("excess", "size"), ex=("excess", "sum"), an=("an_heat_obs", "sum")).reindex(u, fill_value=0) for m, d in sel.items()}
R = []
for m, a in agg.items():
    n = Wk @ a.n.to_numpy(); r = {"m": m, "days": int(a.n.sum())}
    for c in ("ex", "an"):
        bt = Wk @ a[c].to_numpy() / n; bo = Wk @ agg["official"][c].to_numpy() / (Wk @ agg["official"].n.to_numpy()); v, vo = a[c].sum() / a.n.sum(), agg["official"][c].sum() / agg["official"].n.sum()
        r |= {c: v, c + "lo": np.percentile(bt, 2.5), c + "hi": np.percentile(bt, 97.5), "r" + c: v / vo, "r" + c + "lo": np.percentile(bt / bo, 2.5), "r" + c + "hi": np.percentile(bt / bo, 97.5)}
    R.append(r)
R = pd.DataFrame(R); print(R.round(2).to_string()); R.to_csv(OUT / "p2_budget_decomp.csv", index=False)
for a_, b_ in (("dlnm_fc", "tl"), ("dlnm_fc", "marg90"), ("dlnm_fc", "gbm_direct")):
    f = lambda m: Wk @ agg[m].ex.to_numpy() / (Wk @ agg[m].n.to_numpy()); d = agg[a_].ex.sum() / agg[a_].n.sum() - agg[b_].ex.sum() / agg[b_].n.sum()
    print("excess per day,", a_, "-", b_, round(d, 2), np.percentile(f(a_) - f(b_), [2.5, 97.5]).round(2))

# ---------------------------------------------------------------- hot days only
hot = l3[l3.marg90 >= 0].reset_index(drop=True); y = hot.event_e2op.to_numpy(float); u, inv, Wh = weights(hot.blk)
H = {}; rows = []
for m in ("dlnm_fc", "gbm_direct", "clim", "marg90", "tl"):
    s = hot[m].to_numpy(float); H[m] = np.array([wauc(y, s, w[inv]) for w in Wh]); up = (hot.groupby("prov")[m].rank(method="first") > hot.groupby("prov")[m].transform("size") / 2).to_numpy(); r = {"set": "Tmax>=P90", "n": len(hot), "events": int(y.sum()), "score": m, "auc": wauc(y, s, np.ones(len(s))), "lo": np.percentile(H[m], 2.5), "hi": np.percentile(H[m], 97.5)}
    for c, l in (("excess", "dex"), ("an_heat_obs", "dan")):
        z = hot[c].to_numpy(float); A = lambda q, val: Wh @ np.bincount(inv, q * val, len(u)); bt = A(up, z) / A(up, np.ones(len(z))) - A(~up, z) / A(~up, np.ones(len(z)))
        r |= {l: z[up].mean() - z[~up].mean(), l + "lo": np.percentile(bt, 2.5), l + "hi": np.percentile(bt, 97.5)}
    rows.append(r)
rows = pd.DataFrame(rows); print(rows.round(3).to_string()); rows.to_csv(OUT / "p2_hotdays.csv", index=False)
def within(y, s, w, pr):
    """AUC over pairs of days of the same province only (each province weighted by its number of pairs)."""
    num = den = 0.0
    for q in np.unique(pr):
        i = pr == q; a, b = (w[i] * y[i]).sum(), (w[i] * (1 - y[i])).sum()
        if a > 0 and b > 0:
            num += wauc(y[i], s[i], w[i]) * a * b; den += a * b
    return num / den


pr = hot.prov.to_numpy(); P = {m: np.array([within(y, hot[m].to_numpy(float), w[inv], pr) for w in Wh[:500]]) for m in ("dlnm_fc", "gbm_direct", "marg90")}
for m in P:
    print("within-province AUC", m, round(within(y, hot[m].to_numpy(float), np.ones(len(y)), pr), 3), np.percentile(P[m], [2.5, 97.5]).round(3))
print("within-province difference DLNM - temperature", np.percentile(P["dlnm_fc"] - P["marg90"], [2.5, 97.5]).round(3))
print("AUC difference DLNM - temperature", round(rows.auc[0] - rows.auc[3], 3), np.percentile(H["dlnm_fc"] - H["marg90"], [2.5, 97.5]).round(3))

# ---------------------------------------------------------------- forecast skill, leads 1-3
f = pd.read_parquet(sys.argv[3]); f = f[f.lead.between(1, 3) & f.model.isin(["dlnm_fc", "gbm_direct", "clim"])]; rows = []
for ev in ("e2op", "e3"):
    for m, q in f.groupby("model"):
        q = q.dropna(subset=[f"p_{ev}"]); q = q[q[f"event_{ev}"].notna()]; y = q[f"event_{ev}"].to_numpy(float); p = q[f"p_{ev}"].to_numpy(float); u, inv, Wf = weights(week(q.date)); one = np.ones(len(y)); r = {"event": ev, "model": m, "n": len(q), "base": y.mean()}
        for nme, fun, nb in (("auc", wauc, 500), ("ap", wap, 500), ("cslope", wslope, 200)):
            bt = [fun(y, p, w[inv]) for w in Wf[:nb]]; key = "s" if nme == "cslope" else nme
            r |= {nme: fun(y, p, one), key + "lo": np.percentile(bt, 2.5), key + "hi": np.percentile(bt, 97.5)}
        if ev == "e2op":
            a = p >= 0.5; r |= {"sens50": y[a].sum() / y.sum(), "spec50": (1 - y)[~a].sum() / (1 - y).sum(), "ppv50": y[a].mean()}
        rows.append(r)
rows = pd.DataFrame(rows); print(rows.round(3).to_string()); rows.to_csv(OUT / "p2_metrics.csv", index=False)
