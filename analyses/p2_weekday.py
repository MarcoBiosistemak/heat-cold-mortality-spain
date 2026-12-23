"""Paper 2: the comparison of alert days with the day of the week matched, and the checks that go with it.

MoMo's expected deaths do not vary with the day of the week, but observed deaths do (fewer at weekends). A forecast that knows
the weekday would therefore look better than a temperature rule just by choosing Thursdays. Here every method gets the official
rule's number of alert days in each province, summer AND weekday.

Usage: python p2_weekday.py LEAD3_DAYS.parquet DECISION_BUDGET_DAYS.parquet ROWS_TIGGE.parquet ZONES STATION_ZONES INPUTS OUTDIR
  LEAD3_DAYS, DECISION_BUDGET_DAYS, ROWS_TIGGE   as in p2_extra_analyses.py
  ZONES          outputs/zones, for zone_daily.parquet and zone_tiers.parquet
  STATION_ZONES  outputs/zones, for station_agreement.parquet
  INPUTS        inputs/ with official_annex_previous.csv
Intervals: 2,000 resamples of calendar weeks with all provinces together; chosen days are kept fixed.
"""
import re
import sys
import unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logit

F3, FB, FR, Z4, Z3, INP, OUT = (Path(a) for a in sys.argv[1:8])
B = 2000
rng = np.random.default_rng(20251021)
week = lambda d: d.dt.isocalendar().year.astype(int) * 100 + d.dt.isocalendar().week.astype(int)
G2 = ["prov", "season", "dow"]
L = pd.read_parquet(F3); L["prov"] = L.prov.astype(int); L["season"] = L.date.dt.year; L["dow"] = L.date.dt.dayofweek; L["blk"] = week(L.date)
bd = pd.read_parquet(FB); bd["prov"] = bd.prov.astype(int); bd["date"] = pd.to_datetime(bd.date)
rt = pd.read_parquet(FR); rt["prov"] = rt.prov.astype(int); rt["date"] = pd.to_datetime(rt.date)
o = bd[(bd.source == "tigge") & (bd.model == "rule_official")][["prov", "date"]].assign(official=True)
L = L.merge(o, how="left", on=["prov", "date"]); L["official"] = L.official.notna()

# ---------------------------------------------------------------- deaths by day of the week, June-September 2023-2026
day = rt[["prov", "date", "y", "base", "an_heat_obs"]].dropna(subset=["y", "base"]).drop_duplicates(["prov", "date"]).copy(); day["ex"] = day.y - day.base; day["dow"] = day.date.dt.dayofweek
w = day.groupby("dow").ex.sum() / day.groupby("dow").base.sum(); wc = w - w.mean()
W = pd.DataFrame({"weekday": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"], "deaths_vs_expected_pct": (100 * w).round(2).to_numpy(),
                  "expected_vs_mean_pct": (100 * (day.groupby("dow").base.mean() / day.base.mean() - 1)).round(2).to_numpy()}); W.to_csv(OUT / "p2_weekday_pattern.csv", index=False); print(W.to_string())
L["exw"] = L.excess - L.base * L.dow.map(wc)                                    # deaths above an expected number that varies with the weekday
D = day.set_index(["prov", "date"])
for h in (3, 7):
    for c in ("ex", "an_heat_obs", "base"):
        L[f"{c}_{h}"] = np.stack([D[c].reindex(pd.MultiIndex.from_arrays([L.prov, L.date + pd.Timedelta(days=j)])).to_numpy() for j in range(h)]).sum(0)

# ---------------------------------------------------------------- helpers
def top(d, score, k, by=G2):
    return pd.concat([q.sort_values(score, ascending=False, kind="stable").head(k[g]) for g, q in d.groupby(by) if g in k.index])


def boot(sel, cols, ref="official"):
    """Mean per alert day, difference from and ratio to ``ref``, with week-block intervals."""
    u = np.unique(np.concatenate([d.blk.to_numpy() for d in sel.values()])); Wb = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=B).astype(float); R = []
    def f(d, c):
        d = d.dropna(subset=[c]); i = np.searchsorted(u, d.blk.to_numpy()); return np.bincount(i, minlength=len(u)).astype(float), np.bincount(i, d[c].to_numpy(float), minlength=len(u))
    for c in cols:
        n0, s0 = f(sel[ref], c); b0 = Wb @ s0 / (Wb @ n0); v0 = s0.sum() / n0.sum()
        for m, d in sel.items():
            n, s = f(d, c); b = Wb @ s / (Wb @ n); v = s.sum() / n.sum(); q = lambda z: np.nanpercentile(z, [2.5, 97.5])
            R.append(dict(zip(["outcome", "method", "days", "v", "lo", "hi", "d", "dlo", "dhi", "r", "rlo", "rhi"], [c, m, int(n.sum()), v, *q(b), v - v0, *q(b - b0), v / v0, *q(b / b0)])))
    return pd.DataFrame(R)


def show(t, d): print("\n##", t); print(d.round(2).to_string())
g = L.groupby(G2); L["tl"] = g["marg90"].rank() + g["level"].rank()             # temperature plus the recent level of deaths, no model
METH = ("dlnm_fc", "gbm_direct", "marg90", "clim", "tl")

# ---------------------------------------------------------------- 1. main comparison, and the one without matching
k2 = L[L.official].groupby(G2).size(); k1 = L[L.official].groupby(G2[:2]).size()
S = {"official": L[L.official]} | {m: top(L, m, k2) for m in METH}
g = L.groupby(G2[:2]); L["tl"] = g["marg90"].rank() + g["level"].rank()
U = {"official": L[L.official]} | {m: top(L, m, k1, G2[:2]) for m in METH}
main = boot(S, ["excess", "an_heat_obs", "ex_3", "an_heat_obs_3", "ex_7", "exw"]); show("weekday matched", main); main.to_csv(OUT / "p2_main_weekday.csv", index=False)
un = boot(U, ["excess", "exw", "an_heat_obs", "ex_3"]); show("weekday not matched", un); un.to_csv(OUT / "p2_main_unmatched.csv", index=False)
print("share of Thursdays", {m: round((d.dow == 3).mean(), 2) for m, d in U.items()})
for a, b in (("dlnm_fc", "marg90"), ("dlnm_fc", "clim"), ("dlnm_fc", "tl"), ("dlnm_fc", "gbm_direct")): r = boot({b: S[b], a: S[a]}, ["excess"], b).iloc[1]; print("matched:", a, "minus", b, r[["d", "dlo", "dhi"]].astype(float).round(2).tolist())
no23 = {m: d[d.season > 2023] for m, d in S.items()}; r = boot(no23, ["excess", "an_heat_obs"]); show("weekday matched, without 2023", r); r.to_csv(OUT / "p2_main_no2023.csv", index=False)
byy = pd.concat([boot({m: S[m][S[m].season == y] for m in ("official", "dlnm_fc")}, ["excess", "an_heat_obs"]).assign(summer=y) for y in (2023, 2024, 2025, 2026)]); show("by summer", byy); byy.to_csv(OUT / "p2_main_by_summer.csv", index=False)

# observed weather and death counts 60 days late: only the chosen days are stored, so the outcome is corrected instead of the choice
X = []
for src in ("tigge", "perfect", "tigge_lag60"):
    q = bd[(bd.source == src) & (bd.date >= "2023-01-01")].merge(day[["prov", "date", "base", "dow"]], on=["prov", "date"]); q["exw"] = q.excess - q.base * q.dow.map(wc); q["blk"] = week(q.date)
    s = {("official" if m == "rule_official" else m): q[q.model == m] for m in ("rule_official", "dlnm_fc", "gbm_direct", "clim")}; X.append(boot(s, ["excess", "exw", "an_heat_obs"]).assign(source=src))
X = pd.concat(X); show("choice not matched, outcome corrected for weekday (2023-2026)", X); X.to_csv(OUT / "p2_corrected_other_sources.csv", index=False)

# ---------------------------------------------------------------- 2. other ways of rebuilding the alerts (observed weather)
key = lambda s: (lambda t: {"malagaronda": "ronda", "pirienodelleida": "pirineodelleida", "sursalamanca": "surdesalamanca", "valledelalmanzoraylosvelez": "valledealmanzoraylosvelez", "valledelguadalquivirdejaen": "valledeguadalquivirdejaen"}.get(t, t))(re.sub("[^a-z]", "", unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()))
zt = pd.read_parquet(Z4 / "zone_tiers.parquet")[["zone_code", "prov", "province", "zone_name", "pop", "official"]]; zt["k"] = zt.zone_name.map(key)
pv = pd.read_csv(INP / "official_annex_previous.csv", sep=";", decimal=",", comment="#"); pv["k"] = pv.zone.map(key); zt = zt.merge(pv[["k", "thr"]].rename(columns={"thr": "previous"}), on="k")
sa = pd.read_parquet(Z3 / "station_agreement.parquet")[["zone_code", "mean_diff_era5_minus_station"]]; zt = zt.merge(sa, on="zone_code", how="left"); zt["shift"] = -zt.mean_diff_era5_minus_station.fillna(zt.mean_diff_era5_minus_station.median()); assert len(zt) == 182
zd = pd.read_parquet(Z4 / "zone_daily.parquet", columns=["zone_code", "date", "tmax"]); zd["date"] = pd.to_datetime(zd.date); zd = zd[zd.date.isin(L.date.unique())].merge(zt, on="zone_code")
for nm, thr, sh in (("obs26", "official", 0), ("obs26st", "official", 1), ("obsprev", "previous", 0), ("obsprevst", "previous", 1)):
    zd["w"] = zd["pop"] * (zd.tmax + sh * zd["shift"] >= zd[thr]); q = zd.groupby(["prov", "date"])[["w", "pop"]].sum(); L[nm] = ((q.w / q["pop"]) >= 0.5).reindex(pd.MultiIndex.from_frame(L[["prov", "date"]])).to_numpy()
V = []
for nm, lab, a in (("obs26", "2026 thresholds, observed weather", 2023), ("obs26st", "2026 thresholds, observed weather at station level", 2023), ("obsprev", "previous thresholds, observed weather, 2023-2025", 2023), ("obsprevst", "previous thresholds, observed weather at station level, 2023-2025", 2023)):
    q = L[L.season <= (2025 if "prev" in nm else 2026)]; k = q[q[nm]].groupby(G2).size(); s = {"official": q[q[nm]], "dlnm_fc": top(q, "dlnm_fc", k), "gbm_direct": top(q, "gbm_direct", k)}; V.append(boot(s, ["excess", "an_heat_obs", "ex_3"]).assign(rule=lab, ps=q[q[nm]].groupby(["prov", "season"]).ngroups))
V = pd.concat(V); show("other ways of rebuilding the alerts, weekday matched", V); V.to_csv(OUT / "p2_other_alerts.csv", index=False)
q = L[L.season <= 2025]; print("province-days on alert 2023-2025, 2026 vs previous thresholds: ", pd.crosstab(q.obs26st, q.obsprevst).to_numpy().tolist())

# ---------------------------------------------------------------- 3. official alert days split by the forecast's choice
s1 = set(zip(S["dlnm_fc"].prov, S["dlnm_fc"].date)); of = S["official"].copy(); of["both"] = [t in s1 for t in zip(of.prov, of.date)]; so = set(zip(of.prov, of.date)); fo = S["dlnm_fc"]; fo = fo[[t not in so for t in zip(fo.prov, fo.date)]]
sp = boot({"official only": of[~of.both], "both": of[of.both], "forecast only": fo}, ["excess", "exw", "an_heat_obs", "ex_3"], "official only"); show("split of the official alert days", sp); sp.to_csv(OUT / "p2_split_weekday.csv", index=False)
# among all official alert days: upper against lower half of the forecast probability within province and weekday
def halves(d, score, cols, by=("prov", "dow")):
    r = d.groupby(list(by))[score].rank(method="first"); n = d.groupby(list(by))[score].transform("size"); up = (r > np.floor(n / 2)) & (n > 1); lo = (r <= np.floor(n / 2)) & (n > 1); return boot({"lower": d[lo], "upper": d[up]}, cols, "lower")
for m in ("dlnm_fc", "marg90"): show(f"official alert days, halves by {m} within province and weekday", halves(L[L.official], m, ["exw", "an_heat_obs", "ex_3"]))

# ---------------------------------------------------------------- 4. hot days
def wauc(y, s, v):
    i = np.argsort(s, kind="stable"); s, y, v = s[i], y[i], v[i]; _, c = np.unique(s, return_inverse=True); n1 = np.bincount(c, v * y); n0 = np.bincount(c, v * (1 - y)); return float((n1 * (np.cumsum(n0) - n0 / 2)).sum()), float(n1.sum() * n0.sum())


def sauc(y, s, v, st):
    """AUC over pairs of days in the same stratum."""
    a = b = 0.0
    for q in np.unique(st):
        i = st == q; x, z = wauc(y[i], s[i], v[i]); a += x; b += z
    return a / b if b else np.nan


hot = L[L.marg90 >= 0].dropna(subset=["event_e2op"]).reset_index(drop=True); y = hot.event_e2op.to_numpy(float); u, inv = np.unique(hot.blk, return_inverse=True); Wh = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=1000).astype(float); one = np.ones(len(hot))
ST = {"no matching": np.zeros(len(hot)), "same weekday": hot.dow.to_numpy(), "same weekday and province": (hot.prov * 10 + hot.dow).to_numpy()}; H = []; K = {}
for lab, st in ST.items():
    for m in ("dlnm_fc", "gbm_direct", "marg90", "clim"):
        s = hot[m].to_numpy(float); K[lab, m] = np.array([sauc(y, s, z[inv], st) for z in (Wh if "province" not in lab else Wh[:400])]); H.append((lab, m, sauc(y, s, one, st), *np.nanpercentile(K[lab, m], [2.5, 97.5])))
    d = K[lab, "dlnm_fc"] - K[lab, "marg90"]; H.append((lab, "dlnm_fc minus marg90", H[-4][2] - H[-2][2], *np.nanpercentile(d, [2.5, 97.5])))
    d = K[lab, "dlnm_fc"] - K[lab, "clim"]; H.append((lab, "dlnm_fc minus clim", H[-5][2] - H[-2][2], *np.nanpercentile(d, [2.5, 97.5])))
H = pd.DataFrame(H, columns=["pairs", "score", "auc", "lo", "hi"]); show(f"hot days: {len(hot)}, events {int(y.sum())}", H.round(3)); H.to_csv(OUT / "p2_hot_auc_weekday.csv", index=False)
HH = pd.concat([halves(hot, m, ["excess", "exw", "an_heat_obs", "ex_3"]).assign(ranked_by=m) for m in ("dlnm_fc", "gbm_direct", "marg90", "clim")]); HH = HH[HH.method == "upper"]; show("hot days: upper minus lower half within province and weekday", HH); HH.to_csv(OUT / "p2_hot_halves_weekday.csv", index=False)
x = {m: [] for m in ("dlnm_fc", "marg90")}
for m in x:
    r = hot.groupby(["prov", "dow"])[m].rank(method="first"); n = hot.groupby(["prov", "dow"])[m].transform("size"); up = (r > np.floor(n / 2)).to_numpy(); ok = (n > 1).to_numpy(); e = hot.exw.to_numpy(float)
    f = lambda sel, v: Wh @ np.bincount(inv, sel * v, len(u)); x[m] = f(up & ok, e) / f(up & ok, one) - f(~up & ok, e) / f(~up & ok, one); print(m, "upper-lower", round(e[up & ok].mean() - e[~up & ok].mean(), 2), np.percentile(x[m], [2.5, 97.5]).round(2))
print("difference of the two", np.percentile(x["dlnm_fc"] - x["marg90"], [2.5, 97.5]).round(2))

# ---------------------------------------------------------------- 5. skill of all forecasts 1-3 days ahead, same weekday only
f = rt[rt.lead.between(1, 3) & rt.model.isin(["dlnm_fc", "gbm_direct", "clim"])].dropna(subset=["p_e2op", "event_e2op"]); P = f.pivot_table(index=["prov", "date", "lead"], columns="model", values="p_e2op").dropna().reset_index(); P = P.merge(f[f.model == "clim"][["prov", "date", "lead", "event_e2op"]], on=["prov", "date", "lead"])
y = P.event_e2op.to_numpy(float); st = P.date.dt.dayofweek.to_numpy(); u, inv = np.unique(week(P.date), return_inverse=True); Wf = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=400).astype(float); A = []; K = {}
for lab, s0 in (("no matching", 0 * st), ("same weekday", st)):
    for m in ("dlnm_fc", "gbm_direct", "clim"): s = P[m].to_numpy(float); K[m] = np.array([sauc(y, s, z[inv], s0) for z in Wf]); A.append((lab, m, sauc(y, s, np.ones(len(y)), s0), *np.percentile(K[m], [2.5, 97.5])))
    A.append((lab, "dlnm_fc minus clim", A[-3][2] - A[-1][2], *np.percentile(K["dlnm_fc"] - K["clim"], [2.5, 97.5])))
A = pd.DataFrame(A, columns=["pairs", "score", "auc", "lo", "hi"]); show(f"all days, 1-3 days ahead, n={len(P)}", A.round(3)); A.to_csv(OUT / "p2_auc_weekday.csv", index=False)

# ---------------------------------------------------------------- 6. a rule fixed before each summer: one cut-off per weekday that would have given the official number of alert days in earlier summers
Q = []; cnt = []
for m in ("dlnm_fc", "gbm_direct"):
    ch = []
    for Y in (2024, 2025, 2026):
        for dw in (3, 6):
            past = L[(L.season < Y) & (L.dow == dw)]; n = int(past.official.sum()); c = np.sort(past[m].to_numpy())[::-1][n - 1]; ch.append(L[(L.season == Y) & (L.dow == dw) & (L[m] >= c)]); cnt.append((m, Y, dw, n, round(float(c), 3), len(ch[-1]), int((L[(L.season == Y) & (L.dow == dw)].official).sum())))
    Q.append((m, pd.concat(ch)))
new = L[L.season >= 2024]; pr = {"official": new[new.official]} | dict(Q)
print(pd.DataFrame(cnt, columns=["model", "summer", "weekday", "past_days", "cutoff", "alert_days", "official_days"]).to_string())
R = boot(pr, ["excess", "exw", "an_heat_obs", "ex_3", "base"]); show("rule fixed in advance, 2024-2026", R); R.to_csv(OUT / "p2_prospective.csv", index=False)
u = np.unique(np.concatenate([d.blk for d in pr.values()])); Wb = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=B).astype(float); pct = {}
for m, d in pr.items():
    a, b = (np.bincount(np.searchsorted(u, d.blk), d[c], len(u)) for c in ("exw", "base")); pct[m] = Wb @ a / (Wb @ b); print(m, "deaths above expected, % of expected (weekday corrected)", round(100 * a.sum() / b.sum(), 1), (100 * np.percentile(pct[m], [2.5, 97.5])).round(1), "minus official", (100 * np.percentile(pct[m] - pct["official"], [2.5, 97.5])).round(1))

# ---------------------------------------------------------------- 7. calibration, before and after a correction learned on earlier summers
def rec(p, y):
    x = logit(np.clip(p, 0.0025, 0.9975)); X = np.column_stack([np.ones_like(x), x]); b = np.array([0.0, 1.0])
    for _ in range(25): mu = expit(X @ b); v = mu * (1 - mu) + 1e-12; b = b + np.linalg.solve((X * v[:, None]).T @ X, X.T @ (y - mu))
    return b


C = []
for m in ("dlnm_fc", "gbm_direct"):
    e = L.dropna(subset=["event_e2op", m]).copy(); e["y1"] = e.event_e2op.astype(float); e["pc"] = np.nan
    for Y in (2024, 2025, 2026): b = rec(e[e.season < Y][m].to_numpy(), e[e.season < Y].y1.to_numpy()); i = e.season == Y; e.loc[i, "pc"] = expit(b[0] + b[1] * logit(np.clip(e.loc[i, m], 0.0025, 0.9975)))
    e = e[e.season >= 2024]
    for c, lab in ((m, "as issued"), ("pc", "corrected")): h = e[e[c] >= 0.4]; C.append((m, lab, len(e), rec(e[c].to_numpy(), e.y1.to_numpy())[1], e[c].mean(), e.y1.mean(), ((e[c] - e.y1) ** 2).mean(), len(h), h[c].mean(), h.y1.mean()))
C = pd.DataFrame(C, columns=["model", "version", "n", "slope", "mean_p", "share_events", "brier", "n_p40", "mean_p_p40", "share_events_p40"]); show("calibration 2024-2026", C.round(3)); C.to_csv(OUT / "p2_recalibration.csv", index=False)
L.to_parquet(OUT / "l3_work.parquet")
