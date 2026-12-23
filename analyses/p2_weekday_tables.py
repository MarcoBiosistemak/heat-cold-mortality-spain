"""Paper 2: table fragments and figure data from the output of p2_weekday.py.  Usage: python p2_weekday_tables.py CACHE GEN_DIR FIGURE_DATA_DIR"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

C, G, D = (Path(a) for a in sys.argv[1:4])


def n(x, f="{:.1f}"):
    s = f.format(x); s = s.lstrip("-") if float(s.replace(",", "").replace("+", "")) == 0 else s; return s.replace("-", "$-$")


def ci(r, a="v", l="lo", h="hi", f="{:.1f}"): return f"{n(r[a], f)} ({n(r[l], f)}, {n(r[h], f)})"
def w(k, rows): (G / f"p2w_{k}.tex").write_text("\n".join(rows) + "\n"); print("\n##", k); print(*rows, sep="\n")


NM = {"official": "Official threshold", "marg90": "The hottest days", "clim": "Recent deaths and season", "tl": "Temperature + recent deaths", "gbm_direct": "Machine-learning forecast", "dlnm_fc": "Statistical forecast"}
M = pd.read_csv(C / "p2_main_weekday.csv"); U = pd.read_csv(C / "p2_main_unmatched.csv"); g = lambda t, o, m: t[(t.outcome == o) & (t.method == m)].iloc[0]
W = pd.read_csv(C / "p2_weekday_pattern.csv"); w("weekday", [f"{r.weekday} & {n(r.deaths_vs_expected_pct, '{:+.1f}')} & {n(r.expected_vs_mean_pct, '{:+.1f}') if abs(r.expected_vs_mean_pct) >= .05 else '0.0'} \\\\" for r in W.itertuples()])
w("main", [f"{NM[m]} & {ci(g(M, 'excess', m))} & {'--' if m == 'official' else ci(g(M, 'excess', m), 'd', 'dlo', 'dhi', '{:.2f}')} & {ci(g(M, 'an_heat_obs', m))} & {ci(g(M, 'ex_3', m))} & {ci(g(U, 'excess', m))} \\\\" for m in NM])
w("ratios", [f"{NM[m]} & {ci(g(M, 'excess', m), 'r', 'rlo', 'rhi', '{:.2f}')} & {ci(g(M, 'an_heat_obs', m), 'r', 'rlo', 'rhi', '{:.2f}')} & {ci(g(U, 'excess', m), 'r', 'rlo', 'rhi', '{:.2f}')} & {ci(g(U, 'an_heat_obs', m), 'r', 'rlo', 'rhi', '{:.2f}')} \\\\" for m in ("gbm_direct", "dlnm_fc")])
# ---- the same comparison under other assumptions
N = pd.read_csv(C / "p2_main_no2023.csv"); Y = pd.read_csv(C / "p2_main_by_summer.csv"); V = pd.read_csv(C / "p2_other_alerts.csv"); X = pd.read_csv(C / "p2_corrected_other_sources.csv")


def row(lab, t, ex="excess"):
    o, f, h = g(t, ex, "official"), g(t, ex, "dlnm_fc"), g(t, "an_heat_obs", "dlnm_fc"); return f"{lab} & {int(o.days):,} & {n(o.v)} & {n(f.v)} & {ci(f, 'd', 'dlo', 'dhi', '{:.2f}')} & {ci(h, 'r', 'rlo', 'rhi', '{:.2f}')} \\\\"


R = ["\\multicolumn{6}{@{}l}{\\emph{Day of the week matched}} \\\\", row("Main comparison", M), row("Without 2023", N)] + [row(f"Summer of {y}", Y[Y.summer == y]) for y in (2023, 2024, 2025, 2026)]
R += [row(l, V[V.rule == k]) for k, l in (("2026 thresholds, observed weather", "Alerts from observed weather"), ("2026 thresholds, observed weather at station level", "\\quad raised to the level of the stations"), ("previous thresholds, observed weather, 2023-2025", "Alerts from observed weather, earlier thresholds, 2023--2025"), ("previous thresholds, observed weather at station level, 2023-2025", "\\quad raised to the level of the stations"))]
R += ["\\multicolumn{6}{@{}l}{\\emph{Day of the week not matched; expected deaths corrected for it}} \\\\"] + [row(l, X[X.source == k], "exw") for k, l in (("tigge", "Weather forecasts"), ("perfect", "Observed weather, all days"), ("tigge_lag60", "Weather forecasts, death counts 60 days old"))]
R += ["\\multicolumn{6}{@{}l}{\\emph{Day of the week ignored}} \\\\", row("Weather forecasts", U)]; w("variants", R)
S = pd.read_csv(C / "p2_split_weekday.csv"); w("split", [f"{l} & {int(g(S, 'excess', m).days)} & {ci(g(S, 'excess', m))} & {ci(g(S, 'ex_3', m))} & {ci(g(S, 'an_heat_obs', m))} \\\\" for m, l in (("both", "Chosen by both"), ("official only", "Official rule only"), ("forecast only", "Forecast only"))])
H = pd.read_csv(C / "p2_hot_auc_weekday.csv"); HH = pd.read_csv(C / "p2_hot_halves_weekday.csv"); a = lambda p, m: H[(H.pairs == p) & (H.score == m)].iloc[0]; hh = lambda o, m: HH[(HH.outcome == o) & (HH.ranked_by == m)].iloc[0]
w("hot", [f"{NM[m]} & {ci(a('same weekday', m), 'auc', f='{:.2f}')} & {ci(a('same weekday and province', m), 'auc', f='{:.2f}')} & {ci(hh('excess', m), 'd', 'dlo', 'dhi')} & {ci(hh('ex_3', m), 'd', 'dlo', 'dhi')} & {ci(hh('an_heat_obs', m), 'd', 'dlo', 'dhi')} \\\\" for m in ("dlnm_fc", "gbm_direct", "marg90", "clim")])
P = pd.read_csv(C / "p2_prospective.csv"); w("prospective", [f"{NM[m]} & {int(g(P, 'excess', m).days)} & {ci(g(P, 'exw', m))} & {ci(g(P, 'ex_3', m))} & {ci(g(P, 'an_heat_obs', m))} & {n(g(P, 'base', m).v)} & {n(100 * g(P, 'exw', m).v / g(P, 'base', m).v)} \\\\" for m in ("official", "gbm_direct", "dlnm_fc")])
Q = pd.read_csv(C / "p2_recalibration.csv"); w("recal", [f"{NM[r.model]} & {r.version} & {r.slope:.2f} & {r.brier:.4f} & {r.n_p40} & {100 * r.mean_p_p40:.0f} & {100 * r.share_events_p40:.0f} \\\\" for r in Q.itertuples()])
# ---- data of figures 1, 3 and 4
L = pd.read_parquet(C / "l3_work.parquet"); G2 = ["prov", "season", "dow"]; k = L[L.official].groupby(G2).size(); ch = pd.concat([q.sort_values("dlnm_fc", ascending=False, kind="stable").head(k[i]) for i, q in L.groupby(G2) if i in k.index])
z = L[(L.prov == 50) & (L.season == 2025)].sort_values("date"); z = pd.DataFrame({"date": z.date.dt.strftime("%Y-%m-%d"), "tmax": z.tmax, "probability": z.dlnm_fc, "deaths": z.y, "expected": z.base, "excess": z.excess, "official": z.official.astype(int), "forecast": z.date.isin(ch[(ch.prov == 50) & (ch.season == 2025)].date).astype(int)}).round(3)
old = pd.read_csv(D / "fig1_zaragoza_summer2025.csv"); assert (old.date.to_numpy() == z.date.to_numpy()).all() and np.allclose(old.probability, z.probability, atol=.002) and (old.official.to_numpy() == z.official.to_numpy()).all(); z.to_csv(D / "fig1_zaragoza_summer2025.csv", index=False)
print(z[(z.official + z.forecast) > 0].to_string(), "\nofficial", z[z.official == 1].excess.mean().round(2), "forecast", z[z.forecast == 1].excess.mean().round(2))
F = []
for m, l, kd in (("official", "Official threshold", "rule"), ("marg90", "The hottest days", "simple"), ("clim", "Recent deaths\nand season", "simple"), ("tl", "Temperature and\nrecent deaths", "simple"), ("gbm_direct", "Forecast of deaths\n(machine learning)", "forecast"), ("dlnm_fc", "Forecast of deaths\n(statistical)", "forecast")):
    r = {"label": l, "kind": kd}
    for c, o in (("excess", "excess"), ("excess3", "ex_3"), ("heat", "an_heat_obs")): q = g(M, o, m); r |= {c: q.v, c + "_lo": q.lo, c + "_hi": q.hi}
    r["excess_weekday_not_matched"] = g(U, "excess", m).v; F.append(r)
F = pd.DataFrame(F).round(3); F.to_csv(D / "fig3_deaths_per_alert_day.csv", index=False); print(F.to_string())
r = [(l, int(g(S, "excess", m).days), *[x for o in ("excess", "an_heat_obs") for x in g(S, o, m)[["v", "lo", "hi"]]]) for m, l in (("both", "Chosen by both"), ("official only", "Official rule only"), ("forecast only", "Forecast only"))]
pd.DataFrame(r, columns=["days", "n", "excess", "excess_lo", "excess_hi", "heat", "heat_lo", "heat_hi"]).round(2).to_csv(D / "fig4_official_days_split.csv", index=False)
r = [(l, *hh("excess", m)[["d", "dlo", "dhi"]], hh("an_heat_obs", m).d) for m, l in (("dlnm_fc", "forecast of deaths"), ("marg90", "temperature"))]; q = pd.DataFrame(r, columns=["ranked_by", "excess_diff", "lo", "hi", "heat_diff"]).round(3); q.to_csv(D / "fig4_hot_days.csv", index=False); print(q)
u = L[L.official].blk.nunique(); print("weeks with official alert days", u, "weeks with any chosen day", pd.concat([L[L.official], ch]).blk.nunique())
