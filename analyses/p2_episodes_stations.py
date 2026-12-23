"""Paper 2: tables gen/p2_stations.tex and gen/p2_episodes.tex, and the heat-wave AUCs (four outcomes; provinces resampled).

Usage: python p2_episodes_stations.py OUTPUTS
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

C = V = Path(sys.argv[1]); G = Path(__file__).resolve().parent / "gen"; G.mkdir(exist_ok=True)
ss = pd.read_parquet(C / "zones/station_rule_summary.parquet")
ep = pd.read_parquet(V / "epi/episodes.parquet"); ed = pd.read_parquet(V / "epi/episode_days.parquet"); ef = pd.read_parquet(V / "epi/episode_forecasts.parquet")
names = {"official": "Official threshold", "prealert": "Pre-alert tier (risk 1.20)", "alert": "Alert tier (risk 1.40)", "p95": "Zone P95"}


def nf(x, fmt):
    s = fmt.format(x)
    return s.replace("-", "$-$", 1) if s.startswith("-") else s



# ---- station rules
L = []
for unit in ["Spain", "Basque Country"]:
    for per in ["train", "test"]:
        x = ss[(ss.unit == unit) & (ss.period == per) & (ss["mode"] == "half")].set_index("rule")
        for rule in ["official", "p95", "prealert", "alert"]:
            r = x.loc[rule]
            L.append(f"{unit} & {'2015--2019' if per == 'train' else '2023--2026'} & {names[rule]} & {r.alert_days_per_season_median:.1f} & "
                     f"{100*r.share_heat_an_pooled:.0f} & {r.oe_alert_median:.2f} \\\\")
(G / "p2_stations.tex").write_text("\n".join(L) + "\n")

# ---- heat waves: same window for AN, episode AUC
win = ed.merge(ep[["episode", "start", "end"]], on="episode")
win = win[(win.date >= win.start) & (win.date <= win.end + pd.Timedelta(days=7))]
aw = win.groupby("episode")[["heat_an", "heat_an_lo", "heat_an_hi"]].sum().add_suffix("_w")
fc = ef[ef.leads == "1-3"].pivot_table(index="episode", columns="model", values="max_p_high")
d = ep.set_index("episode").join(fc, how="inner")
d = d[(d.year >= 2023)].dropna(subset=["dlnm_fc", "oe"])
d["sig"] = d.oe_lo > 1


def auc(y, s):
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


d["oe110"], d["oe120"] = d.oe >= 1.10, d.oe >= 1.20
d["top_third_in_prov"] = d.groupby("prov").oe.rank(pct=True) > 2 / 3
rng = np.random.default_rng(1); provs = d.prov.unique(); by = {p: g for p, g in d.groupby("prov")}
boot = [pd.concat([by[p] for p in rng.choice(provs, len(provs))]) for _ in range(2000)]
for o in ("sig", "oe110", "oe120", "top_third_in_prov"):
    est = {m: auc(d[o].values, d[m].values) for m in ("dlnm_fc", "clim")}; bs = np.array([[auc(q[o].values, q[m].values) for m in est] for q in boot if q[o].nunique() == 2])
    print(o, int(d[o].sum()), "of", len(d), {m: (round(v, 3), *np.percentile(bs[:, i], [2.5, 97.5]).round(3)) for i, (m, v) in enumerate(est.items())},
          "difference", round(est["dlnm_fc"] - est["clim"], 3), np.percentile(bs[:, 0] - bs[:, 1], [2.5, 97.5]).round(3))
E = ep[ep.prov.isin([1, 20, 48]) & (ep.year >= 2022) & (ep.deaths_obs > 0)].set_index("episode").join(aw).join(fc).reset_index().sort_values(["prov", "start"])
L = []
for _, r in E.iterrows():
    dates = (f"{r.start.day}--{r.end.day} {r.end:%b %Y}" if r.start.month == r.end.month else f"{r.start.day} {r.start:%b}--{r.end.day} {r.end:%b %Y}")
    p = "--" if pd.isna(r.dlnm_fc) else f"{100*r.dlnm_fc:.0f}"
    pc = "--" if pd.isna(r.clim) else f"{100*r.clim:.0f}"
    ex = round(r.excess)
    L.append(f"{r.province} & {dates} & {r.days} & {r.tmax_peak:.1f} & {r.deaths_obs:.0f} & {r.deaths_expected:.0f} & {nf(ex, '{:.0f}') if ex else '0'} & "
             f"{r.oe:.2f} ({r.oe_lo:.2f}--{r.oe_hi:.2f}) & {r.heat_an:.0f} & {r.heat_an_w:.0f} ({r.heat_an_lo_w:.0f}--{r.heat_an_hi_w:.0f}) & {p} & {pc} \\\\")
(G / "p2_episodes.tex").write_text("\n".join(L) + "\n")

print("done")
