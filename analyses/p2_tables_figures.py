"""Paper 2: tables (gen/p2_*.tex) and supplementary figures (figs/) from the outputs of the pipeline.

Usage: python p2_revision.py OUTPUTS INPUTS CACHE
  OUTPUTS  outputs/ of a complete run
  INPUTS   inputs/ of this repository (official thresholds and alert counts of the Ministry of Health)
  CACHE    folder with the files written by p2_extra_analyses.py, and lead3_days.parquet
Intervals: 2,000 resamples of calendar weeks, all provinces together.
"""
import re
import sys
import unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

V4 = V3 = V0 = Path(sys.argv[1]); INP, CA = Path(sys.argv[2]), Path(sys.argv[3])
HERE = Path(__file__).resolve().parent
G, F = HERE / "gen", HERE / "figs"
G.mkdir(exist_ok=True); F.mkdir(exist_ok=True)
rng = np.random.default_rng(20251021)
rb = pd.read_parquet(V4 / "zones/rule_boot_block.parquet")
rd = pd.read_parquet(V4 / "zones/rule_boot_block_diff.parquet")
bb = pd.read_parquet(V4 / "forecast/decision_budget_block.parquet")
bd = pd.read_parquet(V4 / "forecast/decision_budget_days.parquet")
zl = pd.read_parquet(V4 / "zones/zone_tier_levels.parquet")
zt = pd.read_parquet(V0 / "zones/zone_tiers.parquet")
st = pd.read_parquet(V3 / "zones/station_zone_tiers.parquet")
sa = pd.read_parquet(V3 / "zones/station_agreement.parquet")
ss = pd.read_parquet(V3 / "zones/station_rule_summary.parquet")
rs = pd.read_parquet(V0 / "zones/rule_summary.parquet")
sc = pd.read_parquet(V0 / "forecast/decision_scores.parquet")
dec = pd.read_csv(CA / "p2_budget_decomp.csv").set_index("m")
met = pd.read_csv(CA / "p2_metrics.csv")
hot = pd.read_csv(CA / "p2_hotdays.csv")
L3 = pd.read_parquet(CA / "lead3_days.parquet")
OUT = {}


def nf(x, fmt="{:.2f}"):
    s = fmt.format(x)
    if float(s.replace(",", "")) == 0:
        s = s.lstrip("-")
    return s.replace("-", "$-$", 1) if s.startswith("-") else s


def ci(v, lo, hi, fmt="{:.2f}", k=1):
    if pd.isna(v):
        return "--"
    a, b, c = (nf(k * q, fmt) for q in (v, lo, hi))
    return f"{a} ({b} to {c})" if "$-$" in b + c else f"{a} ({b}--{c})"


def f1(x):
    return "--" if pd.isna(x) else nf(x, "{:.1f}")


def write(name, rows):
    (G / f"{name}.tex").write_text("\n".join(rows) + "\n")


def key(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub("[^a-z]", "", s)
    return {"malagaronda": "ronda", "pirienodelleida": "pirineodelleida", "sursalamanca": "surdesalamanca",
            "valledelalmanzoraylosvelez": "valledealmanzoraylosvelez", "valledelguadalquivirdejaen": "valledeguadalquivirdejaen"}.get(s, s)


# ------------------------------------------------------------------ official annexes and 2025 alerts, matched to zones
ann = pd.read_csv(INP / "official_annex_2026_percentiles.csv", sep=";", decimal=",", comment="#")
prev = pd.read_csv(INP / "official_annex_previous.csv", sep=";", decimal=",", comment="#")
al = pd.read_csv(INP / "official_alerts_2025.csv", sep=";", comment="#").fillna({"n1": 0, "n2": 0, "n3": 0})  # blank = never activated
Z = zt[["zone_code", "prov", "province", "zone_name", "pop", "official", "pct_official"]].copy()
Z["k"] = Z.zone_name.map(key)
for d in (ann, prev, al):
    d["k"] = d.zone.map(key)
assert Z.k.is_unique and all(set(d.k) == set(Z.k) for d in (ann, prev, al)), "zone names do not match"
Z = (Z.merge(ann[["k", "thr", "pct"]], on="k").merge(prev[["k", "thr"]].rename(columns={"thr": "thr_prev"}), on="k")
      .merge(al[["k", "n1", "n2", "n3"]], on="k").merge(st[["zone_code", "pct_official"]].rename(columns={"pct_official": "pct_station"}), on="zone_code", how="left")
      .merge(sa[["zone_code", "mean_diff_era5_minus_station", "n_stations"]], on="zone_code", how="left"))
assert (Z.thr - Z.official).abs().max() < 0.051, "2026 thresholds differ from the pipeline's"
print("2026 minus previous threshold: mean abs %.2f, zones changed %d" % ((Z.thr - Z.thr_prev).abs().mean(), ((Z.thr - Z.thr_prev).abs() > 0.05).sum()))
zd = pd.read_parquet(V0 / "zones/zone_daily.parquet", columns=["zone_code", "date", "tmax"])
zd = zd[(zd.date >= "2025-05-16") & (zd.date <= "2025-10-02")].pivot(index="date", columns="zone_code", values="tmax")


def plan_days(thr, shift):
    x = zd[Z.zone_code].to_numpy() + np.asarray(shift)
    e = np.clip(x - np.asarray(thr), 0, None); e = np.nan_to_num(e)
    s = e.copy(); s[:-1] += e[1:]; s[:-2] += e[2:]
    s = s[:138]
    return (s > 0).sum(0), (s > 3.5).sum(0), (s > 7).sum(0)


bias = -Z.mean_diff_era5_minus_station.fillna(Z.mean_diff_era5_minus_station.median())
act = (Z.n1 + Z.n2 + Z.n3, Z.n2 + Z.n3, Z.n3)
rows = [("Issued (Ministry of Health)", *[int(a.sum()) for a in act], None, None)]
for lab, thr, sh in [("Rebuilt, 2025 thresholds, ERA5-Land", Z.thr_prev, 0 * bias), ("Rebuilt, 2025 thresholds, ERA5-Land shifted to station level", Z.thr_prev, bias),
                     ("Rebuilt, 2026 thresholds, ERA5-Land", Z.thr, 0 * bias), ("Rebuilt, 2026 thresholds, ERA5-Land shifted to station level", Z.thr, bias)]:
    r = plan_days(thr, sh)
    rows.append((lab, *[int(v.sum()) for v in r], spearmanr(r[0], act[0])[0], float(np.median(np.abs(r[0] - act[0])))))
    if lab.startswith("Rebuilt, 2025") and "shifted" in lab:
        Z["rebuilt"] = r[0]
Z["issued"] = act[0]
write("p2_alerts2025", [f"{a} & {b:,} & {c:,} & {d:,} & {'--' if e is None else f'{e:.2f}'} & {'--' if f is None else f'{f:.0f}'} \\\\" for a, b, c, d, e, f in rows])
print(*rows, sep="\n")

# ------------------------------------------------------------------ gap by risk level
rows = []; gap = {}
for r in (110, 115, 120, 125, 130):
    cells = [f"{r/100:.2f}"]
    for s in ("station", "era5"):
        q = zl[zl.series == s]; g = (q.official - q[f"rr{r}"]).dropna()
        gap[(s, r)] = (g.median(), g.quantile(.25), g.quantile(.75))
        cells += [f"{len(g)}/{len(q)}", f"{nf(g.median(), '{:.1f}')} ({nf(g.quantile(.25), '{:.1f}')} to {nf(g.quantile(.75), '{:.1f}')})", f"{100*(g > 0).sum()/len(q):.0f}"]
    rows.append(" & ".join(cells) + " \\\\")
write("p2_gaps", rows); print(*rows, sep="\n")

# ------------------------------------------------------------------ placement
E = rs[(rs.period == "test") & (rs.unit == "Spain") & (rs["mode"] == "half")].set_index("rule")
S = ss[(ss.period == "test") & (ss.unit == "Spain") & (ss["mode"] == "half")].set_index("rule")
c5 = lambda c: 100 * (Z[c] - Z.pct).abs().le(5).sum() / Z[c].notna().sum()
print("pct: station-official", (Z.pct_station - Z.pct).describe()[["25%", "50%", "75%"]].round(2).to_dict(), "era5-official", (Z.pct_official - Z.pct).describe()[["25%", "50%", "75%"]].round(2).to_dict(), "rho", round(spearmanr(Z.pct_station, Z.pct, nan_policy="omit")[0], 2))
rows = [("Zones with a temperature series", f"{len(zt)}", f"{len(st)}"),
        ("Percentile of the official threshold in our series (median)$^{a}$", f1(zt.pct_official.median()), f1(st.pct_official.median())),
        ("\\quad minus the percentile published by the Ministry (median)", nf((Z.pct_official - Z.pct).median(), "{:+.1f}").replace("+", "$+$"), nf((Z.pct_station - Z.pct).median(), "{:+.1f}").replace("+", "$+$")),
        ("\\quad zones within 5 points of the published percentile (\\%)", f"{c5('pct_official'):.0f}", f"{c5('pct_station'):.0f}"),
        ("Pre-alert tier (risk 1.20) reached (zones)", f"{zt.prealert.notna().sum()}", f"{st.prealert.notna().sum()}"),
        ("Pre-alert tier below official threshold (zones)", f"{(zt.prealert < zt.official).sum()}", f"{(st.prealert < st.official).sum()}"),
        ("Official alert days per season, 2023--2026 (median province)", f1(E.loc["official", "alert_days_per_season_median"]), f1(S.loc["official", "alert_days_per_season_median"])),
        ("Share of heat-attributable deaths on official alert days (\\%, median province)", f"{100*E.loc['official','share_heat_an_median']:.0f}", f"{100*S.loc['official','share_heat_an_median']:.0f}")]
write("p2_placement", [" & ".join(r) + " \\\\" for r in rows])

# ------------------------------------------------------------------ Basque zones and all station zones, with the published percentile
prov = Z.set_index("zone_code")
b = zt[zt.prov.isin([1, 20, 48])].merge(st[["zone_code", "pct_official", "prealert"]], on="zone_code", suffixes=("", "_st")).sort_values(["prov", "zone_code"])
write("p2_zone_basque", [f"{r.province} & {r.zone_name} & {r['pop']:,.0f} & {r.official:.1f} & {f1(prov.loc[r.zone_code].pct)} & {f1(r.pct_official_st)} & {f1(r.pct_official)} & {f1(r.prealert_st)} & {f1(r.prealert)} & "
                         f"{nf(prov.loc[r.zone_code].mean_diff_era5_minus_station, '{:.1f}')} & {int(prov.loc[r.zone_code].n_stations)} & {int(prov.loc[r.zone_code].issued)} \\\\" for _, r in b.iterrows()])
s2 = st.sort_values(["province", "zone_code"])
write("p2_station_tiers_all", [f"{r.province} & {r.zone_name} & {r.zone_code} & {r['pop']:,.0f} & {r.official:.1f} & {f1(prov.loc[r.zone_code].pct)} & {f1(r.pct_official)} & {f1(r.prealert)} & {f1(r.alert)} & {f1(r.p95)} \\\\" for _, r in s2.iterrows()])

# ------------------------------------------------------------------ rules
nm = {"official": "Official threshold", "p95": "Zone P95", "prealert": "Pre-alert tier (risk 1.20)", "alert": "Alert tier (risk 1.40)", "plan1": "Plan algorithm, level $\\geq$1", "plan2": "Plan algorithm, level $\\geq$2"}
sn = {"era5": "ERA5-Land", "station": "AEMET stations"}


def rules(unit, name, order):
    L = []
    for s in ("station", "era5"):
        L.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{sn[s]}}}}} \\\\")
        for r in order:
            g = rb[(rb.unit == unit) & (rb.period == "test") & (rb["mode"] == "half") & (rb.series == s) & (rb.rule == r)].set_index("metric")
            c = lambda m, fmt="{:.2f}", k=1: ci(g.loc[m].value, g.loc[m].lo, g.loc[m].hi, fmt, k)
            L.append(f"\\quad {nm[r]} & {c('days_per_season', '{:.1f}')} & {c('share_heat_an', '{:.0f}', 100)} & {c('oe')} & {c('excess_per_day')} \\\\")
    write(name, L); print(*L, sep="\n")


rules("Spain", "p2_rules", ["official", "p95", "prealert", "alert", "plan1", "plan2"])
rules("Basque Country", "p2_rules_basque", ["official", "p95", "prealert", "plan1"])
L = []
for unit in ("Spain", "Basque Country"):
    for s in ("station", "era5"):
        for mode, lab in (("half", "As issued"), ("equal_days", "Same number of days")):
            for a in ("prealert", "p95", "plan1") if mode == "equal_days" else ("prealert", "p95", "alert", "plan1", "plan2"):
                q = rd[(rd.unit == unit) & (rd.period == "test") & (rd["mode"] == mode) & (rd.series == s) & (rd.rule_a == a)].set_index("metric")
                if q.empty:
                    continue
                e, o = q.loc["excess_per_day"], q.loc["oe"]
                L.append(f"{unit} & {sn[s]} & {lab} & {nm[a]} & {ci(e['diff'], e.lo, e.hi)} & {ci(o['diff'], o.lo, o.hi, '{:.3f}')} \\\\")
write("p2_rulediff", L); print(*L, sep="\n")

# ------------------------------------------------------------------ sample flow of the fixed-budget analysis
L3["season"] = L3.date.dt.year
tg = bd[(bd.source == "tigge") & (bd.model == "rule_official")]
fl = pd.DataFrame({"ps": L3.groupby("season").prov.nunique(), "days": L3.groupby("season").size(), "kps": tg.groupby("season").prov.nunique(), "k": tg.groupby("season").size()})
fl.loc["Total"] = fl.sum()
write("p2_flow", [("\\midrule\n" if i == "Total" else "") + f"{i} & {int(r.ps)} & {int(r.days):,} & {int(r.kps)} & {int(r.ps - r.kps)} & {int(r.k)} \\\\" for i, r in fl.iterrows()]); print(fl)

# ------------------------------------------------------------------ forecast table
sp = bb[(bb.unit == "Spain") & (bb.period == "all")]


def B(src, m, stat):
    q = sp[(sp.source == src) & (sp.model == m) & (sp.stat == stat)]
    return "--" if q.empty else ci(q.value.iloc[0], q.lo.iloc[0], q.hi.iloc[0])


def M(ev, m, c):
    q = met[(met.event == ev) & (met.model == m)]
    if len(q):
        q = q.iloc[0]; return ci(q[c], q[c + "lo"], q[c + "hi"])
    q = sc[(sc.source == "tigge") & (sc.lead_group == "1-3") & (sc.event == ev) & (sc.unit == "Spain") & (sc.model == m)]
    return f"{q.auc.iloc[0]:.2f}" if c == "auc" and len(q) else "--"


D = lambda m: (ci(dec.loc[m].ex, dec.loc[m].exlo, dec.loc[m].exhi), ci(dec.loc[m].an, dec.loc[m].anlo, dec.loc[m].anhi))
L = []
for m, lab in [("rule_official", "Official threshold rule"), ("marg90", "Temperature only"), ("tl", "Temperature + recent level"), ("clim", "Recent level + season (climatology)"), ("gbm_direct", "LightGBM"), ("dlnm_fc", "DLNM"), ("best", "Best possible (hindsight)")]:
    if m in ("marg90", "tl"):
        e, a = D(m); L.append(f"{lab} & -- & -- & -- & {e} & -- & {a} \\\\")
    else:
        L.append(f"{lab} & {M('e2op', m, 'auc') if m != 'best' else '--'} & {M('e3', m, 'auc') if m != 'best' else '--'} & {B('perfect', m, 'excess_per_day')} & {B('tigge', m, 'excess_per_day')} & {B('tigge_lag60', m, 'excess_per_day')} & {B('tigge', m, 'heat_an_per_day')} \\\\")
write("p2_forecast", L); print(*L, sep="\n")
nb = {"dlnm_fc": "DLNM", "gbm_direct": "LightGBM", "clim": "Recent level + season"}
L = []
for ev, lab in (("e2op", "High-mortality day"), ("e3", "Alarm day")):
    for m in nb:
        q = met[(met.event == ev) & (met.model == m)].iloc[0]
        L.append(f"{lab if m == 'dlnm_fc' else ''} & {f'{100*q.base:.1f}' if m == 'dlnm_fc' else ''} & {nb[m]} & {ci(q.auc, q.auclo, q.auchi)} & {ci(q.ap, q.aplo, q.aphi)} & {ci(q.cslope, q.slo, q.shi)} \\\\")
write("p2_metrics", L)
hl = {"dlnm_fc": "DLNM", "gbm_direct": "LightGBM", "clim": "Recent level + season", "marg90": "Observed temperature", "tl": "Temperature + recent level"}
write("p2_hotdays", [f"{hl[r.score]} & {ci(r.auc, r.lo, r.hi)} & {ci(r.dex, r.dexlo, r.dexhi)} & {ci(r.dan, r.danlo, r.danhi)} \\\\" for _, r in hot[(hot.set == "Tmax>=P90") & (hot.score != "tl")].iterrows()])

# ------------------------------------------------------------------ official alert days that the forecast also chose, or not
t = bd[bd.source == "tigge"].copy(); t["blk"] = t.date.dt.isocalendar().year * 100 + t.date.dt.isocalendar().week
keyd = lambda d: set(zip(d.prov, d.date))
off, dl = t[t.model == "rule_official"], t[t.model == "dlnm_fc"]
ko, kd = keyd(off), keyd(dl)
grp = {"Chosen by both": off[[x in kd for x in zip(off.prov, off.date)]], "Official rule only": off[[x not in kd for x in zip(off.prov, off.date)]], "Forecast only": dl[[x not in ko for x in zip(dl.prov, dl.date)]]}
wk = np.sort(t.blk.unique()); idx = rng.integers(0, len(wk), (2000, len(wk))); W = np.zeros((2000, len(wk)))
for i in range(2000):
    W[i] = np.bincount(idx[i], minlength=len(wk))
SPL = {}
for g, d in grp.items():
    q = d.groupby("blk").agg(n=("excess", "size"), e=("excess", "sum"), a=("an_heat_obs", "sum")).reindex(wk, fill_value=0)
    n = W @ q.n.to_numpy(); v = {}
    for c in "ea":
        bt = (W @ q[c].to_numpy()) / n; v[c] = (q[c].sum() / q.n.sum(), *np.nanpercentile(bt, [2.5, 97.5]))
    SPL[g] = (len(d), v["e"], v["a"])
write("p2_split", [f"{g} & {n} & {ci(*e)} & {ci(*a)} \\\\" for g, (n, e, a) in SPL.items()]); print({k: [round(float(q), 2) for q in (*v[1], *v[2])] for k, v in SPL.items()})

# ================================================================== figures
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "savefig.bbox": "tight", "pdf.fonttype": 42, "axes.linewidth": 0.7})
ORG, GRY, PUR, BLU, INK, MUT = "#C2410C", "#5F6F7C", "#6D28D9", "#1D4ED8", "#111111", "#6B6B6B"


def let(ax, s, dx=-0.2):
    ax.text(dx, 1.05, s, transform=ax.transAxes, fontweight="bold", fontsize=9.5)


def out(fig, n):
    fig.savefig(F / f"{n}.pdf"); fig.savefig(F / f"{n}.png", dpi=200); plt.close(fig)


fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.75), gridspec_kw={"wspace": 0.45})
ax = axs[0]
for s, c, mk, dx in (("station", ORG, "D", -0.5), ("era5", GRY, "o", 0.5)):
    x = np.array([110, 115, 120, 125, 130]); y = np.array([gap[(s, r)] for r in x])
    ax.vlines(x / 100 + dx / 100, y[:, 1], y[:, 2], color=c, lw=1.2); ax.plot(x / 100 + dx / 100, y[:, 0], mk + "-", color=c, ms=4, lw=0.8, label=sn[s])
ax.axhline(0, color=MUT, lw=0.7, ls="--"); ax.set_ylim(-2, 7.6); ax.legend(loc="upper right")
ax.set_xticks([1.10, 1.15, 1.20, 1.25, 1.30]); ax.set_xlabel("Risk level defining the tier"); ax.set_ylabel("Official threshold minus tier (°C)")
ax.set_title("Gap by risk level"); let(ax, "a")
ax = axs[1]; bq = Z.prov.isin([1, 20, 48])
ax.plot([55, 100], [55, 100], color=MUT, lw=0.7, ls="--")
ax.scatter(Z.pct, Z.pct_official, s=9, color=GRY, alpha=0.65, lw=0, label="ERA5-Land"); ax.scatter(Z.pct, Z.pct_station, s=9, color=ORG, alpha=0.65, lw=0, marker="D", label="AEMET stations")
ax.scatter(Z.pct[bq], Z.pct_station[bq], s=26, facecolor="none", edgecolor=PUR, lw=1, marker="s", label="Basque zones (stations)")
ax.set_xlabel("Percentile published by the Ministry"); ax.set_ylabel("Percentile in our series"); ax.set_title("Stations match the plan better"); ax.set_ylim(70, 113); ax.set_xlim(76, 101); ax.set_yticks([70, 80, 90, 100]); ax.legend(loc="upper left", handletextpad=0.2, borderaxespad=0.1); let(ax, "b")
ax = axs[2]
ax.plot([0, 90], [0, 90], color=MUT, lw=0.7, ls="--"); ax.scatter(Z.issued[~bq], Z.rebuilt[~bq], s=9, color=GRY, alpha=0.65, lw=0, label="Alert zone"); ax.scatter(Z.issued[bq], Z.rebuilt[bq], s=26, facecolor="none", edgecolor=PUR, lw=1, marker="s", label="Basque zone")
mx = max(Z.issued.max(), Z.rebuilt.max()) + 3; ax.set_xlim(-2, mx); ax.set_ylim(-2, mx * 1.2); ax.legend(loc="upper left", handletextpad=0.2, borderaxespad=0.1)
ax.set_xlabel("Alert days issued, 2025"); ax.set_ylabel("Alert days rebuilt, 2025"); ax.set_title("Rebuilt and issued alerts"); let(ax, "c")
out(fig, "fig_p2_thresholds")

fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.4), gridspec_kw={"wspace": 0.62, "hspace": 0.55})
ax = axs[0, 0]; y = 0; yt = []
for a, lab in (("plan1", "Plan algorithm,\nlevel ≥1"), ("p95", "Zone P95"), ("prealert", "Pre-alert tier\n(risk 1.20)")):
    for s, c, mk, dy in (("station", ORG, "D", 0.13), ("era5", GRY, "o", -0.13)):
        q = rd[(rd.unit == "Spain") & (rd.period == "test") & (rd["mode"] == "equal_days") & (rd.series == s) & (rd.rule_a == a) & (rd.metric == "excess_per_day")].iloc[0]
        ax.plot([q.lo, q.hi], [y + dy] * 2, color=c, lw=1.3); ax.plot(q["diff"], y + dy, mk, color=c, ms=4.5, label=sn[s] if y == 0 else None)
    yt.append(lab); y += 1
ax.axvline(0, color=MUT, lw=0.7, ls="--"); ax.set_yticks(range(3)); ax.set_yticklabels(yt); ax.set_ylim(-0.5, 3.3); ax.legend(loc="upper left")
ax.set_xlabel("Excess deaths per alert day,\nminus official rule (same number of days)"); ax.set_title("Threshold rules pick similar days"); let(ax, "a", -0.42)
order = [("rule_official", "Official rule"), ("marg90", "Temperature only\n(observed)"), ("tl", "Temperature +\nrecent level"), ("clim", "Recent level\n+ season"), ("gbm_direct", "LightGBM"), ("dlnm_fc", "DLNM")]
for ax, stat, (c1, c2, c3), ttl, xl, l in ((axs[0, 1], "excess_per_day", ("ex", "exlo", "exhi"), "All-cause excess: forecasts lead", "Observed excess deaths per alert day", "b"), (axs[1, 0], "heat_an_per_day", ("an", "anlo", "anhi"), "Heat deaths: temperature leads", "Heat-attributable deaths per alert day (model)", "c")):
    for i, (m, lab) in enumerate(order[::-1]):
        if m in ("marg90", "tl"):
            v, lo, hi = dec.loc[m, [c1, c2, c3]]
        else:
            q = sp[(sp.source == "tigge") & (sp.model == m) & (sp.stat == stat)].iloc[0]; v, lo, hi = q.value, q.lo, q.hi
        c, mk = (ORG, "o") if m in ("dlnm_fc", "gbm_direct") else (INK, "s") if m == "rule_official" else (GRY, "o")
        ax.plot([lo, hi], [i, i], color=c, lw=1.4); ax.plot(v, i, mk, color=c, ms=5)
    ax.set_yticks(range(6)); ax.set_yticklabels([o[1] for o in order[::-1]]); ax.set_xlim(0, None); ax.set_xlabel(xl); ax.set_title(ttl); let(ax, l, -0.42)
ax = axs[1, 1]
for i, g in enumerate(list(SPL)[::-1]):
    for j, (c, mk, dy, lab) in enumerate(((ORG, "o", 0.13, "Observed excess"), (BLU, "^", -0.13, "Heat-attributable (model)"))):
        v, lo, hi = SPL[g][1 + j]; ax.plot([lo, hi], [i + dy] * 2, color=c, lw=1.4); ax.plot(v, i + dy, mk, color=c, ms=5, label=lab if i == 0 else None)
ax.axvline(0, color=MUT, lw=0.7, ls="--"); ax.set_yticks(range(3)); ax.set_yticklabels([f"{g.replace(' rule', ' rule' + chr(10)) if 'rule' in g else g}\n({SPL[g][0]} days)" for g in list(SPL)[::-1]]); ax.set_ylim(-0.5, 3.4); ax.legend(loc="upper right", borderaxespad=0)
ax.set_xlabel("Deaths per alert day"); ax.set_title("Which alert days had excess"); let(ax, "d", -0.42)
out(fig, "fig_p2_decisions")

rel = pd.read_parquet(V0 / "forecast/decision_reliability.parquet"); val = pd.read_parquet(V0 / "forecast/decision_value.parquet")
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw={"wspace": 0.42})
sty = {"dlnm_fc": ("DLNM", ORG, "o", "-"), "gbm_direct": ("LightGBM", BLU, "^", "-"), "clim": ("Recent level + season", GRY, "s", "-"), "rule_official": ("Official rule", INK, "", "--"), "rule_prealert": ("Pre-alert tier", MUT, "", ":")}
for ax, ev, ttl, l, lim in ((axs[0], "e2op", "High-mortality day", "a", 0.85), (axs[1], "e3", "Alarm day", "b", 0.85)):
    q = rel[(rel.source == "tigge") & (rel.lead_group == "1-3") & (rel.event == ev) & (rel.unit == "Spain") & (rel.n >= 30)]
    ax.plot([0, lim], [0, lim], color=MUT, lw=0.7, ls="--")
    for m in ("clim", "gbm_direct", "dlnm_fc"):
        g = q[q.model == m].sort_values("p_mean"); n, c, mk, _ = sty[m]
        ax.vlines(g.p_mean, g.obs_lo, g.obs_hi, color=c, lw=0.8); ax.plot(g.p_mean, g.obs_freq, mk + "-", color=c, ms=3.2, lw=1, label=n)
    ax.set_xlim(-0.02, lim); ax.set_ylim(-0.02, 1.0); ax.set_xlabel("Forecast probability"); ax.set_ylabel("Observed frequency"); ax.set_title(ttl); let(ax, l)
axs[0].legend(loc="upper left", borderaxespad=0.1)
ax = axs[2]; q = val[(val.source == "tigge") & (val.lead_group == "1-3") & (val.event == "e3") & (val.unit == "Spain")]
for m, (n, c, mk, ls) in sty.items():
    g = q[q.model == m].sort_values("alpha"); ax.plot(g.alpha, g.value.clip(lower=-0.2), color=c, ls=ls, lw=1.2, label=n)
ax.set_xscale("log"); ax.set_xlim(0.008, 0.5); ax.set_ylim(-0.2, 0.62); ax.axhline(0, color=INK, lw=0.6); ax.set_xticks([0.01, 0.03, 0.1, 0.3]); ax.set_xticklabels(["0.01", "0.03", "0.1", "0.3"]); ax.minorticks_off()
ax.set_xlabel("Cost of acting / loss avoided"); ax.set_ylabel("Relative economic value"); ax.set_title("Value, alarm days"); ax.legend(loc="upper right", borderaxespad=0.1); let(ax, "c")
out(fig, "fig_value")
print("done")
