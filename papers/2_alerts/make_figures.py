"""Draws the four figures of paper 2 from the small tables in data/.  Usage: python make_figures.py"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared"))
from plain_style import COLD, GREY, HEAT, INK, LIGHT, PURPLE, plt, save  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402
D, F = HERE / "data", HERE / "figures"


def fig1():
    d = pd.read_csv(D / "fig1_zaragoza_summer2025.csv", parse_dates=["date"]); o, f = d.official == 1, d.forecast == 1; x = np.arange(len(d))
    fig, ax = plt.subplots(3, 1, figsize=(7.2, 4.9), sharex=True, gridspec_kw={"hspace": 0.5})
    bg = lambda a: [a.axvspan(i - 0.5, i + 0.5, color="#EDE9FE", lw=0, zorder=0) for i in x[(o & f)]]
    [bg(a) for a in ax]
    a = ax[0]; a.plot(x, d.tmax, "-", color=LIGHT, lw=1, zorder=1); a.plot(x[~o], d.tmax[~o], "o", color="#9A9994", ms=4); a.plot(x[o], d.tmax[o], "s", color=INK, ms=6, label="official alert days"); a.set_ylabel("Maximum (°C)"); a.set_ylim(18, 45); th = d.date.dt.dayofweek.to_numpy() == 3; a.set_title(f"a  The official rule chose {(o & th).sum()} Thursdays and {(o & ~th).sum()} Sundays (black squares) as alert days")
    a = ax[1]; a.bar(x[~f], 100 * d.probability[~f], 0.7, color=LIGHT); a.bar(x[f], 100 * d.probability[f], 0.7, color=HEAT, label="x"); a.set_ylabel("Probability (%)"); a.set_ylim(0, 100); th = d.date.dt.dayofweek.to_numpy() == 3; a.set_title("b  The forecast of deaths chose the days with its highest probabilities (orange)")
    [a.text(i, 4, "Thu" if th[i] else "Sun", ha="center", va="bottom", rotation=90, fontsize=7, color="white") for i in x[f]]
    a = ax[2]; col = np.where(o & f, PURPLE, np.where(o, INK, np.where(f, HEAT, LIGHT))); a.bar(x, d.excess, 0.7, color=col); a.axhline(0, color=INK, lw=0.7); a.set_ylabel("Deaths above\nexpected"); a.set_title("c  What happened: deaths that day minus the deaths expected")
    for c, l in ((PURPLE, "chosen by both"), (INK, "official rule only"), (HEAT, "forecast only"), (LIGHT, "neither")):
        a.bar(0, 0, color=c, label=l)
    lo, hi = d.excess.min(), d.excess.max(); a.set_ylim(lo - 2, hi + 3); h, l = a.get_legend_handles_labels(); a.legend(h, l, loc="upper right", ncol=1, bbox_to_anchor=(1.0, 1.12), labelspacing=0.25)
    k = [i for i in x if i == 0 or d.date[i].month != d.date[i - 1].month]; a.set_xticks(k); a.set_xticklabels([d.date[i].strftime("%B") for i in k], ha="left"); a.set_xlim(-0.6, len(d) - 0.4); a.set_xlabel("Thursdays and Sundays of June to September 2025 (the days with a forecast issued 3 days before)")
    save(fig, F, "fig1_how_the_comparison_works")


def fig2():
    r = pd.read_csv(D / "fig2_risk_levels.csv"); g = pd.read_csv(D / "fig2_zone_gaps.csv").gap_risk_1_20; un = g.isna().sum(); g = g.dropna()
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"wspace": 0.32}); a = ax[0]
    a.bar(range(5), r.pct_zones, 0.62, color=[HEAT if v >= 50 else "#EBA37C" for v in r.pct_zones]); [a.text(i, v + 2, f"{v:.0f}%", ha="center", fontsize=8) for i, v in enumerate(r.pct_zones)]
    a.axhline(50, color=GREY, lw=0.8, ls="--"); a.set_xticks(range(5)); a.set_xticklabels([f"+{v}%" for v in r.extra_risk_pct]); a.set_ylim(0, 100); a.set_ylabel("Alert zones (%)"); a.texts[2].set_position((2, 52.5)); a.texts[2].set_bbox({"fc": "white", "ec": "none", "pad": 0.5}); a.set_xlabel("Rise in the risk of death"); a.set_title("a  Zones where risk has already risen\n    this much at the official threshold")
    a = ax[1]; b = np.arange(-6, 8.1, 1); n, _, p = a.hist(np.clip(g, -5.9, 7.9), b, color="#EBA37C", edgecolor="white"); a.axvline(0, color=INK, lw=0.9)
    a.set_xticks(range(-6, 9, 2)); a.set_ylim(0, n.max() * 1.32); a.text(-0.25, n.max() * 1.24, "threshold comes\nbefore the +20%", ha="right", va="center", fontsize=7.4, color=GREY); a.text(0.25, n.max() * 1.24, "threshold comes\nafter the +20%", va="center", fontsize=7.4, color=GREY)
    a.set_xlabel(f"Official threshold minus the temperature\nwhere risk is 20% higher (°C)"); a.set_ylabel("Alert zones"); a.set_title(f"b  Zone by zone, the two can differ\n    by several degrees")
    save(fig, F, "fig2_thresholds")


def fig3():
    d = pd.read_csv(D / "fig3_deaths_per_alert_day.csv"); y = -np.arange(len(d)); col = [INK if k == "rule" else GREY if k == "simple" else HEAT for k in d.kind]
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 3.1), sharey=True, gridspec_kw={"wspace": 0.12})
    for a, k, t, hi, l in ((ax[0], "excess", "a  Above expected:\n    alert day", 4.4, "Deaths per alert day"), (ax[1], "excess3", "b  Above expected: alert\n    day and next two", 13.2, "Deaths per alert"), (ax[2], "heat", "c  Due to heat\n    (calculated)", 10.0, "Deaths per alert day")):
        a.barh(y, d[k], 0.6, color=col, alpha=0.9); a.hlines(y, d[k + "_lo"], d[k + "_hi"], color="#8A8A86", lw=1.3); [a.text(hi * 0.985, j, f"{v:.1f}".replace("-", "\u2212"), ha="right", va="center", fontsize=8.2, fontweight="bold", color=c) for j, v, c in zip(y, d[k], col)]
        a.set_xlim(min(-0.05 * hi, d[k + "_lo"].min() * 1.12), hi); a.set_ylim(-5.6, 0.95 if k != "excess" else 0.95); a.set_title(t); a.set_xlabel(l); a.axvline(0, color=INK, lw=0.7)
    q = d.excess_weekday_not_matched; ax[0].plot(q[1:], y[1:], "D", ms=4.2, mfc="white", mec=INK, mew=0.9, zorder=5); ax[0].plot([0.14], [0.68], "D", ms=4.2, mfc="white", mec=INK, mew=0.9); ax[0].text(0.36, 0.68, "if weekday ignored", va="center", fontsize=7.2, color=INK)
    ax[0].set_yticks(y); ax[0].set_yticklabels(d.label); [a.tick_params(left=False) for a in ax[1:]]
    save(fig, F, "fig3_main_result")


def fig4():
    s = pd.read_csv(D / "fig4_official_days_split.csv"); h = pd.read_csv(D / "fig4_hot_days.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"wspace": 0.42, "width_ratios": [1.15, 1]}); a = ax[0]
    for i, (k, c, l) in enumerate((("excess", PURPLE, "above expected (observed)"), ("heat", HEAT, "due to heat (calculated)"))):
        x = np.arange(2) + (i - 0.5) * 0.36; q = s.iloc[:2]; a.bar(x, q[k], 0.34, color=c, label=l); a.vlines(x, q[k + "_lo"], q[k + "_hi"], color=INK, lw=0.9); [a.text(u + 0.03, w + 0.25, f"{v:.1f}", ha="center", fontsize=8) for u, v, w in zip(x, q[k], q[k + "_hi"])]
    a.axhline(0, color=INK, lw=0.7); a.set_xticks([0, 1]); a.set_xticklabels([f"Forecast also\nchose the day ({s.n[0]} days)", f"Forecast did not\nchoose it ({s.n[1]} days)"]); a.set_ylim(-1, 12); a.legend(loc="upper right"); a.set_ylabel("Deaths per alert day"); a.set_title("a  Days the official rule chose")
    a = ax[1]; x = np.arange(2); a.bar(x, h.excess_diff, 0.5, color=[PURPLE, LIGHT]); a.vlines(x, h.lo, h.hi, color=INK, lw=0.9); [a.text(u, w + 0.12, f"+{v:.1f}", ha="center", fontsize=8) for u, v, w in zip(x, h.excess_diff, h.hi)]
    a.set_xticks(x); a.set_xticklabels(["by the forecast\nof deaths", "by temperature"]); a.set_ylim(0, 4.6); a.set_ylabel("Extra deaths per day"); a.set_title("b  All hot days: extra deaths in the\n    upper half of the ranking")
    save(fig, F, "fig4_which_hot_days")


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4):
        f(); print(f.__name__, "drawn")
