"""Draws the five figures of paper 1 from the small tables in data/.  Usage: python make_figures.py"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared"))
from plain_style import COLD, GREY, HEAT, INK, LIGHT, PURPLE, plt, provinces, save  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
D, F = HERE / "data", HERE / "figures"


def fig1():
    d = pd.read_csv(D / "fig1_bizkaia_summer2025.csv", parse_dates=["date"]); c = pd.read_csv(D / "fig1_bizkaia_risk_curve.csv"); opt = 15.83
    e = d.loc[d.temperature.idxmax()]
    fig = plt.figure(figsize=(7.2, 5.3)); g = fig.add_gridspec(3, 2, width_ratios=[1.22, 1], height_ratios=[1, 1, 1], wspace=0.36, hspace=0.66)
    a = [fig.add_subplot(g[i, 0]) for i in range(3)]; b = fig.add_subplot(g[:2, 1]); t = fig.add_subplot(g[2, 1])
    a[0].plot(d.date, d.temperature, color=HEAT, lw=1.2); a[0].axhline(opt, color=GREY, lw=0.8, ls="--"); a[0].text(d.date.iloc[3], opt - 0.6, "fewest deaths at 15.8 °C", color=GREY, fontsize=7, va="top")
    a[0].set_ylim(11, 29); a[0].set_ylabel("°C"); a[0].set_title("a  Seen: mean temperature of each day")
    a[1].plot(d.date, d.deaths, "o", color=INK, ms=2.6); a[1].set_ylim(0, 44); a[1].set_ylabel("Deaths"); a[1].set_title("b  Seen: deaths each day, any cause")
    a[2].bar(d.date, d.heat_deaths, width=1, color=HEAT); a[2].set_ylim(0, 12.5); a[2].set_ylabel("Heat deaths"); a[2].set_title("d  Calculated: deaths due to heat each day")
    a[2].text(d.date.iloc[2], 9.6, f"Sum of the summer: {d.heat_deaths.sum():.0f}", fontsize=8, color=HEAT)
    for x in a:
        x.axvline(e.date, color=PURPLE, lw=0.8, ls=":"); x.xaxis.set_major_locator(mdates.MonthLocator()); x.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b")); x.set_xlim(d.date.iloc[0], d.date.iloc[-1])
    b.fill_between(c.temp, c.rr_lo, c.rr_hi, color=LIGHT, alpha=0.55, lw=0); b.plot(c.temp[c.temp <= opt], c.rr[c.temp <= opt], color=COLD, lw=1.8); b.plot(c.temp[c.temp >= opt], c.rr[c.temp >= opt], color=HEAT, lw=1.8)
    b.axhline(1, color=GREY, lw=0.7); b.plot(opt, 1, "o", color=INK, ms=5); b.annotate("fewest deaths:\noptimum temperature,\n15.8 °C", (opt, 1), (10.0, 1.40), fontsize=7.5, ha="center", arrowprops={"arrowstyle": "-", "lw": 0.7, "color": GREY})
    b.plot(e.temperature, e.relative_risk, "o", color=PURPLE, ms=5); b.annotate("15 August 2025:\n27.3 °C, risk 1.64", (e.temperature, e.relative_risk), (18.2, 1.78), fontsize=7.5, color=PURPLE, ha="center", arrowprops={"arrowstyle": "-", "lw": 0.7, "color": PURPLE})
    b.text(4.5, 1.20, "cold", color=COLD, fontsize=8); b.text(22.0, 1.05, "heat", color=HEAT, fontsize=8)
    b.set_xlim(2, 28.5); b.set_ylim(0.92, 2.05); b.set_yticks([1, 1.2, 1.4, 1.6, 1.8, 2.0]); b.set_xlabel("Temperature of the day (°C)"); b.set_ylabel("Relative risk of death\n(1 = same as at the optimum)"); b.set_title("c  Learned from all years: the risk curve")
    t.axis("off"); t.set_title("One day, step by step: 15 August", color=PURPLE)
    for i, (l, r) in enumerate((("Relative risk at 27.3 °C", "1.64"), ("Share due to heat: 0.64 / 1.64", "39%"), ("Mean deaths a day (22 days)", "27.6"), ("Heat deaths: 39% of 27.6", "10.8"))):
        t.text(0, 0.84 - 0.23 * i, l, transform=t.transAxes, fontsize=7.8, fontweight="bold" if i == 3 else "normal"); t.text(1.0, 0.84 - 0.23 * i, r, transform=t.transAxes, fontsize=7.8, ha="right", fontweight="bold" if i == 3 else "normal")
    save(fig, F, "fig1_how_it_works")


def fig2():
    m = pd.read_csv(D / "fig2_provinces.csv").set_index("prov"); y = pd.read_csv(D / "fig2_years.csv"); S = provinces()
    fig = plt.figure(figsize=(7.2, 5.1)); g = fig.add_gridspec(2, 2, height_ratios=[1.35, 1], hspace=0.28, wspace=0.05)
    for i, (col, ttl, cols, lv) in enumerate((("heat_pct_of_deaths", "a  Heat: % of all deaths", ["#FEE6D3", "#FDC49A", "#F59A5B", "#DB6A25", "#A23A07"], [0, 1, 2, 3, 4, 5]),
                                              ("cold_pct_of_deaths", "b  Cold: % of all deaths", ["#DCE9F5", "#B4D0EA", "#7FAEDA", "#4583BE", "#1A5590"], [1, 2, 3, 4, 5, 7]))):
        ax = fig.add_subplot(g[0, i]); cm, nm = ListedColormap(cols), BoundaryNorm(lv, 5)
        for p, rings in S.items():
            ax.add_collection(PolyCollection(rings, facecolor=cm(nm(m.loc[p, col])), edgecolor="white", lw=0.35))
        ax.plot([-13.1, -7.9, -7.9], [37.0, 37.0, 34.6], color=GREY, lw=0.6); ax.set_xlim(-13.3, 4.6); ax.set_ylim(34.4, 44.1); ax.set_aspect(1.3); ax.axis("off"); ax.set_title(ttl)
        for j in range(5):
            ax.add_patch(plt.Rectangle((1.2, 36.9 - 0.62 * j), 0.75, 0.5, color=cols[j])); ax.text(2.15, 37.15 - 0.62 * j, f"{lv[j]}–{lv[j+1]}%", fontsize=7, va="center")
    ax = fig.add_subplot(g[1, :]); yrs = sorted(y.period.unique()); pos = {v: i + (1.0 if v >= 2023 else 0) for i, v in enumerate(yrs)}
    for comp, col, dx in (("heat", HEAT, -0.2), ("cold", COLD, 0.2)):
        q = y[y.component == comp]; x = q.period.map(pos) + dx; ax.bar(x, q.an / 1e3, 0.38, color=col, label=comp.capitalize()); ax.vlines(x, q.an_lo / 1e3, q.an_hi / 1e3, color=INK, lw=0.8)
    ax.set_xticks([pos[v] for v in yrs]); ax.set_xticklabels([str(v) if v != 2026 else "2026\n(to 23 Aug)" for v in yrs]); ax.set_ylabel("Deaths (thousands)"); ax.set_title("c  Deaths associated with heat and cold in Spain, by year"); ax.set_ylim(0, 25); ax.legend(loc="upper right", ncol=2)
    ax.text((pos[2019] + pos[2023]) / 2, 1.2, "2020–2022\nnot used\n(COVID-19)", ha="center", fontsize=6.8, color=GREY)
    save(fig, F, "fig2_results")


def fig3():
    b = pd.read_csv(D / "fig3_kind_of_day.csv"); c = pd.read_csv(D / "fig3_optimum_curve.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.12, 1], "wspace": 0.3})
    cols = ["#FBC9A5", "#EE8A45", "#A23A07"]; a = ax[0]
    for row, k in ((1, "pct_of_days"), (0, "pct_of_heat_deaths")):
        x = 0
        for i, v in enumerate(b[k]):
            a.barh(row, v, left=x, height=0.5, color=cols[i]); w = x + v / 2
            if v > 10:
                a.text(w, row, f"{v:.0f}%", ha="center", va="center", fontsize=8, color="white" if i == 2 else INK)
            else:
                a.text(x + v / 2 + (5.5 if i == 2 else -2.5), row - 0.36, f"{v:.1f}%", ha="center", va="center", fontsize=8, color=cols[i])
            x += v
    a.set_yticks([1, 0]); a.set_yticklabels(["Share of\nall days", "Share of\nheat deaths"]); a.set_xlim(0, 104); a.set_ylim(-0.5, 2.35); a.set_xticks([]); a.spines["bottom"].set_visible(False); a.spines["left"].set_visible(False); a.tick_params(left=False)
    for i, l in enumerate(("Mildly warm: optimum to hottest 10%", "Hot: hottest 10% to 2.5%", "Very hot: hottest 2.5% (about 9 a year)")):
        a.add_patch(plt.Rectangle((0, 2.14 - 0.26 * i), 4, 0.17, color=cols[i])); a.text(6, 2.225 - 0.26 * i, l, fontsize=7.5, va="center")
    a.set_title("a  Which warm days bring the heat deaths")
    a = ax[1]; a.plot(c.pct, c.heat / 1e3, color=HEAT, lw=1.8); a.axhline(85.5, color=INK, lw=0.9, ls="--"); a.text(40.5, 87, "our estimate (each province's own optimum)", fontsize=7)
    for p, l, dx, dy in ((75, "65,000", 2, 1.5), (90, "33,000", 2, 1.5)):
        v = float(c.heat[c.pct == p].iloc[0]) / 1e3; a.plot(p, v, "o", color=HEAT, ms=5); a.text(p + dx, v + dy, l, fontsize=7.8, color=HEAT)
    a.set_ylim(0, 100); a.set_xlim(40, 97); a.set_xlabel("Where the optimum is placed\n(% of days that are cooler)"); a.set_ylabel("Heat deaths (thousands)"); a.set_title("b  The total depends on the optimum")
    save(fig, F, "fig3_what_the_number_depends_on")


def fig4():
    d = pd.read_csv(D / "fig4_other_weather.csv"); n = len(d)
    fig, ax = plt.subplots(figsize=(6.3, 4.4)); y = []; k = 0; prev = None
    for g in d.group:
        k += 1.75 if prev is not None and g != prev else 1 if prev is not None else 0; y.append(-k); prev = g
    d["y"] = y; col = {"measure": HEAT, "added": GREY, "event": PURPLE}
    for g in d.group.unique():
        q = d.y[d.group == g]; ax.plot([0, 0], [q.min() - 0.45, q.max() + 0.35], color=INK, lw=0.7)
    ax.text(62, 0.72, "Fit to the deaths:", fontsize=7.2, va="center", fontweight="bold")
    ax.hlines(d.y, d.lo, d.hi, color=d.group.map(col), lw=1.5); ax.scatter(d.est, d.y, color=d.group.map(col), s=22, zorder=3)
    ax.set_yticks(d.y); ax.set_yticklabels(d.label)
    for _, r in d.iterrows():
        ax.text(62, r.y, r.note if isinstance(r.note, str) else "", fontsize=7.2, va="center", ha="left", color=INK)
    for g, t in (("measure", "Heat, measured in six ways: a very hot day"), ("added", "Other factors, added to temperature: a typical change"), ("event", "Basque weather events, added to temperature: days with the event")):
        ax.text(-7, d.y[d.group == g].max() + 0.62, t, fontsize=7.6, fontweight="bold", color=col[g], va="center")
    ax.set_xlim(-8, 60); ax.set_ylim(d.y.min() - 0.6, 1.3); ax.set_xlabel("Change in deaths (%)"); ax.spines["left"].set_visible(False); ax.tick_params(left=False)
    save(fig, F, "fig4_other_weather")


def fig5():
    d = pd.read_csv(D / "fig5_known_answer.csv"); y = -np.arange(len(d))
    fig, ax = plt.subplots(figsize=(6.4, 3.0)); ax.axvspan(-10, 10, color=LIGHT, alpha=0.35, lw=0); ax.axvline(0, color=INK, lw=0.8)
    ax.hlines(y, 0, d.standard, color=HEAT, lw=1, alpha=0.6); ax.plot(d.standard, y, "o", color=HEAT, ms=6, label="Standard model (used in this paper)"); q = d.machine.notna(); ax.plot(d.machine[q], y[q], "D", color=COLD, ms=5, label="Machine learning (gradient-boosted trees)")
    ax.set_yticks(y); ax.set_yticklabels(d.label); ax.set_xlim(-27, 27); ax.set_ylim(y.min() - 0.6, 1.1); ax.set_xlabel("Error in the number of heat deaths (%)\ntoo few  ←   → too many")
    ax.text(29.5, 0.95, "95% interval\ncontains the\ntrue number", fontsize=7.2, ha="center", va="bottom")
    for i, v in enumerate(d.coverage):
        ax.text(29.5, y[i], f"{int(v + 0.5)}%", ha="center", va="center", fontsize=7.8)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, columnspacing=1.2, handletextpad=0.3); ax.spines["left"].set_visible(False); ax.tick_params(left=False)
    save(fig, F, "fig5_known_answer")


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5):
        f(); print(f.__name__, "drawn")
