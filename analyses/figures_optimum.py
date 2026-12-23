"""Paper 1, optimum figure: burden against the percentile at which the optimum is placed, and how well data locate the optimum.

Usage: python figures_optimum.py OPTIMUM_CURVE.csv MMT.parquet      -> figs/fig_optimum.pdf
OPTIMUM_CURVE.csv: pct, heat, cold (national deaths with every province's optimum at that percentile; p1_optimum.py)
MMT.parquet: prov, pct, pct_lo, pct_hi (estimated optimum and 95% interval as percentiles; p1_optimum.py)
"""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from style import COLD, HEAT, INK, MUTED, PV, W2, label, save

c = pd.read_csv(sys.argv[1]); c = c[c.pct.between(35, 95)]
m = pd.read_parquet(sys.argv[2]).sort_values("pct").reset_index(drop=True)
# exact refits (job 96, heatmort extend --part burden-mmt): percentile, estimate, 95% interval, in thousands
X = {"heat": {75: (65.416, 56.272, 72.978), 90: (32.872, 30.216, 35.516)}, "cold": {75: (83.385, 40.111, 129.305), 90: (-139.131, -208.628, -66.708)}}
EST = {"heat": (85.627, 68.759, 99.951), "cold": (131.226, 102.633, 160.535)}
fig, axs = plt.subplots(1, 3, figsize=(W2, 2.75), gridspec_kw={"wspace": 0.5, "width_ratios": [1, 1, 1.05]})
for ax, comp, col, mk, t in ((axs[0], "heat", HEAT, "o", "a  Heat deaths"), (axs[1], "cold", COLD, "s", "b  Cold deaths")):
    ax.plot(c.pct, c[comp] / 1e3, color=col, lw=1.5)
    for p, (v, lo, hi) in X[comp].items():
        ax.errorbar(p, v, yerr=[[v - lo], [hi - v]], fmt=mk, ms=4.5, color=col, elinewidth=1)
    v, lo, hi = EST[comp]
    ax.axhspan(lo, hi, color=MUTED, alpha=0.13, lw=0)
    ax.axhline(v, color=INK, lw=0.9, ls=(0, (4, 2)))
    ax.set_xlabel("Common optimum (percentile of\ndaily mean temperature)")
    ax.set_ylabel("Deaths, Spain (thousands)")
    label(ax, t)
    if comp == "heat":
        ax.set_ylim(0, 128); ax.text(40, 104, "Own optimum of each\nprovince (95% CI)", fontsize=6.5, color=INK, va="bottom")
    else:
        ax.axhline(0, color=INK, lw=0.6); ax.set_ylim(-220, 260)
        ax.text(40, -205, "Below zero: the data\nreject an optimum\nthis high", fontsize=6.5, color=INK)
ax = axs[2]
y = np.arange(len(m)); bq = m["prov"].isin([1, 20, 48])
ax.hlines(y[~bq], m.pct_lo[~bq], m.pct_hi[~bq], color="#b9b8b3", lw=0.9)
ax.hlines(y[bq], m.pct_lo[bq], m.pct_hi[bq], color=PV, lw=1.2)
ax.plot(m.pct[~bq], y[~bq], "o", ms=2.6, color=INK, label="Province")
ax.plot(m.pct[bq], y[bq], "D", ms=3.2, color=PV, label="Basque province")
ax.vlines([75, 90], -1.5, 52.5, color=MUTED, lw=0.7, ls=(0, (2, 2)))
ax.set_yticks([]); ax.set_ylabel("52 provinces"); ax.set_xlim(25, 100); ax.set_ylim(-1.5, 60)
ax.set_xlabel("Estimated optimum (percentile)\nand 95% interval"); ax.legend(loc="upper left", handletextpad=0.2, borderaxespad=0.1, labelspacing=0.25)
ax.grid(axis="y", visible=False)
label(ax, "c  Where the optimum lies")
save(fig, "fig_optimum")
