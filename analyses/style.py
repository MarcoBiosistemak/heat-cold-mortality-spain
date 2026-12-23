"""Shared figure style (same as figures.py, without its data dependencies)."""
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HEAT, COLD, INK, MUTED, GRID = "#eb6834", "#2a78d6", "#0b0b0b", "#6b6a66", "#e6e5e1"
SER = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
PV = "#6250d6"
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "xtick.color": MUTED,
    "ytick.color": MUTED, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.labelcolor": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "axes.titleweight": "bold", "axes.titlelocation": "left"})
W2, W1 = 7.09, 3.5


def label(ax, s):
    ax.set_title(s, loc="left", fontweight="bold")


def save(fig, name):
    fig.savefig(f"figs/{name}.pdf")
    fig.savefig(f"figs/{name}.png", dpi=200)
    plt.close(fig)
