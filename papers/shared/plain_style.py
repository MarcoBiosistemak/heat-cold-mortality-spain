"""Shared look of the figures of both papers, and a small reader for the province map."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HEAT, COLD, INK, GREY, LIGHT, PURPLE = "#C2410C", "#1D5FA8", "#1A1A1A", "#6B6B6B", "#C9C8C3", "#6D28D9"
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
                     "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "axes.titleweight": "bold",
                     "axes.linewidth": 0.7, "savefig.bbox": "tight", "pdf.fonttype": 42, "axes.grid": False})


def save(fig, folder, name):
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / f"{name}.pdf"); fig.savefig(folder / f"{name}.png", dpi=220); plt.close(fig)


def provinces():
    """{province code: [outline arrays lon, lat]}; the Canary Islands are moved next to the mainland."""
    t = json.loads((Path(__file__).parent / "spain_provinces.topo.json").read_text())
    k, d = np.array(t["transform"]["scale"]), np.array(t["transform"]["translate"])
    arcs = [np.cumsum(np.array(a), axis=0) * k + d for a in t["arcs"]]

    def ring(ids):
        out = [arcs[i] if i >= 0 else arcs[~i][::-1] for i in ids]
        return np.concatenate([out[0]] + [a[1:] for a in out[1:]])
    shapes = {}
    for g in t["objects"]["provinces"]["geometries"]:
        if not str(g.get("id", "")).isdigit() or not 1 <= int(g["id"]) <= 52:
            continue
        polys = g["arcs"] if g["type"] == "MultiPolygon" else [g["arcs"]]
        r = [ring(p[0]) for p in polys]
        shapes[int(g["id"])] = [x + np.array([5.2, 7.2]) for x in r] if int(g["id"]) in (35, 38) else r
    return shapes
