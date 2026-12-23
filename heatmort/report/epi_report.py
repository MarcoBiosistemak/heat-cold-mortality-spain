"""Report sections of the epidemiological, projection and health-system layer, plus the study-design
table. Called by heatmort.report.build.run; each block is optional ("not run" when its outputs are missing).

Figures follow the report's palette: categorical slots in fixed order, heat = red / cold = blue as identity,
magnitude on one-hue ramps (red for heat burden, blue for cold), polarity (RR above / below 1, changes) on the
blue–gray–red diverging pair, maps with a Canary Islands inset.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import provinces as P
from ..utils import get_logger, read_json

log = get_logger("report.epi")
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
HEAT, COLD = "#e34948", "#2a78d6"
INK, INK2, MUTED, GRID, SURF, NODATA = "#0b0b0b", "#52514e", "#898781", "#e4e3df", "#fcfcfb", "#ecebe7"
RED_RAMP = ["#fbe4e0", "#f5b3aa", "#ec7e74", "#e34948", "#b8302f", "#86201f", "#561414"]
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
DIVERGING = ["#0d366b", "#256abf", "#6da7ec", "#cde2fb", "#f0efec", "#f5b3aa", "#ec7e74", "#b8302f", "#561414"]
SSP_ORDER = ["ssp1_2_6", "ssp2_4_5", "ssp3_7_0", "ssp5_8_5"]
SSP_LABEL = {"ssp1_2_6": "SSP1-2.6", "ssp2_4_5": "SSP2-4.5", "ssp3_7_0": "SSP3-7.0", "ssp5_8_5": "SSP5-8.5"}
STRATUM_LABEL = {"age_lt65": "<65", "age_65_74": "65–74", "age_75_84": "75–84", "age_85p": "85+", "age_65p": "65+", "all": "all ages",
                 "men": "men", "women": "women"}


def _h():
    from . import build

    return build


def _cmap(colors, name):
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(name, colors)


def _read(p: Path):
    return pd.read_parquet(p) if p.exists() else None


# ------------------------------------------------------------------------------------------------ maps
def _shapes(cfg) -> dict[int, object]:
    """Province polygons (GISCO, simplified) or, without them, boxes around the capitals; the Canary Islands are
    moved next to the peninsula (inset)."""
    from shapely.affinity import translate
    from shapely.geometry import box

    f = cfg.path("interim") / "provinces.geojson"
    shp: dict[int, object] = {}
    if f.exists():
        from shapely.geometry import shape

        gj = json.loads(f.read_text(encoding="utf-8"))
        for ft in gj["features"]:
            shp[int(ft["properties"]["prov"])] = shape(ft["geometry"]).simplify(0.01, preserve_topology=True)
    tab = P.table().set_index("ine_code")
    for c in cfg.provinces():
        if c not in shp:
            la, lo = float(tab.loc[c, "lat"]), float(tab.loc[c, "lon"])
            shp[c] = box(lo - 0.45, la - 0.35, lo + 0.45, la + 0.35)
    for c in (35, 38):
        if c in shp:
            shp[c] = translate(shp[c], xoff=6.0, yoff=7.0)
    return shp


def _draw(ax, shapes: dict, values: pd.Series, cmap, norm, title: str, highlight: set | None = None):
    from matplotlib.patches import PathPatch, Rectangle
    from matplotlib.path import Path as MPath

    def patch(poly, color):
        polys = list(poly.geoms) if hasattr(poly, "geoms") else [poly]
        for pg in polys:
            verts, codes = [], []
            for ring in [pg.exterior, *pg.interiors]:
                xy = np.asarray(ring.coords)
                verts += xy.tolist()
                codes += [MPath.MOVETO] + [MPath.LINETO] * (len(xy) - 2) + [MPath.CLOSEPOLY]
            ax.add_patch(PathPatch(MPath(verts, codes), facecolor=color, edgecolor=SURF, linewidth=0.5))

    for p, g in shapes.items():
        v = values.get(p, np.nan) if values is not None else np.nan
        if highlight is not None:
            col = PAL[0] if p in highlight else NODATA
        else:
            col = NODATA if not np.isfinite(v) else cmap(norm(v))
        patch(g, col)
    if any(c in shapes for c in (35, 38)):
        ax.add_patch(Rectangle((-12.6, 34.3), 6.3, 2.4, fill=False, edgecolor=MUTED, linewidth=0.6))
    ax.set_xlim(-12.8, 4.6)
    ax.set_ylim(34.2, 44.0)
    ax.set_aspect(1.25)
    ax.axis("off")
    ax.set_title(title, fontsize=9)


def fig_maps(cfg, panels: list[tuple[str, pd.Series]], label: str, ramp: list[str], vmin: float | None = None,
             vmax: float | None = None, diverging: bool = False, ncols: int = 3) -> str | None:
    """Small-multiple choropleths sharing one colour scale (so panels compare)."""
    from matplotlib.colors import Normalize, TwoSlopeNorm

    panels = [(t, s) for t, s in panels if s is not None and len(s) and np.isfinite(s.to_numpy(float)).any()]
    if not panels:
        return None
    plt = _h()._plt()
    allv = np.concatenate([s.to_numpy(float) for _, s in panels])
    allv = allv[np.isfinite(allv)]
    if diverging:
        m = float(np.nanmax(np.abs(allv))) or 1.0
        norm = TwoSlopeNorm(vcenter=0.0, vmin=-m, vmax=m)
        cmap = _cmap(DIVERGING, "div")
    else:
        lo = float(np.nanmin(allv)) if vmin is None else vmin
        hi = float(np.nanmax(allv)) if vmax is None else vmax
        norm = Normalize(vmin=lo, vmax=hi if hi > lo else lo + 1)
        cmap = _cmap(ramp, "seq")
    shapes = _shapes(cfg)
    n = len(panels)
    cols = min(ncols, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 2.9 * rows + 0.5), squeeze=False)
    for ax, (t, s) in zip(axes.flat, panels):
        _draw(ax, shapes, s, cmap, norm, t)
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=axes.ravel().tolist(), orientation="horizontal", fraction=0.04, pad=0.04, aspect=40)
    cb.set_label(label, color=INK2)
    cb.outline.set_visible(False)
    return _h()._png(fig)


def fig_maps_each(cfg, panels: list[tuple[str, pd.Series, str, list[str]]]) -> str | None:
    """Maps side by side, each with its OWN colour scale and colour bar (different quantities)."""
    from matplotlib.colors import Normalize

    panels = [x for x in panels if x[1] is not None and len(x[1]) and np.isfinite(x[1].to_numpy(float)).any()]
    if not panels:
        return None
    plt = _h()._plt()
    shapes = _shapes(cfg)
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.6), squeeze=False)
    for ax, (t, s, label, ramp) in zip(axes[0], panels):
        v = s.to_numpy(float)
        v = v[np.isfinite(v)]
        norm = Normalize(vmin=float(v.min()), vmax=float(v.max()) if v.max() > v.min() else float(v.min()) + 1)
        cmap = _cmap(ramp, "seq")
        _draw(ax, shapes, s, cmap, norm, t)
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, orientation="horizontal", fraction=0.05, pad=0.03)
        cb.set_label(label, color=INK2, fontsize=7)
        cb.ax.tick_params(labelsize=7)
        cb.outline.set_visible(False)
    return _h()._png(fig)


def fig_cluster_maps(cfg, cl: pd.DataFrame, col: str = "cluster") -> str | None:
    """One small map per cluster with its member provinces highlighted (identity by facet, not by many hues)."""
    if cl is None or not len(cl):
        return None
    plt = _h()._plt()
    shapes = _shapes(cfg)
    ks = sorted(cl[col].unique())
    cols = min(4, len(ks))
    rows = int(np.ceil(len(ks) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.8 * rows), squeeze=False)
    for ax, k in zip(axes.flat, ks):
        mem = set(cl.loc[cl[col] == k, "prov"].astype(int))
        st = cl.loc[cl[col] == k, "stability"].mean() if "stability" in cl else np.nan
        _draw(ax, shapes, None, None, None, f"cluster {k}: {len(mem)} provinces" + (f" · stability {st:.2f}" if np.isfinite(st) else ""),
              highlight=mem)
    for ax in list(axes.flat)[len(ks):]:
        ax.set_visible(False)
    fig.tight_layout()
    return _h()._png(fig)


# ------------------------------------------------------------------------------------------------ other figures
def fig_assoc_heatmap(a: pd.DataFrame) -> str | None:
    """Pooled relative risks per feature (rows) and autonomous community (columns), log scale, diverging at RR = 1."""
    if a is None or not len(a):
        return None
    from matplotlib.colors import TwoSlopeNorm

    d = a[a["level"].isin(["ccaa", "national"])].copy()
    d["col"] = np.where(d["level"] == "national", "Spain", d["unit"].astype(str))
    blocks = [("rr_heat", "heat: RR at P99 vs MMT"), ("rr_cold", "cold: RR at P1 vs MMT"),
              ("rr_iqr_adj", "per IQR, lag 0–1, temperature-adjusted")]
    blocks = [(m, t) for m, t in blocks if (d["metric"] == m).any()]
    if not blocks:
        return None
    cols = [c for c in sorted(d.loc[d["level"] == "ccaa", "col"].unique())] + ["Spain"]
    plt = _h()._plt()
    heights = [max(1, d.loc[d["metric"] == m, "feature"].nunique()) for m, _ in blocks]
    fig, axes = plt.subplots(len(blocks), 1, figsize=(0.55 * len(cols) + 3.2, 0.36 * sum(heights) + 1.2 * len(blocks)),
                             gridspec_kw={"height_ratios": heights}, squeeze=False)
    lim = float(np.nanmax(np.abs(np.log(d["est"].clip(lower=1e-3))))) or 0.1
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-lim, vmax=lim)
    cmap = _cmap(DIVERGING, "div")
    for ax, (m, t) in zip(axes[:, 0], blocks):
        g = d[d["metric"] == m]
        feats = list(dict.fromkeys(g.sort_values("feature")["feature_label"].fillna(g["feature"])))
        M = np.full((len(feats), len(cols)), np.nan)
        for _, r in g.iterrows():
            lab = r["feature_label"] if isinstance(r["feature_label"], str) else r["feature"]
            if r["col"] in cols:
                M[feats.index(lab), cols.index(r["col"])] = np.log(max(r["est"], 1e-3))
        ax.imshow(np.ma.masked_invalid(M), cmap=cmap, norm=norm, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isfinite(M[i, j]):
                    v = np.exp(M[i, j])
                    dark = abs(M[i, j]) > 0.6 * lim
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5, color=SURF if dark else INK)
        ax.set_yticks(range(len(feats)), feats, fontsize=8)
        ax.set_xticks(range(len(cols)), cols, fontsize=8)
        ax.set_title(t, loc="left")
        ax.grid(False)
    fig.tight_layout()
    return _h()._png(fig)


def fig_age_rates(rates: pd.DataFrame) -> str | None:
    """Attributable deaths per 100,000 residents of each group and year (Spain), heat and cold, with 95% CIs."""
    if rates is None or not len(rates):
        return None
    plt = _h()._plt()
    order = [s for s in ["age_lt65", "age_65_74", "age_75_84", "age_85p", "men", "women"] if s in set(rates["subgroup"])]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, comp, col in ((axes[0], "heat", HEAT), (axes[1], "cold", COLD)):
        g = rates[rates["component"] == comp].set_index("subgroup").reindex(order)
        x = np.arange(len(order))
        ax.bar(x, g["rate"], color=col, width=0.6)
        ax.errorbar(x, g["rate"], yerr=[_h()._pos(g["rate"] - g["rate_lo"]), _h()._pos(g["rate_hi"] - g["rate"])], fmt="none",
                    ecolor=INK2, elinewidth=1)
        ax.set_xticks(x, [STRATUM_LABEL.get(s, s) for s in order])
        ax.set_title(f"{comp}-attributable deaths per 100,000 per year")
        ax.axhline(0, color=INK2, linewidth=0.6)
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return _h()._png(fig)


def fig_ccaa_rates(rc: pd.DataFrame) -> str | None:
    """Heat and cold attributable deaths per 100,000 per year by autonomous community (all ages), 95% CIs."""
    if rc is None or not len(rc) or "rate100k_heat" not in rc:
        return None
    d = rc[rc["subgroup"] == "all"].copy()
    if not len(d):
        return None
    d = d.sort_values("rate100k_heat")
    plt = _h()._plt()
    fig, axes = plt.subplots(1, 2, figsize=(9, 0.3 * len(d) + 1.4), sharey=True)
    y = np.arange(len(d))
    for ax, comp, col in ((axes[0], "heat", HEAT), (axes[1], "cold", COLD)):
        r = d[f"rate100k_{comp}"].to_numpy(float)
        an = d[f"an_{comp}"].to_numpy(float)
        lo = r * d[f"an_lo_{comp}"].to_numpy(float) / an
        hi = r * d[f"an_hi_{comp}"].to_numpy(float) / an
        ax.errorbar(r, y, xerr=[_h()._pos(r - lo), _h()._pos(hi - r)], fmt="o", color=col, ecolor=INK2, elinewidth=0.8, markersize=5)
        ax.set_title(f"{comp}: deaths per 100,000 per year")
        ax.axvline(0, color=INK2, linewidth=0.6)
    axes[0].set_yticks(y, d["ccaa_name"].fillna(d["ccaa"]))
    fig.tight_layout()
    return _h()._png(fig)


def fig_ccaa_curves(cur: pd.DataFrame) -> str | None:
    if cur is None or not len(cur):
        return None
    d = cur[cur["subgroup"] == "all"]
    cc = sorted(d["ccaa"].unique())
    if not cc:
        return None
    plt = _h()._plt()
    cols = min(5, len(cc))
    rows = int(np.ceil(len(cc) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.3 * cols, 1.9 * rows + 0.3), sharex=True, sharey=True, squeeze=False)
    for ax, c in zip(axes.flat, cc):
        g = d[d["ccaa"] == c].sort_values("pct")
        ax.fill_between(g["pct"], g["rr_lo"], g["rr_hi"], color=PAL[0], alpha=0.15, linewidth=0)
        ax.plot(g["pct"], g["rr"], color=PAL[0], linewidth=1.6)
        ax.axhline(1, color=INK2, linewidth=0.6)
        ax.set_title(P.CCAA_NAMES.get(c, c), fontsize=8)
    for ax in list(axes.flat)[len(cc):]:
        ax.set_visible(False)
    fig.supxlabel("temperature percentile of the community's own climate", fontsize=8, color=INK2)
    fig.supylabel("RR vs optimum (lag 0–21)", fontsize=8, color=INK2)
    fig.tight_layout()
    return _h()._png(fig)


def fig_trajectories(imp: pd.DataFrame, level: str = "spain", unit: str = "ES") -> str | None:
    """Attributable deaths per year by period for each SSP (ensemble mean, 95% eCI), with ageing (projected
    population) and without (today's population); present-day level as a reference line."""
    if imp is None or not len(imp):
        return None
    e = imp[(imp["level"] == level) & (imp["unit"] == unit) & (imp["stratum"] == "all") & (imp["adaptation"] == "none")]
    pres = e[e["experiment"] == "present"].set_index("component")["an"]
    f = e[(e["model"] == "ensemble")]
    ssps = [s for s in SSP_ORDER if s in set(f["experiment"])]
    if not ssps:
        return None
    plt = _h()._plt()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    for ax, comp in zip(axes, ("heat", "cold", "net")):
        for k, s in enumerate(ssps):
            for dem, ls in (("projected", "-"), ("fixed", ":")):
                g = f[(f["experiment"] == s) & (f["component"] == comp) & (f["demography"] == dem)].copy()
                if not len(g):
                    continue
                g["mid"] = g["period"].map(lambda p: (int(p[:4]) + int(p[-4:])) / 2)
                g = g.sort_values("mid")
                ax.plot(g["mid"], g["an"], color=PAL[k], linestyle=ls, linewidth=2 if dem == "projected" else 1.4,
                        label=f"{SSP_LABEL[s]}" if dem == "projected" else None)
                if dem == "projected":
                    ax.fill_between(g["mid"], g["an_lo"], g["an_hi"], color=PAL[k], alpha=0.12, linewidth=0)
        ncc = e[(e["experiment"] == "no_climate_change") & (e["component"] == comp)].copy()
        if len(ncc):
            ncc["mid"] = ncc["period"].map(lambda p: (int(p[:4]) + int(p[-4:])) / 2)
            ncc = ncc.sort_values("mid")
            ax.plot(ncc["mid"], ncc["an"], color=MUTED, linewidth=1.4, label="ageing only (today's climate)")
        if comp in pres:
            ax.axhline(pres[comp], color=INK2, linewidth=0.8, linestyle="--")
            ax.annotate("today", (ax.get_xlim()[0], pres[comp]), fontsize=7, color=INK2, va="bottom")
        ax.set_title(f"{comp}-attributable deaths per year")
        ax.set_xlabel("period mid-year")
    axes[0].legend(fontsize=7, loc="upper left")
    fig.text(0.01, -0.02, "solid = projected population (ageing); dotted = today's population; band = 95% eCI (GCMs × curve uncertainty)",
             fontsize=7, color=INK2)
    fig.tight_layout()
    return _h()._png(fig)


def fig_decomposition(dec: pd.DataFrame, periods: list[str]) -> str | None:
    if dec is None or not len(dec):
        return None
    d = dec[(dec["level"] == "spain") & (dec["component"] == "net") & dec["period"].isin(periods)]
    if not len(d):
        return None
    ssps = [s for s in SSP_ORDER if s in set(d["experiment"])]
    plt = _h()._plt()
    parts = [("change_warming", "warming"), ("change_ageing", "ageing"), ("change_interaction", "interaction")]
    fig, axes = plt.subplots(1, len(periods), figsize=(4.6 * len(periods), 3.0), sharey=True, squeeze=False)
    for ax, per in zip(axes[0], periods):
        g = d[d["period"] == per].set_index("experiment").reindex(ssps)
        x = np.arange(len(ssps))
        w = 0.24
        for k, (c, lab) in enumerate(parts):
            ax.bar(x + (k - 1) * w, g[c], width=w * 0.92, color=PAL[[0, 1, 6][k]], label=lab)
        ax.scatter(x, g["change_total"], color=INK, marker="D", s=18, zorder=4, label="total change")
        ax.axhline(0, color=INK2, linewidth=0.6)
        ax.set_xticks(x, [SSP_LABEL[s] for s in ssps])
        ax.grid(axis="x", visible=False)
        ax.set_title(per, fontsize=9)
    axes[0][0].legend(fontsize=7)
    fig.suptitle("Change in net temperature-attributable deaths per year vs today: warming, ageing and their interaction",
                 fontsize=10, fontweight="bold")
    fig.tight_layout()
    return _h()._png(fig)


def fig_ccaa_dumbbell(imp: pd.DataFrame, ssp: str, periods: list[str]) -> str | None:
    """Heat deaths per 100,000 per year by autonomous community: today vs the map periods (ensemble, ageing, no adaptation)."""
    if imp is None or not len(imp):
        return None
    base = imp[(imp["level"] == "ccaa") & (imp["stratum"] == "all") & (imp["component"] == "heat") & (imp["adaptation"] == "none")]
    pres = base[base["experiment"] == "present"].set_index("unit")["rate100k"]
    fut = base[(base["experiment"] == ssp) & (base["model"] == "ensemble") & (base["demography"] == "projected")]
    if fut.empty or pres.empty:
        return None
    last = fut[fut["period"] == periods[-1]].set_index("unit")["rate100k"]
    order = last.sort_values().index.tolist()
    plt = _h()._plt()
    fig, ax = plt.subplots(figsize=(7, 0.3 * len(order) + 1.3))
    y = np.arange(len(order))
    ax.hlines(y, pres.reindex(order), last.reindex(order), color=GRID, linewidth=2)
    ax.scatter(pres.reindex(order), y, color=MUTED, s=26, label="today", zorder=3)
    for k, per in enumerate(periods):
        v = fut[fut["period"] == per].set_index("unit")["rate100k"].reindex(order)
        ax.scatter(v, y, color=[RED_RAMP[3], RED_RAMP[5]][min(k, 1)], s=26, label=per, zorder=3)
    ax.set_yticks(y, [P.CCAA_NAMES.get(u, u) for u in order])
    ax.set_xlabel("heat-attributable deaths per 100,000 per year")
    ax.set_title(f"Heat burden by autonomous community, {SSP_LABEL.get(ssp, ssp)} (ensemble, with ageing)")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    return _h()._png(fig)


def fig_ccaa_trajectories(imp: pd.DataFrame, component: str = "heat") -> str | None:
    """Small multiples, one per autonomous community: attributable deaths per 100,000 per year over time for each
    SSP (ensemble, with ageing, no adaptation); today's level as a dot. Shared y-axis so regions compare."""
    if imp is None or not len(imp):
        return None
    b = imp[(imp["level"] == "ccaa") & (imp["stratum"] == "all") & (imp["component"] == component) & (imp["adaptation"] == "none")]
    pres = b[b["experiment"] == "present"].set_index("unit")["rate100k"]
    f = b[(b["model"] == "ensemble") & (b["demography"] == "projected")].copy()
    ssps = [x for x in SSP_ORDER if x in set(f["experiment"])]
    if f.empty or not ssps:
        return None
    f["mid"] = f["period"].map(lambda q: (int(q[:4]) + int(q[-4:])) / 2)
    units = sorted(f["unit"].unique(), key=lambda u: -float(f[(f["unit"] == u) & (f["experiment"] == ssps[-1])]["rate100k"].max()))
    plt = _h()._plt()
    cols = min(5, len(units))
    rows = int(np.ceil(len(units) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.4 * cols, 1.9 * rows + 0.6), sharex=True, sharey=True, squeeze=False)
    for ax, u in zip(axes.flat, units):
        for k, sname in enumerate(ssps):
            g = f[(f["unit"] == u) & (f["experiment"] == sname)].sort_values("mid")
            ax.plot(g["mid"], g["rate100k"], color=PAL[k], linewidth=1.6, label=SSP_LABEL[sname])
        if u in pres:
            ax.scatter([2020], [pres[u]], color=INK2, s=14, zorder=3, label="today")
        ax.set_title(P.CCAA_NAMES.get(u, u), fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(units):]:
        ax.set_visible(False)
    axes.flat[0].legend(fontsize=6, loc="upper left")
    fig.supylabel(f"{component}-attributable deaths per 100,000 per year", fontsize=8, color=INK2)
    fig.suptitle(f"{component.capitalize()} burden over time by autonomous community (ensemble, with ageing, no adaptation)",
                 fontsize=10, fontweight="bold")
    fig.tight_layout()
    return _h()._png(fig)


def fig_burden_capacity(bc: pd.DataFrame, proj_col: str | None) -> str | None:
    """Heat deaths per 100,000 per year today (x) vs projected (y), per regional health service; above the diagonal =
    burden grows. Same unit on both axes (all ages)."""
    if bc is None or not len(bc) or not proj_col or proj_col not in bc:
        return None
    d = bc.dropna(subset=["rate100k_heat", proj_col])
    if not len(d):
        return None
    plt = _h()._plt()
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    lo = float(min(d["rate100k_heat"].min(), d[proj_col].min())) * 0.9
    hi = float(max(d["rate100k_heat"].max(), d[proj_col].max())) * 1.05
    ax.plot([lo, hi], [lo, hi], color=MUTED, linewidth=0.8, linestyle="--")
    ax.annotate("no change", (hi, hi), fontsize=7, color=MUTED, ha="right", va="bottom")
    ax.scatter(d["rate100k_heat"], d[proj_col], color=PAL[0], s=36, zorder=3)
    for _, r in d.iterrows():
        ax.annotate(r.get("health_service") or r["ccaa"], (r["rate100k_heat"], r[proj_col]), fontsize=7, color=INK2,
                    xytext=(4, 3), textcoords="offset points")
    exp, per = proj_col.replace("proj_rate100k_heat_", "").rsplit("_", 1)
    ax.set_xlabel("today: heat-attributable deaths per 100,000 per year")
    ax.set_ylabel(f"{SSP_LABEL.get(exp, exp)}, {per}: per 100,000 per year")
    ax.set_title("Regional health services: heat burden today vs projected (ensemble, with ageing)")
    fig.tight_layout()
    return _h()._png(fig)


def fig_alerts(fa: pd.DataFrame, ssp: str, periods: list[str]) -> str | None:
    if fa is None or not len(fa):
        return None
    now = fa[fa["model"] == "observed"].set_index("prov")["alert_days_per_year"]
    fut = fa[(fa["model"] == "ensemble") & (fa["experiment"] == ssp)]
    if fut.empty:
        return None
    order = now.sort_values().index.tolist()
    plt = _h()._plt()
    fig, ax = plt.subplots(figsize=(7, 0.28 * len(order) + 1.3))
    y = np.arange(len(order))
    ax.scatter(now.reindex(order), y, color=MUTED, s=24, label="today", zorder=3)
    for k, per in enumerate(periods):
        v = fut[fut["period"] == per].set_index("prov")["alert_days_per_year"].reindex(order)
        ax.scatter(v, y, color=[RED_RAMP[3], RED_RAMP[5]][min(k, 1)], s=24, label=per, zorder=3)
    ax.set_yticks(y, [P.name(int(p)) for p in order], fontsize=7)
    ax.set_xlabel("days per year with Tmax ≥ today's official alert threshold")
    ax.set_title(f"How often heat-health plans would activate, {SSP_LABEL.get(ssp, ssp)} (ensemble)")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    return _h()._png(fig)


def fig_best_model(best: pd.DataFrame) -> str | None:
    if best is None or not len(best):
        return None
    d = best[(best["level"] == "province") & (best["metric"] == "crps_adj")]
    if not len(d):
        return None
    cnt = d["best"].value_counts()
    plt = _h()._plt()
    fig, ax = plt.subplots(figsize=(6, 0.3 * len(cnt) + 1.2))
    MC = _h().MODEL_COLOR
    ax.barh(cnt.index[::-1], cnt.values[::-1], color=[MC.get(m, PAL[0]) for m in cnt.index[::-1]], height=0.6)
    for i, v in enumerate(cnt.values[::-1]):
        ax.text(v, i, f" {v}", va="center", fontsize=8, color=INK2)
    ax.set_xlabel("provinces where the model has the lowest level-adjusted CRPS")
    ax.grid(axis="y", visible=False)
    ax.set_title("Best model per province (out of sample)")
    fig.tight_layout()
    return _h()._png(fig)


def fig_annual_mape(asum: pd.DataFrame) -> str | None:
    if asum is None or not len(asum):
        return None
    d = asum[(asum["season"].isin(["year", "summer_JJAS", "hot5_days"])) & (asum["level"] == "province")]
    if not len(d):
        return None
    models = d.groupby("model")["mape"].mean().sort_values().index.tolist()
    seasons = ["year", "summer_JJAS", "hot5_days"]
    plt = _h()._plt()
    fig, ax = plt.subplots(figsize=(7.5, 0.34 * len(models) * 1.6 + 1.2))
    y = np.arange(len(models))
    for k, s in enumerate(seasons):
        g = d[d["season"] == s].set_index("model").reindex(models)
        ax.barh(y + (k - 1) * 0.26, g["mape"], height=0.24, color=PAL[k], label={"year": "whole year", "summer_JJAS": "Jun–Sep",
                                                                                   "hot5_days": "hottest 5% of days"}[s])
    ax.set_yticks(y, models)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("mean absolute % error of the yearly totals, per province-year")
    ax.set_title("Yearly precision (province level, out of sample)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    return _h()._png(fig)


# ------------------------------------------------------------------------------------------------ sections
SOTA_TABLE = """The target and the method are those of the reference studies; what changes is resolution and validation.

| | Gasparrini et al. 2015, Lancet (MCC) | Ballester et al. 2023, Nat Med | Janoš et al. 2025, Nat Med | Wu et al. 2025, Nat Commun | this study |
|---|---|---|---|---|---|
| outcome | daily deaths, all causes (or non-external) | weekly deaths, all causes (Eurostat) | daily deaths, all causes (fit 2015–2019); weekly / 7 for 2022–2024 | weekly summer deaths, all causes (Eurostat) | daily deaths, all causes (MoMo), 52 provinces, by age and sex |
| heat-related deaths | attributable fraction × deaths | same | same | same | same (heat and cold, all year) |
| exposure | daily mean temperature, stations | weekly temperature, ERA5-Land regions | daily mean temperature, ERA5-Land regions | weekly Humidex, ERA5-Land | daily mean temperature, ERA5-Land weighted by where people (and the 65+) live |
| model | quasi-Poisson DLNM: ns(temp; P10/75/90) × ns(lag 0–21; 3 log knots), ns(time, 8 df/yr), dow | DLNM on weekly data | as Gasparrini, by sex and age | B-spline Humidex (degree 2, P80), weekly lags | as Gasparrini/Janoš (+ holidays); Janoš specification as sensitivity |
| pooling | multivariate meta-regression, BLUPs | multivariate meta-regression | multilevel meta-regression (mean, IQR, % 80+) | — | multivariate meta-regression (mean, IQR; + % 80+ in `janos_spec`) |
| validation | — | — | forecast skill (AUC, E1) | — | yearly rolling origin, same cases for all models, leakage canaries, simulation with known truth, negative control, transfer to unseen provinces / regions, COVID stress test, published-estimate benchmark |

Machine-learning comparisons in this field (e.g. Boudreault et al. 2023, Sci Total Environ; Rodrigues et al. 2019, Environ Health) score
RMSE, MAE, bias and coverage on temporal hold-outs: those metrics are reported here too, next to the probabilistic ones.
"""


def study_design(cfg) -> str:
    oc = cfg.get_path("outcome.name", "deaths (all causes, MoMo)") if cfg.get_path("outcome.file", None) else "deaths from all causes (MoMo, ISCIII)"
    rows = [
        ("Target", f"daily {oc}, by province of residence and date of event; strata: all ages, men, women, <65, 65+, 65–74, 75–84, 85+"),
        ("Not modelled", "cause-specific deaths (INE gives the cause only by month), hospital admissions (CMBD on request) — "
                         "any daily count file can replace the target (outcome.file)"),
        ("Main exposure", "daily mean temperature, lags 0–21 days, ERA5-Land hourly, population-weighted (Census 2021 1-km grid; "
                          "65+-weighted for the older groups)"),
        ("Other climate features", "Tmax, Tmin, daytime/night-time mean, Humidex, UTCI, relative humidity, wind speed"),
        ("Environmental features", "O3 (MDA8), PM2.5, PM10, NO2 — CAMS European reanalysis"),
        ("Demography", "age and sex as strata; population as denominator / offset; share 65+, 80+, 85+ as effect modifiers; "
                       "EUROPOP2025 projections for future ageing"),
        ("Context / health system", "urban and rural shares, elevation of residence, climate (mean, P1, P99), "
                                    "health-system and social indicators by autonomous community (inputs/health_system_indicators.csv)"),
        ("Calendar", "season (time spline / Fourier terms), day of week, public holidays"),
    ]
    return "| item | content |\n|---|---|\n" + "\n".join(f"| {a} | {b} |" for a, b in rows) + "\n"


def _national_rates(cfg) -> pd.DataFrame | None:
    from ..epi import risk

    d, eng = risk.engine_dir(cfg)
    f = d / f"totals_{eng}.parquet"
    if not f.exists():
        return None
    t = pd.read_parquet(f)
    t = t[(t["prov"].astype(str) == "ES") & (t["period"] == "all") & t["component"].isin(["heat", "cold"])]
    yrs = risk._years_used(cfg)
    rows = []
    for sg, g in t.groupby("subgroup"):
        try:
            pop = float(risk.mean_population(cfg, sg).sum())
        except Exception:  # noqa: BLE001
            continue
        for _, r in g.iterrows():
            k = 1e5 / pop / yrs
            rows.append({"subgroup": sg, "component": r["component"], "rate": r["an"] * k, "rate_lo": r["an_lo"] * k,
                         "rate_hi": r["an_hi"] * k, "an_per_year": r["an"] / yrs, "af": r.get("af", np.nan)})
    return pd.DataFrame(rows) if rows else None


def sections(cfg, H, tables: dict) -> dict[str, tuple[str, str, list[str]]]:
    """-> {anchor: (title, markdown, figures)}; anchors: design, associations, risk, similarity, modifiers,
    yearly, projections, health_system."""
    o = cfg.path("outputs")
    e = o / "epi"
    out: dict[str, tuple[str, str, list[str]]] = {}
    md_table = H._md_table
    safe = H._safe

    out["design"] = ("Study design: target, features and demographics", study_design(cfg), [])

    # ---- associations
    a, af = _read(e / "associations.parquet"), _read(e / "association_fit.parquet")
    desc_c = _read(e / "descriptives_ccaa.parquet")
    if a is not None or desc_c is not None:
        txt = ""
        if desc_c is not None:
            tables["descriptives_ccaa"] = desc_c
            tables["descriptives_province"] = _read(e / "descriptives_province.parquet")
            txt += ("Climate, environment and population by autonomous community (population-weighted means of the provinces; "
                    "tropical nights = Tmin ≥ 20 °C, hot nights ≥ 25 °C):\n\n" + md_table(desc_c[[c for c in [
                        "ccaa_name", "n_prov", "deaths_per_year", "crude_rate100k", "share65", "share80", "summer_winter_ratio", "tmean", "tmean_p1",
                        "tmean_p99", "tmax_summer", "tropical_nights_py", "humidex_mean_summer", "o3_mda8", "pm25", "no2"] if c in desc_c]].round(2), n=25))
        if a is not None:
            tables["associations"] = a
            nat = a[a["level"] == "national"]
            txt += ("\nEvery climatic/environmental feature against daily mortality, the same way: for temperature-type features a "
                    "DLNM (lag 0–21) per province pooled by REML meta-analysis, RR at the province P99 (heat) and P1 (cold) vs the "
                    "feature's own optimum; for humidity, wind and pollutants the RR per interquartile-range increase of the lag 0–1 "
                    "mean, crude and adjusted for temperature (the adjusted one is the independent association). I² = share of "
                    "between-province variation beyond chance.\n\n**Spain (pooled):**\n\n"
                    + md_table(nat[["feature_label", "metric", "est", "lo", "hi", "n", "i2"]].round(3), n=40))
        if af is not None:
            tables["association_fit"] = af
            best = af.groupby("best_feature")["prov"].nunique().sort_values(ascending=False) if "best_feature" in af else None
            mean_d = af.groupby("feature")["delta_qaic_vs_tmean"].mean().sort_values()
            txt += ("\nWhich temperature metric fits mortality best (QAIC with the daily-mean model's dispersion; ΔQAIC < 0 = better than "
                    "the daily mean; mean over provinces):\n\n" + md_table(mean_d.rename("mean_delta_qaic").reset_index().round(1)))
            if best is not None:
                txt += "\nProvinces where each metric fits best: " + ", ".join(f"{k} {v}" for k, v in best.items()) + "\n"
        out["associations"] = ("How climate and environment relate to mortality, by province and autonomous community", txt,
                               [x for x in [safe(fig_assoc_heatmap, a)] if x])

    # ---- risk by age / sex / CCAA + maps
    rp, rc, cur = _read(e / "risk_province.parquet"), _read(e / "risk_ccaa.parquet"), _read(e / "curves_ccaa.parquet")
    if rp is not None:
        tables["risk_province"], tables["risk_ccaa"] = rp, rc
        nr = _national_rates(cfg)
        if nr is not None:
            tables["risk_national_rates"] = nr
        txt = ("Relative risks of the overall cumulative exposure–response curve (BLUP, lag 0–21) at each province's own 99th "
               "(heat) and 1st (cold) percentile vs its optimum temperature (MMT), and attributable deaths per 100,000 residents of "
               "the group per year (95% Monte Carlo CIs). Autonomous communities: deaths are draw-wise sums of their provinces; "
               "the curve is the population-weighted average of the provinces' curves on each one's percentile scale.\n\n")
        if nr is not None:
            txt += "**Spain, by age and sex:**\n\n" + md_table(nr.round(2)) + "\n"
        if rc is not None:
            cols = ["ccaa_name", "subgroup", "mmt_pct", "rr_heat", "rr_heat_lo", "rr_heat_hi", "rr_cold", "rr_cold_lo", "rr_cold_hi",
                    "af_heat", "af_cold", "rate100k_heat", "rate100k_cold"]
            txt += "**By autonomous community (all ages and 65+):**\n\n" + md_table(
                rc[rc["subgroup"].isin(["all", "age_65p"])][[c for c in cols if c in rc]].sort_values(["subgroup", "ccaa_name"]).round(3), n=45)
        a_ = rp[rp["subgroup"] == "all"].set_index("prov")
        maps = []
        if "rate100k_heat" in a_:
            pn = [("heat, all ages", a_["rate100k_heat"], "heat deaths per 100,000 per year", RED_RAMP),
                  ("cold, all ages", a_["rate100k_cold"], "cold deaths per 100,000 per year", BLUE_RAMP)]
            e85 = rp[rp["subgroup"] == "age_85p"].set_index("prov")
            if len(e85) and "rate100k_heat" in e85:
                pn.append(("heat, aged 85+", e85["rate100k_heat"], "heat deaths per 100,000 aged 85+ per year", RED_RAMP))
            maps.append(safe(fig_maps_each, cfg, pn))
        figs = [safe(fig_age_rates, nr), safe(fig_ccaa_rates, rc), *maps, safe(fig_ccaa_curves, cur)]
        out["risk"] = ("Who is at risk: age, sex, province and autonomous community", txt, [x for x in figs if x])

    # ---- similarity
    cl, prof, clc = _read(e / "clusters_province.parquet"), _read(e / "cluster_profiles.parquet"), _read(e / "clusters_ccaa.parquet")
    if cl is not None:
        tables["clusters_province"], tables["cluster_profiles"], tables["clusters_ccaa"] = cl, prof, clc
        txt = ("Provinces are grouped by the SHAPE of their temperature–mortality curve on their own climate's percentile scale (log RR "
               f"at P1…P99 vs the MMT, MMT percentile) and their heat/cold attributable fractions: Ward clustering, k = {int(cl['k'].iloc[0])} "
               f"(silhouette {cl['silhouette'].iloc[0]:.2f}). **Stability** = how often a province falls with the same partners when the "
               "curves are redrawn from their uncertainty (1 = always). A second clustering adds climate and population "
               "(`cluster_context`). Autonomous communities are clustered on their population-weighted profiles: communities in "
               "the same group face a similar temperature-risk setting and are natural peers for sharing prevention plans.\n\n")
        if prof is not None:
            txt += md_table(prof[[c for c in ["cluster", "n_prov", "members", "mmt_pct", "lrr_p1", "lrr_p99", "af_heat", "af_cold"] if c in prof]].round(3))
        if clc is not None:
            txt += "\n**Autonomous communities:**\n\n" + md_table(clc[[c for c in ["ccaa_name", "cluster", "mmt_pct", "af_heat", "af_cold", "tmean",
                                                                                 "share80"] if c in clc]].sort_values("cluster").round(3), n=25)
        out["similarity"] = ("Similar provinces and similar health systems", txt, [x for x in [safe(fig_cluster_maps, cfg, cl)] if x])

    # ---- modifiers
    mo = _read(e / "modifiers.parquet")
    if mo is not None:
        tables["modifiers"] = mo
        txt = ("Why do provinces differ? Univariate meta-regression (REML) of the province log RRs on each characteristic, "
               "standardised: `rr_ratio_per_sd` = factor by which the heat (P99) or cold (P1) RR changes per SD of the "
               "characteristic (<1 = lower risk); `r2_heterogeneity` = share of the between-province variance explained. Few "
               "distinct values (e.g. indicators given per autonomous community) make a test weak — see `n_distinct`.\n\n"
               + md_table(mo[[c for c in ["component", "modifier", "n_prov", "n_distinct", "rr_ratio_per_sd", "lo", "hi", "p",
                                         "r2_heterogeneity", "i2_residual", "source"] if c in mo]].round(3), n=60))
        f = mo.rename(columns={"rr_ratio_per_sd": "rr", "lo": "rr_lo", "hi": "rr_hi"}).copy()
        f = f[f["modifier"].notna() & ~f["modifier"].astype(str).str.startswith("multi")] if "modifier" in f else f
        f["label"] = f["component"] + " · " + f["modifier"].astype(str)
        out["modifiers"] = ("What explains the differences: climate, ageing, urbanisation and health-system modifiers", txt,
                            [x for x in [safe(H.fig_forest, f.sort_values(["component", "rr"]), "Effect modifiers (meta-regression)", "label", None,
                                                    "ratio of RRs per SD of the modifier (95% CI; <1 = lower risk)")] if x])

    # ---- yearly precision and deployability
    v = o / "validation"
    asum, best = _read(v / "cv_annual_summary.parquet"), _read(v / "cv_best_model.parquet")
    byc, loco = _read(v / "cv_by_ccaa.parquet"), _read(v / "cv_transfer_ccaa.parquet")
    if asum is not None or best is not None:
        txt = ("Health services plan by year and by season: the out-of-sample predictions of every model (same days, rolling-origin folds) "
               "are summed to yearly, summer (Jun–Sep), winter and hottest/coldest-5%-day totals per province, autonomous community and Spain. "
               "MAPE = mean absolute percentage error of those totals; `share_within_5pct` = province-years predicted within ±5%.\n\n")
        if asum is not None:
            tables["cv_annual_summary"] = asum
            tables["cv_annual"] = _read(v / "cv_annual.parquet")
            cols = [("province", "year"), ("province", "summer_JJAS"), ("province", "winter_JFM_D"), ("province", "hot5_days"),
                    ("ccaa", "year"), ("spain", "year")]
            pv = asum.pivot_table(index="model", columns=["level", "season"], values="mape")
            comp = pd.DataFrame({f"MAPE {lv} {se}": pv[(lv, se)] for lv, se in cols if (lv, se) in pv.columns})
            w5 = asum[(asum["level"] == "province") & (asum["season"] == "year")].set_index("model")["share_within_5pct"]
            comp["province-years within ±5%"] = w5
            comp = comp.sort_values(comp.columns[0]).round(2).reset_index()
            txt += md_table(comp, n=30) + "\n(all levels and seasons, with bias: sheet `cv_annual_summary`)\n"
        if byc is not None:
            tables["cv_by_ccaa"] = byc
            txt += "\n**Short-term skill by autonomous community** (level-adjusted CRPS, lower = better):\n\n" + md_table(
                byc.pivot_table(index="ccaa", columns="model", values="crps_adj").round(3).reset_index(), n=25)
        if best is not None:
            tables["cv_best_model"] = best
            b = best[(best["metric"] == "crps_adj") & best["level"].isin(["ccaa", "spain"])]
            txt += "\n**Best model per autonomous community** (ties = gain over the runner-up < 1%):\n\n" + md_table(
                b[["level", "unit", "best", "runner_up", "gain_vs_runner_up_pct", "gain_vs_dlnm_pct", "tie_within_1pct"]].round(2), n=25)
        if loco is not None:
            tables["cv_transfer_ccaa"] = loco
            txt += ("\n**Deployability to a health system without its own model** — leave-one-autonomous-community-out (all its provinces "
                    "held out; DLNM pooled from the rest of Spain, GBM trained without them; each province keeps only its own historical "
                    "death level):\n\n" + md_table(loco[[c for c in ["model", "n", "dev", "crps", "crps_adj", "OE_hot5", "OE_hot5_lo", "OE_hot5_hi",
                                                                   "OE_cold5"] if c in loco]].round(3)))
        bs = _read(v / "cv_by_season.parquet")
        if bs is not None:
            tables["cv_by_season"] = bs
            txt += "\n**By season** (level-adjusted CRPS; all seasons, RMSE/MAE and months in the tables):\n\n" + md_table(
                bs.pivot_table(index="model", columns="season", values="crps_adj").round(3).reset_index(), n=30)
        hs = _read(o / "ml" / "shap_hybrid.parquet")
        if hs is not None and len(hs):
            th = hs.groupby("theme")["mean_abs_shap"].sum()
            tables["hybrid_beyond_dlnm"] = (th / th.sum()).rename("share").reset_index()
            txt += ("\n**What machine learning adds beyond the DLNM** (hybrid: DLNM expected deaths as offset, LightGBM on the rest; "
                    "share of the residual model's mean |SHAP| by theme, last fold):\n\n" + md_table(tables["hybrid_beyond_dlnm"].round(3)))
        am = sorted((o / "ml" / "automl").glob("best_f*.json")) if (o / "ml" / "automl").exists() else []
        if am:
            rows_ = [read_json(f, {}) for f in am]
            tables["automl_choices"] = pd.DataFrame([{"fold": r.get("fold"), "best_estimator": r.get("best_estimator"),
                                                      "best_config": json.dumps(r.get("best_config"))} for r in rows_])
            txt += "\n**AutoML (FLAML) choice per fold:**\n\n" + md_table(tables["automl_choices"], n=12)
        out["yearly"] = ("Yearly precision, best model per region and deployability", txt,
                         [x for x in [safe(fig_annual_mape, asum), safe(fig_best_model, best)] if x])

    # ---- leakage audit: same cases, invisible test year
    can, cj, ca = _read(v / "leakage_canary.parquet"), read_json(v / "leakage_canary.json", None), _read(v / "cases_audit.parquet")
    if can is not None or ca is not None:
        txt = ("**Every model is trained on exactly the same cases and none can see the test year.** The cases of a fold are "
               "defined once (heatmort.folds.masks: usable days of the training years with deaths observed and the full 0–21-day "
               "temperature history) and every fit records the fingerprint of the cases it used.\n\n")
        if ca is not None:
            tables["cases_audit"] = ca
            n_ok = int((ca["verdict"] == "PASS").sum())
            txt += (f"**Same cases:** {n_ok} of {len(ca)} fits trained on the canonical training cases and were scored on the canonical "
                    "test cases (fingerprints identical); early stopping and the AutoML search used only the last training year.\n\n"
                    + md_table(ca[[c for c in ["model", "fold", "test_year", "n_train", "train_cases_identical", "n_test", "test_cases_identical",
                                               "predictions_cover_test_cases", "holdout", "verdict"] if c in ca]], n=120))
        if can is not None:
            tables["leakage_canary"] = can
            hdr = (f"fold {cj['fold']} (test {cj['test_year']}, trained on {cj['train_years']}); forecasting cut {cj['cut_date']}"
                   if cj else "")
            txt += ("\n**Canary tests** — every model refitted on altered copies of the panel, " + hdr + ". "
                    "`repeat`: same data again (determinism control); `outcomes_scrambled`: deaths of the test year and of every later "
                    "year replaced by random values -> test-year predictions and fits must be identical; `exposures_scrambled`: "
                    "temperature, humidity, wind and pollutants of the test year and later replaced -> fits must be identical "
                    "(predictions change: the day's exposure is a hindcast input); forecasting `after_cut_scrambled`: deaths after the "
                    "cut replaced -> forecasts issued up to the cut must be identical. `same_fit` = identical in-sample predictions on "
                    "the training cases. E1/E2 follow Janoš et al. and use evaluation-period information by design (E1 treats "
                    "the mortality term as known, E2 sets its threshold on the evaluation period); E2op uses a training-period "
                    f"threshold and must not change.\n\n**Result: {'ALL CHECKS PASSED' if (cj or {}).get('all_pass') else 'SEE FAILURES'}**\n\n"
                    + md_table(can[[c for c in ["track", "variant", "model", "rows_original", "same_rows", "max_rel_diff_pred",
                                                 "same_training_cases", "same_fit", "max_abs_diff_p_e2op", "by_design_diff_p_e2", "pass"] if c in can]], n=80))
        out["leakage"] = ("Same cases for every model and an invisible test year (leakage audit)", txt, [])

    # ---- what each model relies on: grouped permutation importance on the test years
    isum, iall = _read(v / "importance_summary.parquet"), _read(v / "importance.parquet")
    pooled = tables.get("cv_pooled") if isinstance(tables.get("cv_pooled"), pd.DataFrame) else _read(v / "cv_pooled.parquet")
    if isum is not None and len(isum):
        tables["importance_summary"] = isum
        if iall is not None:
            tables["importance_by_fold"] = iall
        wide = isum.pivot_table(index="group", columns="model", values="dev_increase_pct").round(2)
        txt = ("**What each model relies on, measured the same way for every model on data it never saw.** For each fold, the "
               "columns of a feature group (all temperature lags and metrics together, humidity, wind, pollution, season/calendar, "
               "demography...) are shuffled among the days of the same province and calendar month of the TEST year, and the rise of "
               "the mean Poisson deviance is recorded (5 shuffles; mean over the 6 test years, 95% interval across folds). Shuffling "
               "within month keeps the weather plausible for the season, so the number is what the actual day-to-day weather adds "
               "beyond the time of year; grouping keeps correlated lags from hiding each other. Unlike Boudreault et al. (2023: "
               "model-specific measures; 2024: permutation on the training data), the measure is out of sample and identical across "
               "models, the DLNM included. Importance is predictive reliance, not burden: the attributable deaths are in the DLNM "
               "section. The hybrid's importance covers only its LightGBM part (the DLNM offset is not shuffled); deep models are "
               "not included.\n\n**Increase of the mean Poisson deviance (%) when the group is shuffled:**\n\n"
               + md_table(wide.reset_index(), n=40)
               + "\n\n" + md_table(isum.sort_values(["model", "rank"])[["model", "group", "rank", "dev_increase_pct", "lo", "hi",
                                                                            "crps_increase_pct", "n_folds"]].round(3), n=120))
        if pooled is not None and {"r2", "r2_pooled", "r2_dev"} <= set(pooled.columns):
            txt += ("\n\n**R² three ways.** `r2_pooled` (around the overall mean) mostly reflects that large provinces have more "
                    "deaths and is shown only to explain why it is not used; `r2` = around each province's mean; `r2_dev` = share of the "
                    "day-to-day deviations from MoMo's expected deaths that the model explains — the scale of Boudreault et al. 2023, "
                    "whose response was deaths minus a seasonal baseline.\n\n"
                    + md_table(pooled[["model", "r2_pooled", "r2", "r2_dev", "crps_adj"]].sort_values("crps_adj").round(3), n=30))
        if pooled is not None and "gbm_dev" in set(pooled["model"]):
            txt += ("\n\n**Boudreault-style design (secondary, `gbm_dev`).** LightGBM with a squared-error loss on the daily "
                    "deviations from a province seasonal baseline (natural spline of day of year with 5 df, linear year, weekday, "
                    "holidays) fitted on the training years only; prediction = baseline + predicted deviation, scored on the same "
                    "cases. Its rows in the tables above and in the model comparison show what modelling deviations instead of counts "
                    "changes on our data.")
        out["importance"] = ("What each model relies on: feature importance on the test years", txt, [])

    # ---- state of the art: design, published estimates, sensitivity
    bp, ss = _read(e / "benchmark_published.parquet"), _read(o / "dlnm" / "sensitivity_summary.parquet")
    txt = SOTA_TABLE
    if bp is not None and len(bp):
        tables["benchmark_published"] = bp
        pub_w = sorted(set(bp.loc[bp["published"], "window"]))
        sel = bp[bp["window"].isin(pub_w)]
        txt += ("\n**Our estimates next to the published ones** (Spain, all ages, heat-related deaths in the papers' summer windows; "
                "95% CIs; `main_weekly7` = our curves with weekly deaths / 7 as in Janoš et al.; `janos_spec` = their specification "
                "refitted on our data; `age_sum` = sum of age-specific curves):\n\n"
                + md_table(sel[["window", "estimate", "an", "lo", "hi"]].sort_values(["window", "estimate"]).round(0), n=60))
        other = bp[~bp["window"].isin(pub_w) & (bp["estimate"].isin(["main", "MoMo (ISCIII) own attribution"]))]
        if len(other):
            txt += "\nEvery summer (1 June – 30 September), main estimate vs MoMo's own:\n\n" + md_table(
                other.pivot_table(index="window", columns="estimate", values="an").round(0).reset_index(), n=20)
    if ss is not None and len(ss):
        tables["dlnm_sensitivity"] = ss
        txt += ("\n**Sensitivity of the main estimates** (Spain, whole study period; attributable fractions with 95% CIs):\n\n"
                + md_table(ss.round(4), n=12))
    out["sota"] = ("Comparison with the state of the art: target, method and published estimates", txt, [])

    # ---- temporal change
    tsum, taf = _read(e / "temporal_summary.parquet"), _read(e / "temporal_af.parquet")
    if tsum is not None and len(tsum):
        tables["temporal_summary"] = tsum
        tables["temporal_province"] = _read(e / "temporal_province.parquet")
        tables["temporal_af"] = taf
        txt = ("Separate two-stage DLNMs per period; risk compared at the SAME temperatures (each province's P99 and P1 over all "
               "usable days) relative to each period's own optimum. `rr_ratio_late_vs_early` < 1 = lower risk in the later period "
               "(adaptation); pooled across provinces (REML).\n\n"
               + md_table(tsum[tsum["level"] == "spain"][["component", "period_early", "period_late", "rr_early", "rr_late",
                                                          "rr_ratio_late_vs_early", "lo", "hi", "p", "mmt_pct_early", "mmt_pct_late"]].round(3))
               + "\nBy autonomous community:\n\n" + md_table(tsum[tsum["level"] == "ccaa"][["unit", "component", "rr_ratio_late_vs_early", "lo", "hi",
                                                                                              "p", "n_prov"]].round(3), n=40))
        if taf is not None:
            txt += "\nAttributable fractions per period (Spain):\n\n" + md_table(taf[["period_fit", "component", "af", "af_lo", "af_hi", "years_used"]].round(4))
        out["temporal"] = ("Has sensitivity to heat and cold changed over time?", txt, [])

    # ---- projections
    p = o / "projections"
    imp, dec, warm = _read(p / "impacts.parquet"), _read(p / "decomposition.parquet"), _read(p / "warming.parquet")
    if imp is not None and len(imp):
        tables["projections_spain_ccaa"] = imp[(imp["level"] != "province") & imp["model"].isin(["ensemble", "none"])]
        tables["projections_province"] = imp[(imp["level"] == "province") & imp["model"].isin(["ensemble", "none"]) & (imp["stratum"] == "all")]
        mp = list(cfg.get_path("projections.map_periods", []) or [])
        mp = [x for x in mp if x in set(imp["period"])] or sorted(set(imp["period"]) - {"present"})[-2:]
        ssps = [s for s in SSP_ORDER if s in set(imp["experiment"])]
        summ = read_json(p / "summary.json", {}) or {}
        nm = sorted(set(imp["model"]) - {"ensemble", "none"})
        es = imp[(imp["level"] == "spain") & (imp["stratum"] == "all") & (imp["adaptation"] == "none") & imp["model"].isin(["ensemble", "none"])
                 & (imp["period"].isin(mp + ["present"]))]
        avail = _read(p / "cmip6_availability.parquet")
        gaps = ""
        if avail is not None and len(avail):
            ok = avail[avail["status"] == "ok"].groupby(["model", "experiment", "variable"]).size().reset_index(name="n")
            full = {(r.model, r.experiment, r.variable) for r in ok.itertuples()}
            miss_tas = [f"{m} {SSP_LABEL.get(e, e)}" for m in nm for e in ssps if (m, e, "tas") not in full]
            miss_tx = [m for m in nm if not any((m, e, "tasmax") in full for e in ssps)]
            n_comb = sum((m, e, "tas") in full for m in nm for e in ssps)
            gaps = (f" Model × scenario combinations used: {n_comb} of {len(nm) * len(ssps)}"
                    + (f" (not provided by the CDS: {', '.join(miss_tas)})" if miss_tas else "")
                    + (f"; daily maximum temperature (future alert days) not provided for {', '.join(miss_tx)}" if miss_tx else "") + ".")
        txt = (f"Future temperature-attributable deaths: the observed daily temperatures of each province shifted by the CMIP6 change "
               f"of each calendar month ({len(nm)} GCMs: {', '.join(nm)}; scenarios {', '.join(SSP_LABEL[s] for s in ssps)}).{gaps} The "
               "age-specific exposure–response curves (<65, 65–74, 75–84, 85+), and expected deaths that follow each age group's "
               "projected population (Eurostat EUROPOP2025; age-specific death rates held at today's level). `fixed` demography = "
               "today's population (climate effect only); `no_climate_change` = ageing alone. 95% empirical CIs pool GCMs and curve "
               "uncertainty. `extrap_days` = share of future days hotter than any observed day in the province (the curve is "
               "extrapolated linearly there; read results with a high share with caution).\n\n**Spain, all ages, no adaptation:**\n\n"
               + md_table(es[["experiment", "period", "demography", "component", "an", "an_lo", "an_hi", "rate100k", "af", "extrap_days"]]
                          .sort_values(["component", "experiment", "period", "demography"]).round(3), n=80))
        ad = imp[(imp["level"] == "spain") & (imp["stratum"] == "all") & (imp["model"] == "ensemble") & (imp["component"] == "heat")
                 & (imp["demography"] == "projected") & imp["period"].isin(mp)]
        if len(ad):
            txt += ("\n**Adaptation scenarios** (heat, with ageing): `heat_reduced_50` = heat risk halved (e.g. effective prevention); "
                    "`mmt_shift` = full acclimatisation (the curve moves with warming):\n\n"
                    + md_table(ad.pivot_table(index=["experiment", "period"], columns="adaptation", values="an").round(0).reset_index()))
        if dec is not None:
            tables["projections_decomposition"] = dec
            txt += ("\n**Warming vs ageing** (change in deaths per year vs today = warming alone + ageing alone + interaction):\n\n"
                    + md_table(dec[(dec["level"] == "spain") & dec["period"].isin(mp)].round(0), n=30))
        if warm is not None:
            tables["projections_warming"] = warm
        chk = _read(p / "check_present.parquet")
        if chk is not None:
            tables["projections_check_present"] = chk
            c = chk[(chk["level"] == "spain")]
            txt += ("\nConsistency check — the projection machinery on today's climate vs the DLNM attribution (ratio ≈ 1 expected): "
                    + ", ".join(f"{r.stratum} {r.component} {r.ratio_projection_vs_dlnm:.2f}" for r in c.itertuples()) + "\n")
        figs = [safe(fig_trajectories, imp), safe(fig_decomposition, dec, mp), safe(fig_ccaa_trajectories, imp, "heat"),
                safe(fig_ccaa_trajectories, imp, "net")]
        prov = imp[(imp["level"] == "province") & (imp["stratum"] == "all") & (imp["component"] == "heat") & (imp["adaptation"] == "none")]
        pres = prov[prov["experiment"] == "present"].assign(prov=lambda d: d["unit"].astype(int)).set_index("prov")["rate100k"]
        for s in [x for x in ("ssp2_4_5", "ssp5_8_5") if x in ssps] or ssps[:1]:
            panels = [("today", pres)]
            for per in mp:
                g = prov[(prov["experiment"] == s) & (prov["model"] == "ensemble") & (prov["demography"] == "projected") & (prov["period"] == per)]
                panels.append((f"{SSP_LABEL[s]}, {per}", g.assign(prov=lambda d: d["unit"].astype(int)).set_index("prov")["rate100k"]))
            figs.append(safe(fig_maps, cfg, panels, "heat-attributable deaths per 100,000 per year (ensemble, with ageing)", RED_RAMP))
            figs.append(safe(fig_ccaa_dumbbell, imp, s, mp))
        if warm is not None:
            w = warm[(warm["model"] == "ensemble") & (warm["metric"] == "tas_jja")]
            panels = [(f"{SSP_LABEL.get(s, s)}, {per}", w[(w["experiment"] == s) & (w["period"] == per)].set_index("prov")["delta"])
                      for s in ssps for per in mp[-1:]]
            figs.append(safe(fig_maps, cfg, panels, "summer (JJA) warming of daily mean temperature vs 2015–2034, °C", RED_RAMP, 0.0))
        out["projections"] = ("Projections: climate change and population ageing to 2100", txt, [x for x in figs if x])

    # ---- health-system lens
    bc, ac, fa = _read(e / "burden_capacity.parquet"), _read(e / "alert_coverage.parquet"), _read(e / "alert_days_future.parquet")
    if bc is not None:
        tables["health_system_burden_capacity"] = bc
        tables["health_system_alert_coverage"] = ac
        tables["health_system_alert_days_future"] = fa
        proj_cols = [c for c in bc.columns if c.startswith("proj_rate100k_heat_")]
        pick = next((c for c in proj_cols if "ssp2_4_5" in c and c.endswith("2041-2060")), proj_cols[0] if proj_cols else None)
        cap = [c for c in bc.columns if c not in {"ccaa", "ccaa_name", "rr_heat", "rr_cold", "af_heat", "af_cold", "rate100k_heat",
                                                  "rate100k_cold", "mmt_pct", "rate100k_heat_65p", "health_service"} and c not in proj_cols]
        txt = ("Spain's National Health System is run by 17 regional health services (+ INGESA in Ceuta and Melilla), so risk, "
               "future burden and capacity are compared per autonomous community. Burden = attributable deaths per 100,000 (all ages "
               "and 65+); projected burden from the previous section; capacity and social-vulnerability indicators from "
               f"inputs/health_system_indicators.csv ({'filled: ' + ', '.join(cap) if cap else 'not filled in yet'}).\n\n"
               + md_table(bc.round(3), n=25))
        if ac is not None and len(ac):
            txt += ("\n**Heat-health alert thresholds** (Plan Nacional 2026, inputs/heat_alert_thresholds.csv): alert days per year with "
                    "today's climate, share of heat-attributable deaths that fall on alert days (deaths outside alerts are missed by the "
                    "plan), and the temperature where the province's heat RR reaches 1.10 compared with the official threshold "
                    "(same percentile of Tmax). Thresholds refer to AEMET zone forecasts; the exposure here is population-weighted "
                    "reanalysis — expect ±1 °C.\n\n" + md_table(ac.round(2), n=60))
        figs = [safe(fig_burden_capacity, bc, pick)]
        if fa is not None and len(fa):
            mp = list(cfg.get_path("projections.map_periods", []) or [])
            for s in ("ssp2_4_5", "ssp5_8_5"):
                f = safe(fig_alerts, fa, s, [x for x in mp if x in set(fa["period"])])
                if f:
                    figs.append(f)
                    break
        out["health_system"] = ("The health-system lens: burden, preparedness and peers by autonomous community", txt, [x for x in figs if x])
    return out
