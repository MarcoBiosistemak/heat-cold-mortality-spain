"""Final comparison report: report/REPORT.md, report/report.html (self-contained, figures embedded) and
report/report_tables.xlsx — three files, whatever the number of provinces.

Sections: data & storage, climate-to-population matching (census grid vs INE, census vs GHSL weights, 65+
weights, elevation, AEMET), two-stage DLNM (MMT, heat/cold attributable deaths per province, Spain, Basque
Country), comparison with MoMo's own attribution, Wu et al. daily vs weekly, ML/DL challengers (out-of-sample
scores, calibration on extremes, DM tests, DLNM–ML agreement, SHAP), forecasting (AUC by lead for three
emergency definitions, CRPS), validation (simulation with known truth, negative control, transfer), COVID
stress test, Basque foehn/galerna case study; study design (target/features/demographics), associations of every
climatic/environmental feature with mortality, risk by age/sex/province/CCAA with maps, similarity clusters, effect
modifiers, yearly precision and best model per region, leave-one-CCAA-out deployability, projections (CMIP6 x
EUROPOP2025, maps over time, warming vs ageing), health-system lens. Every block is optional: missing outputs are
reported as "not run". Sections are numbered in reading order when the report is written.
"""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import provinces as P
from ..utils import atomic_write_text, get_logger, read_json, remove_path

log = get_logger("report")

# fixed categorical order (validated reference palette; light surface) — colour follows the entity, never the rank
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MODEL_COLOR = {"dlnm": PAL[0], "dlnm_blup": PAL[0], "dlnm_fc": PAL[0], "dlnm_prov": PAL[6], "gbm": PAL[1], "gbm_direct": PAL[1],
               "gbm_monotone": PAL[3], "ebm": PAL[2], "xgb": PAL[4], "gbm_pollution": PAL[7], "baseline": "#8a8985", "clim": "#8a8985",
               "nhits": PAL[5], "tft": PAL[6], "momo": "#52514e", "wu_daily": PAL[2], "wu_weekly": PAL[3], "dlnm_lopo": PAL[6], "gbm_lopo": PAL[7],
               "dlnm_loco": PAL[6], "gbm_loco": PAL[7]}
HEAT, COLD = "#e34948", "#2a78d6"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10,
                         "axes.titleweight": "bold", "legend.frameon": False, "lines.linewidth": 2.0})
    return plt


def _pos(x):
    return np.clip(np.nan_to_num(np.asarray(x, float)), 0, None)


def _safe(fn, *a):
    try:
        return fn(*a)
    except Exception as e:  # noqa: BLE001
        log.warning("figure %s skipped: %s", fn.__name__, e)
        return None


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _read(p: Path) -> pd.DataFrame | None:
    return pd.read_parquet(p) if p.exists() else None


def _md_table(df: pd.DataFrame, n: int = 60, digits: int = 3) -> str:
    if df is None or not len(df):
        return "_not available_\n"
    d = df.head(n).copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.{digits}g}" if abs(v) < 1e4 else f"{v:,.0f}")
    cols = list(d.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in d.itertuples(index=False)]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------------ figures
def fig_curves(curves: pd.DataFrame, blup: pd.DataFrame, ml_curves: pd.DataFrame | None, provs: list[int]) -> str | None:
    plt = _plt()
    provs = [p for p in provs if p in set(curves["prov"])][:9]
    if not provs:
        return None
    n = len(provs)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.3 * cols, 2.6 * rows), squeeze=False)
    for ax, p in zip(axes.flat, provs):
        c = curves[(curves["prov"] == p) & (curves["subgroup"] == "all")].sort_values("temp")
        ax.fill_between(c["temp"], c["rr_lo"], c["rr_hi"], color=MODEL_COLOR["dlnm"], alpha=0.15, linewidth=0)
        ax.plot(c["temp"], c["rr"], color=MODEL_COLOR["dlnm"], label="DLNM (BLUP)")
        if ml_curves is not None:
            for m in ("gbm", "gbm_monotone", "ebm"):
                mc = ml_curves[(ml_curves["prov"] == p) & (ml_curves["model"] == m)].sort_values("temp")
                if len(mc):
                    ax.plot(mc["temp"], mc["rr"], color=MODEL_COLOR[m], linewidth=1.4, label=m)
        b = blup[(blup["prov"] == p) & (blup["subgroup"] == "all")]
        if len(b):
            ax.axvline(b["mmt"].iloc[0], color=INK2, linewidth=0.8, linestyle=":")
        ax.axhline(1, color=INK2, linewidth=0.6)
        ax.set_title(P.name(p))
        ax.set_xlabel("daily mean temperature (°C)")
        ax.set_ylabel("cumulative RR (lag 0–21)")
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    axes.flat[0].legend(loc="upper center", fontsize=7)
    fig.tight_layout()
    return _png(fig)


def fig_af(ag: pd.DataFrame) -> str | None:
    if ag is None or not len(ag):
        return None
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, comp, col in ((axes[0], "heat", HEAT), (axes[1], "cold", COLD)):
        g = ag[(ag["component"] == comp) & (ag["prov"] != "ES")]
        for m in g["model"].unique():
            s = g[g["model"] == m]
            ax.errorbar(100 * s["af_dlnm"], 100 * s["af_ml"], xerr=[_pos(100 * (s["af_dlnm"] - s["af_dlnm_lo"])), _pos(100 * (s["af_dlnm_hi"] - s["af_dlnm"]))],
                        yerr=[_pos(100 * (s["af_ml"] - s["af_ml_lo"])), _pos(100 * (s["af_ml_hi"] - s["af_ml"]))],
                        fmt="o", ms=4, color=MODEL_COLOR.get(m, INK2), elinewidth=0.6, label=m)
        lim = [0, max(1e-3, 100 * np.nanmax(g[["af_dlnm_hi", "af_ml"]].to_numpy()))]
        ax.plot(lim, lim, color=INK2, linewidth=0.8)
        ax.set_title(f"{comp}-attributable fraction by province (%)")
        ax.set_xlabel("two-stage DLNM")
        ax.set_ylabel("ML counterfactual")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    return _png(fig)


def fig_momo(mon: pd.DataFrame) -> str | None:
    if mon is None or not len(mon):
        return None
    plt = _plt()
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True)
    base = mon[mon["source"] == "dlnm"].sort_values("month")
    x = pd.to_datetime(base["month"])
    for ax, comp in ((axes[0], "heat"), (axes[1], "cold")):
        ax.plot(x, base[f"momo_{comp}"], color=MODEL_COLOR["momo"], linewidth=1.6, label="MoMo")
        for src in ("dlnm", "gbm"):
            s = mon[mon["source"] == src].sort_values("month")
            if len(s):
                ax.plot(pd.to_datetime(s["month"]), s[f"an_{comp}"], color=MODEL_COLOR[src], linewidth=1.4, label=src)
        ax.set_ylabel(f"{comp} deaths / month")
        ax.legend(fontsize=7, ncol=3)
    axes[0].set_title("Temperature-attributable deaths, all study provinces: ours vs MoMo")
    fig.tight_layout()
    return _png(fig)


def fig_cv(pooled: pd.DataFrame) -> str | None:
    if pooled is None or not len(pooled):
        return None
    plt = _plt()
    d = pooled.sort_values("crps")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    y = np.arange(len(d))
    axes[0].barh(y, d["crps"], color=[MODEL_COLOR.get(m, INK2) for m in d["model"]], height=0.6)
    axes[0].set_yticks(y, d["model"])
    axes[0].set_xlabel("mean CRPS (deaths/day), lower is better")
    axes[0].set_title("Out-of-sample skill (shared folds)")
    for k, (lab, col) in enumerate((("hot5", HEAT), ("cold5", COLD))):
        axes[1].errorbar(d[f"OE_{lab}"], y + (k - 0.5) * 0.25, xerr=[_pos(d[f"OE_{lab}"] - d[f"OE_{lab}_lo"]), _pos(d[f"OE_{lab}_hi"] - d[f"OE_{lab}"])],
                         fmt="o", ms=4, color=col, elinewidth=0.8, label=f"{'hottest' if k == 0 else 'coldest'} 5% of days")
    axes[1].axvline(1, color=INK2, linewidth=0.8)
    axes[1].set_yticks(y, d["model"])
    axes[1].set_xlabel("observed / expected deaths")
    axes[1].set_title("Calibration on temperature extremes")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    return _png(fig)


def fig_forecast(scores: pd.DataFrame) -> str | None:
    if scores is None or not len(scores):
        return None
    s = scores[scores.get("test", pd.Series(index=scores.index, dtype=object)).isna()] if "test" in scores else scores
    plt = _plt()
    defs = [e for e in ("e1", "e2", "e3") if f"auc_{e}" in s]
    sources = sorted(s["source"].unique())
    fig, axes = plt.subplots(len(sources), len(defs) + 1, figsize=(3.2 * (len(defs) + 1), 2.6 * len(sources)), squeeze=False)
    titles = {"e1": "E1 Janoš (model-defined)", "e2": "E2 excess vs MoMo baseline", "e3": "E3 above MoMo q99"}
    for i, src in enumerate(sources):
        for j, e in enumerate(defs):
            ax = axes[i, j]
            for m, g in s[s["source"] == src].groupby("model"):
                g = g.dropna(subset=[f"auc_{e}"]).sort_values("lead")
                if len(g):
                    ax.plot(g["lead"], g[f"auc_{e}"], marker="o", ms=4, color=MODEL_COLOR.get(m, INK2), label=m)
            ax.set_ylim(0.45, 1.01)
            ax.set_title(f"{titles[e]} · {src}", fontsize=8)
            ax.set_xlabel("lead (days)")
            ax.set_ylabel("AUC")
        ax = axes[i, -1]
        for m, g in s[s["source"] == src].groupby("model"):
            g = g.dropna(subset=["crps"]).sort_values("lead")
            ax.plot(g["lead"], g["crps"], marker="o", ms=4, color=MODEL_COLOR.get(m, INK2), label=m)
        ax.set_title(f"CRPS · {src}", fontsize=8)
        ax.set_xlabel("lead (days)")
        axes[i, 0].legend(fontsize=6)
    fig.tight_layout()
    return _png(fig)


def fig_sim(sim: pd.DataFrame) -> str | None:
    if sim is None or not len(sim):
        return None
    plt = _plt()
    d = sim[(sim["level"] == "national") & sim["component"].isin(["heat", "cold"])]
    if not len(d):
        return None
    scen = sorted(d["scenario"].unique())
    fig, ax = plt.subplots(figsize=(10, 3.8))
    methods = sorted(d["method"].unique())
    w = 0.8 / max(1, len(methods))
    for k, m in enumerate(methods):
        g = d[d["method"] == m].groupby("scenario")["rel_bias"].median().reindex(scen)
        ax.bar(np.arange(len(scen)) + k * w, 100 * g.to_numpy(), width=w * 0.92, color=MODEL_COLOR.get(m, INK2), label=m)
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_xticks(np.arange(len(scen)) + w * (len(methods) - 1) / 2, scen)
    ax.set_ylabel("relative bias of attributable deaths (%)")
    ax.set_title("Known-truth simulation: bias by method and scenario (national, heat and cold pooled)")
    ax.legend(fontsize=7, ncol=4)
    fig.tight_layout()
    return _png(fig)


def fig_forest(df: pd.DataFrame, title: str, label_col: str, color_col: str | None = None,
               xlabel: str = "relative risk (95% CI)") -> str | None:
    if df is None or not len(df):
        return None
    plt = _plt()
    d = df.reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(d) + 1.2))
    y = np.arange(len(d))[::-1]
    cols = [MODEL_COLOR.get(str(v), PAL[0]) for v in d[color_col]] if color_col else PAL[0]
    ax.errorbar(d["rr"], y, xerr=[_pos(d["rr"] - d["rr_lo"]), _pos(d["rr_hi"] - d["rr"])], fmt="none", ecolor=INK2, elinewidth=0.8)
    ax.scatter(d["rr"], y, c=cols, s=24, zorder=3)
    ax.axvline(1, color=INK2, linewidth=0.8)
    ax.set_yticks(y, d[label_col])
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    fig.tight_layout()
    return _png(fig)


def fig_shap(imp: pd.DataFrame) -> str | None:
    if imp is None or not len(imp):
        return None
    plt = _plt()
    d = imp[(imp["model"] == "gbm") & (imp["group"] != "by_province")] if "group" in imp else imp[imp["model"] == "gbm"]
    d = d.sort_values("mean_abs_shap", ascending=False).head(15)[::-1]
    if not len(d):
        return None
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(d["feature"], d["mean_abs_shap"], color=[HEAT if g == "temperature" else "#8a8985" for g in d["group"]], height=0.6)
    ax.set_xlabel("mean |SHAP| (log-rate scale)")
    ax.set_title("LightGBM: top features (red = temperature-derived)")
    fig.tight_layout()
    return _png(fig)


def fig_age65(agw: pd.DataFrame) -> str | None:
    if agw is None or not len(agw):
        return None
    plt = _plt()
    d = agw.sort_values("hot_day_diff").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7, 0.22 * len(d) + 1.4))
    y = np.arange(len(d))
    ax.barh(y, d["hot_day_diff"], color=[HEAT if v > 0 else COLD for v in d["hot_day_diff"]], height=0.65)
    ax.axvline(0, color=INK2, linewidth=0.8)
    ax.set_yticks(y, [P.name(int(p)) for p in d["prov"]], fontsize=7)
    ax.set_xlabel("°C, 65+-weighted minus all-resident tmean on hot days (> P95)")
    ax.set_title("Exposure of residents aged 65+ vs all residents")
    fig.tight_layout()
    return _png(fig)


def fig_covid(cr: pd.DataFrame) -> str | None:
    d = cr[(cr["subgroup"] == "all") & (cr["target"] == "allcause")]
    if not len(d):
        return None
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    years = sorted(d["test_year"].unique())
    for ax, comp in zip(axes, ("heat", "cold")):
        models = sorted(d["model"].unique())
        for k, m in enumerate(models):
            g = d[d["model"] == m].sort_values("test_year")
            x = g["test_year"].to_numpy(float) + (k - (len(models) - 1) / 2) * 0.18
            ax.errorbar(x, g[f"beta_{comp}"], yerr=[_pos(g[f"beta_{comp}"] - g[f"beta_{comp}_lo"]), _pos(g[f"beta_{comp}_hi"] - g[f"beta_{comp}"])],
                        fmt="o", color=MODEL_COLOR.get(m, PAL[0]), label=m, markersize=4, elinewidth=1)
        for y_ in (2020, 2021, 2022):
            if y_ in years:
                ax.axvspan(y_ - 0.45, y_ + 0.45, color=GRID, alpha=0.6, zorder=0)
        ax.axhline(1, color=INK2, linewidth=0.8)
        ax.set_xticks(years, [str(int(v)) for v in years])
        ax.set_title(f"{comp} slope of the frozen pre-pandemic term")
    axes[0].set_ylabel("calibration slope b (95% CI)")
    axes[0].legend(loc="lower left")
    fig.tight_layout()
    return _png(fig)


# ------------------------------------------------------------------------------------------------ assembly
def run(cfg) -> Path:
    consolidate_all(cfg)
    o = cfg.path("outputs")
    rep = cfg.path("report")
    sections: list[tuple[str, str, list[str]]] = []      # (title, markdown, [png b64])
    tables: dict[str, pd.DataFrame] = {}
    eng = "r" if (o / "dlnm" / "blup_r.parquet").exists() else "python"
    blup = _read(o / "dlnm" / f"blup_{eng}.parquet")
    curves = _read(o / "dlnm" / f"curves_{eng}.parquet")
    totals = _read(o / "dlnm" / f"totals_{eng}.parquet")
    ml_curves = _read(o / "ml" / "curves.parquet")
    # ---- data
    ps = read_json(cfg.path("panel") / "panel_summary.json", {}) or {}
    audit = read_json(cfg.path("interim") / "momo_audit.json", {}) or {}
    md = (f"Panel: {ps.get('rows', 'n/a')} rows, {ps.get('provinces', 'n/a')} provinces, {ps.get('date_min', '')} – {ps.get('date_max', '')}; "
          f"COVID-19 mode: {ps.get('covid_mode', '')}; MoMo downloaded {audit.get('download_date', 'n/a')}, provisional from "
          f"{audit.get('provisional_from', 'n/a')}. Province codes in the file: {audit.get('province_code_examples', [])[:3]} …; "
          f"sex codes {audit.get('sex_codes', [])}; age codes {audit.get('age_codes', [])}.\n\n"
          f"National sanity check vs MoMo query tool: {json.dumps(audit.get('sanity', {}).get('reference_temp_attrib', {}))}\n")
    sr = o / "STORAGE_REPORT.md"
    if sr.exists():
        md += "\n" + sr.read_text()
    sections.append(("1. Data, coverage and storage", md, []))
    # ---- exposure matching
    eq = o / "exposure_quality"
    eqs = read_json(eq / "summary.json")
    if eqs:
        giv, wag, agw = _read(eq / "grid_vs_ine.parquet"), _read(eq / "weighting.parquet"), _read(eq / "age_weights.parquet")
        elv, aem = _read(eq / "elevation.parquet"), _read(eq / "aemet.parquet")
        for k, t_ in (("exposure_grid_vs_ine", giv), ("exposure_weighting", wag), ("exposure_age65", agw),
                      ("exposure_elevation", elv), ("exposure_aemet", aem)):
            if t_ is not None:
                tables[k] = t_
        txt = ("Hourly ERA5-Land fields are averaged over each province with **1-km population weights** (Eurostat Census 2021 "
               "grid; GHSL where a census total does not match INE), then aggregated to local days. Older subgroups use weights "
               "of residents aged **65+**. Headline checks:\n\n" f"```\n{json.dumps(eqs, indent=1)}\n```\n")
        if giv is not None:
            txt += "\nGrid totals vs INE (1 January 2021) and source per province:\n\n" + _md_table(
                giv[[c for c in ["prov", "src", "grid_pop", "ine_pop", "grid_ine_ratio", "grid_share65", "ine_share65", "cells"] if c in giv]], n=60)
        if wag is not None:
            txt += ("\nCensus 2021 vs GHSL weights on the ERA5-Land grid (overlap 1 = identical weights; distance between the "
                    "population-weighted centroids):\n\n" + _md_table(wag[["prov", "overlap", "centroid_km"]], n=60))
        if agw is not None:
            txt += ("\nWhat 65+ weights change (tmean_65 − tmean, °C; hot = days above the province P95):\n\n"
                    + _md_table(agw[[c for c in ["prov", "mean_diff", "summer_diff", "hot_day_diff", "cold_day_diff", "tnight_hot_day_diff", "max_abs_diff"] if c in agw]], n=60))
        if elv is not None:
            pv = elv[elv["source"] == "era5land"].pivot_table(index="prov", columns="kind", values=["dz", "dT"])
            pv.columns = [f"{a}_{b}" for a, b in pv.columns]
            txt += ("\nElevation of where people live vs the ERA5-Land cells used (dz, m) and the implied lapse-rate shift dT "
                    "(°C; constant per province, so relative risks by percentile are unchanged):\n\n"
                    + _md_table(pv.round(2).reset_index(), n=60))
        if aem is not None:
            txt += "\nAEMET stations vs population-weighted exposure (daily mean temperature):\n\n" + _md_table(aem, n=60)
        sections.append(("2. Climate-to-population matching", txt, [x for x in [_safe(fig_age65, agw)] if x]))
    # ---- DLNM
    if blup is not None and totals is not None:
        b = blup[blup["subgroup"] == "all"][["prov", "mmt", "mmt_lo", "mmt_hi", "mmt_pct", "tmean_avg", "phi"]].copy()
        b["province"] = b["prov"].map(P.name)
        t = totals[(totals["subgroup"] == "all") & (totals["period"] == "all")]
        piv = t.pivot_table(index="prov", columns="component", values=["af", "af_lo", "af_hi", "an"])
        main = b.copy()
        for comp in ("heat", "cold"):
            for k in ("an", "af", "af_lo", "af_hi"):
                if (k, comp) in piv:
                    main[f"{k}_{comp}"] = main["prov"].astype(str).map(piv[(k, comp)])
        tables["dlnm_by_province"] = main
        es = t[t["prov"] == "ES"].set_index("component")
        bq = t[t["prov"].isin([str(p) for p in P.BASQUE])].groupby("component")[["an", "deaths"]].sum()
        md = (f"Engine: **{eng}** (R dlnm + mixmeta reference; the Python mirror reproduces it — see tests). "
              "Heat = days above the province MMT, cold = below; forward perspective; 95% Monte Carlo CIs from joint draws "
              "(the meta-regression uncertainty shared by all provinces is drawn once per simulation, so national and "
              "regional sums are not falsely precise); MMT fixed at its estimate, as in attrdl.\n\n"
              "**Spain (study provinces)**\n\n" + _md_table(es.reset_index()[["component", "an", "an_lo", "an_hi", "af", "af_lo", "af_hi"]]) +
              "\n**Basque Country (sum of Araba, Gipuzkoa, Bizkaia)**\n\n" + _md_table(bq.reset_index().assign(af=lambda d: d["an"] / d["deaths"])) +
              "\n**Per province**\n\n" + _md_table(main.drop(columns=["prov"]).round(3), n=60))
        sub = totals[(totals["period"] == "all") & (totals["prov"] == "ES") & totals["component"].isin(["heat", "cold"])]
        tables["dlnm_by_subgroup"] = sub
        md += "\n**By sex and age (Spain)**\n\n" + _md_table(sub[["subgroup", "component", "an", "an_lo", "an_hi", "af"]])
        meta = read_json(o / "dlnm" / f"meta_{eng}.json", {}) or {}
        if "all" in meta:
            md += f"\nMeta-regression (all ages): I² = {meta['all'].get('I2', np.nan):.2f}, Q p = {meta['all'].get('Q_p', np.nan):.3g}, Wald tests {meta['all'].get('wald')}\n"
        provs = list(P.BASQUE) + [28, 8, 41, 46, 29, 15]
        sections.append(("3. Two-stage DLNM: optimum temperature and heat/cold-attributable deaths", md,
                         [x for x in [_safe(fig_curves, curves, blup, ml_curves, provs)] if x]))
    # ---- MoMo comparison
    v = o / "validation"
    md_ = _read(v / "momo_daily.parquet")
    ms = _read(v / "momo_seasonal.parquet")
    mm = _read(v / "momo_monthly_national.parquet")
    if md_ is not None:
        agg = md_.groupby(["source", "component"]).agg(r_daily_median=("r_daily", "median"), ours=("ours", "sum"), momo=("momo", "sum")).reset_index()
        agg["ratio_ours_to_momo"] = agg["ours"] / agg["momo"]
        tables["momo_comparison"] = agg
        txt = ("MoMo's `defunciones_atrib_exc_temp` / `_def_temp` are an EXTERNAL benchmark (never an input). "
               "Daily correlation per province (median), totals and ratio:\n\n" + _md_table(agg))
        if ms is not None:
            r = ms.groupby(["source", "component"]).apply(lambda g: np.corrcoef(g["ours"], g["momo"])[0, 1] if len(g) > 2 else np.nan).rename("r_seasonal").reset_index()
            txt += "\nSeason-by-province correlation (JJAS heat, DJFM cold):\n\n" + _md_table(r)
        sections.append(("4. Comparison with MoMo's own temperature attribution", txt, [x for x in [_safe(fig_momo, mm)] if x]))
    # ---- Wu
    ws = read_json(o / "wu" / "summary.json")
    if ws:
        att = _read(o / "wu" / "attributable.parquet")
        eff = _read(o / "wu" / "effects.parquet")
        wcv = _read(o / "wu" / "weekly_cv.parquet")
        thr = _read(o / "wu" / "thresholds.parquet")
        tables["wu_attributable"] = att
        tables["wu_effects"] = eff
        txt = ("Daily replication of Wu et al. with province-specific two-stage curves, then the same data aggregated to ISO weeks "
               "(province-specific and Wu's pooled curve). **Weekly aggregation bias** (summer heat-attributable deaths relative to the daily design):\n\n"
               f"```\n{json.dumps(ws['comparison'], indent=1)}\n```\n"
               "Collinearity of the heat terms (median VIF of the strata given the Humidex cross-basis; pooled design: correlation with weekly Humidex):\n\n"
               f"```\n{json.dumps(ws['collinearity'], indent=1)[:2500]}\n```\n")
        if thr is not None and "thr_day_std" in thr:
            txt += "\nThreshold instability (leave-one-year-out SD of the data-driven thresholds, °C):\n\n" + _md_table(thr.dropna(subset=["thr_day_std"])[["prov", "thr_day_mean", "thr_day_std", "thr_night_mean", "thr_night_std"]])
        if wcv is not None:
            txt += "\nWeekly out-of-sample Poisson deviance (Wu validated against other studies' estimates only):\n\n" + _md_table(wcv.groupby("design")["dev"].mean().reset_index())
        figs = []
        if eff is not None:
            e = eff[eff["term"].isin(["CH_2d+", "DH_2d+", "NH_2d+", "CCH_3", "CDH_3", "CNH_3"])].dropna(subset=["rr"]).copy()
            e = e[np.isfinite(e["rr_hi"]) & (e["rr_hi"] < 10)]
            e["label"] = e["design"] + " · " + e["term"]
            f = _safe(fig_forest, e, "Heat-extreme strata: daily vs weekly designs", "label")
            if f:
                figs.append(f)
        sections.append(("5. Wu et al. on daily data, and the cost of weekly aggregation", txt, figs))
    # ---- ML / DL
    cvp = _read(v / "cv_pooled.parquet")
    if cvp is not None:
        tables["cv_pooled"] = cvp
        for k in ("by_province", "basque", "by_zone", "by_fold", "dm_tests", "transfer"):
            t_ = _read(v / f"cv_{k}.parquet")
            if t_ is not None:
                tables[f"cv_{k}"] = t_
        txt = ("Every model is scored on the SAME days of the shared rolling-origin folds. `*_adj` = level-adjusted (each province-year "
               "rescaled by O/E, isolating short-term skill). O/E on the hottest/coldest 5% of days with exact 95% CIs.\n\n"
               + _md_table(cvp[[c for c in ["model", "n", "dev", "crps", "logs", "crps_adj", "cov90", "pit_dev", "OE_hot5", "OE_hot5_lo", "OE_hot5_hi",
                                            "OE_cold5", "crps_hot5", "skill_crps_vs_baseline"] if c in cvp]]))
        if "cv_dm_tests" in tables:
            txt += "\nDiebold–Mariano tests vs the two-stage DLNM (daily national losses, HAC, Holm-adjusted; block-bootstrap CI of the mean difference; negative = better than DLNM):\n\n" + _md_table(tables["cv_dm_tests"])
        if "cv_basque" in tables:
            txt += "\nBasque Country only:\n\n" + _md_table(tables["cv_basque"][["model", "n", "dev", "crps", "OE_hot5", "OE_cold5"]])
        if "cv_transfer" in tables:
            txt += "\nLeave-one-province-out transfer (last fold):\n\n" + _md_table(tables["cv_transfer"][["model", "n", "dev", "crps", "OE_hot5"]])
        ag = _read(v / "agreement_af.parquet")
        ags = _read(v / "agreement_summary.parquet")
        if ags is not None:
            tables["agreement_summary"] = ags
            txt += "\nAgreement of attributable fractions, DLNM vs ML (Lin's CCC with bootstrap CI, Bland–Altman, share of provinces with overlapping CIs):\n\n" + _md_table(ags)
        imp_ = _read(o / "ml" / "shap_importance.parquet")
        if imp_ is not None and "theme" in imp_:
            th = imp_[imp_["group"] != "by_province"].groupby(["model", "theme"])["mean_abs_shap"].sum()
            th = (th / th.groupby(level=0).transform("sum")).rename("share").reset_index()
            tables["shap_themes"] = th
            txt += ("\nWhat drives the ML predictions: share of the mean |SHAP| by feature theme (temperature, humidity/felt "
                    "temperature, wind, pollution, season, demography, province context) — the ML counterpart of the association "
                    "analysis:\n\n" + _md_table(th.pivot(index="theme", columns="model", values="share").round(3).reset_index()))
            bp = imp_[imp_["group"] == "by_province"]
            if len(bp):
                bp = bp[bp["model"] == "gbm"].pivot_table(index="prov", columns="theme", values="mean_abs_shap")
                bp = bp.div(bp.sum(axis=1), axis=0).round(3).reset_index()
                bp.insert(1, "ccaa", bp["prov"].map(P.ccaa_map()))
                tables["shap_themes_by_province"] = bp
        sections.append(("6. Machine-learning and deep-learning challengers", txt,
                         [x for x in [_safe(fig_cv, cvp), _safe(fig_af, ag), _safe(fig_shap, _read(o / "ml" / "shap_importance.parquet"))] if x]))
    # ---- forecasting
    sc = _read(o / "forecast" / "scores.parquet")
    if sc is not None:
        tables["forecast_scores"] = sc
        main = sc[sc["test"].isna()] if "test" in sc else sc
        txt = ("E1 reproduces Janoš et al. (emergency = top 25% of model-attributable deaths; mortality term known): it scores the "
               "WEATHER forecast, and with ERA5 as a perfect forecast it is ≈1 by construction. E2/E3 are outcome-based "
               "(observed excess over MoMo's independent baseline; MoMo q99 alarm) and score the whole system against what happened. "
               "E1/E2 set their top-25% threshold on the evaluation period (as Janoš et al.); E2op sets it on the training years only "
               "(what a service knows in advance) — the leak-free operational score.\n\n"
               + _md_table(main[[c for c in ["source", "model", "lead", "n", "crps", "auc_e1", "auc_e2", "auc_e2_lo", "auc_e2_hi", "bss_e2", "auc_e2op", "bss_e2op", "auc_e3", "bss_e3"] if c in main]], n=80))
        if "test" in sc:
            txt += "\nPaired tests vs dlnm_fc:\n\n" + _md_table(sc[sc["test"].notna()][[c for c in ["source", "model", "lead", "test", "diff", "p", "mean_diff"] if c in sc]], n=60)
        sections.append(("7. Forecasting deaths and emergency days", txt, [x for x in [_safe(fig_forecast, sc)] if x]))
    # ---- validation
    sim = _read(v / "sim_summary.parquet")
    nc = _read(v / "negative_control_dlnm.parquet")
    ncg = _read(v / "negative_control_gbm.parquet")
    if sim is not None or nc is not None:
        txt = ""
        if sim is not None:
            tables["simulation"] = sim
            txt += ("Semi-synthetic replicates with real exposures and a KNOWN truth: the true exposure–response curve of each "
                    "province is its FITTED all-ages DLNM curve (BLUP), so the simulated burden has the size of the real one "
                    "(`truth_mean` = mean true attributable deaths per replicate); the scenarios change the shape around it "
                    "(hockey stick with the fitted strength, extra night-heat and humidity risk, unmeasured winter epidemics). "
                    "Each method is scored in its own perspective (forward for DLNM/Wu, backward for the GBM counterfactual). "
                    "`rejection_rate` for `CH_vs_DH_logratio` under `null_compound` is the false-positive rate of the compound-heat "
                    "contrast (true value 0).\n\n"
                    + _md_table(sim[sim["level"] == "national"][[c for c in ["scenario", "method", "component", "period", "n", "truth_mean", "rel_bias", "mae_rel", "coverage", "coverage_mcse", "rejection_rate"] if c in sim]], n=80))
        if nc is not None:
            tables["negative_control_dlnm"] = nc
            txt += "\nNegative control — FUTURE temperature (t+1..t+7) in the DLNM (should be null):\n\n" + _md_table(nc)
        if ncg is not None:
            tables["negative_control_gbm"] = ncg
            txt += "\nNegative control in the GBM (attributable fraction of future temperature, should be ≈0):\n\n" + _md_table(ncg)
        sections.append(("8. Validation beyond the state of the art", txt, [x for x in [_safe(fig_sim, sim)] if x]))
    # ---- COVID stress test
    cr = _read(v / "covid_stress.parquet")
    if cr is not None and len(cr):
        cp, cs = _read(v / "covid_stress_pooled.parquet"), _read(v / "covid_stress_summer.parquet")
        tables["covid_stress"], tables["covid_stress_pooled"], tables["covid_stress_summer"] = cr, cp, cs
        keep = ["model", "target", "test_year", "beta_heat", "beta_heat_lo", "beta_heat_hi", "beta_cold", "beta_cold_lo", "beta_cold_hi",
                "frozen_gain", "oe_hot_baseline", "oe_hot_frozen", "oe_hot_recal"]
        txt = ("Models frozen on the pre-pandemic years are applied to every later year with a flexible baseline re-estimated on "
               "that year. **b = 1: the pre-pandemic heat (or cold) association still holds; b < 1: attenuated; b > 1: amplified** "
               "(cluster-robust 95% CIs, calendar weeks as clusters). 2018–2019 are normal-year references: compare the COVID years "
               "with them (the flexible within-year baseline absorbs part of the slow cold effect, so b_cold < 1 even in normal years). "
               "`frozen_gain` = share of baseline deviance explained out of sample by the frozen temperature term; O/E on the hottest 5% "
               "of days for the baseline-only, frozen and recalibrated predictions. Targets: all-cause; all-cause adjusted for same-day "
               "COVID deaths; non-COVID deaths (all-cause minus ISCIII COVID deaths by date of death).\n\n"
               + _md_table(cr[cr["subgroup"] == "all"][[c for c in keep if c in cr]].sort_values(["model", "target", "test_year"]), n=80))
        if cp is not None:
            txt += "\nPooled by period (inverse-variance) and the COVID − pre-pandemic difference:\n\n" + _md_table(
                cp[[c for c in ["model", "target", "group", "years", "beta_heat", "beta_heat_lo", "beta_heat_hi", "diff_vs_pre_heat",
                                "diff_vs_pre_heat_p", "beta_cold", "beta_cold_lo", "beta_cold_hi", "diff_vs_pre_cold", "diff_vs_pre_cold_p"] if c in cp]], n=60)
        if cs is not None:
            txt += ("\nHeat-attributable deaths, June–September of each test year (frozen pre-pandemic model; recalibrated with b_heat; "
                    "MoMo's own estimate, all-cause):\n\n" + _md_table(cs[cs["target"] == "allcause"][[c for c in ["model", "test_year", "deaths_jjas", "an_heat_frozen", "an_heat_frozen_lo",
                                                                                              "an_heat_frozen_hi", "an_heat_recal", "momo_heat_jjas"] if c in cs]], n=40))
        sections.append(("9. COVID stress test: do pre-pandemic models still see heat and cold?", txt,
                         [x for x in [_safe(fig_covid, cr)] if x]))
    # ---- Basque
    bs = read_json(o / "basque" / "summary.json")
    if bs:
        eff = _read(o / "basque" / "event_effects.parquet")
        cnt = _read(o / "basque" / "event_counts.parquet")
        tables["basque_effects"] = eff
        txt = ("Excess risk of short foehn bursts, galernas and sustained heat BEYOND the temperature level (cross-basis in the model).\n\n"
               f"```\n{json.dumps(bs.get('pooled', {}), indent=1)}\n{json.dumps(bs.get('tests', {}), indent=1)}\n```\n")
        if cnt is not None:
            txt += "\nEvent days per province (all years):\n\n" + _md_table(cnt.groupby(["group", "prov"])[["burst", "foehn_day", "galerna", "sustained"]].sum().reset_index())
        figs = []
        if eff is not None and len(eff):
            e = eff.copy()
            e["label"] = e["group"] + " · " + e["prov"].map(P.name) + " · " + e["term"]
            f = _safe(fig_forest, e, "Event effects beyond temperature (RR, 95% CI)", "label")
            if f:
                figs.append(f)
        sections.append(("10. Basque case study: foehn bursts, galernas and sustained heat", txt, figs))
    # ---- epidemiological layer: inserted in reading order, then every section is renumbered
    from . import epi_report

    try:
        extra = epi_report.sections(cfg, __import__(__name__, fromlist=["_"]), tables)
    except Exception as e:  # noqa: BLE001
        log.warning("epidemiological/projection sections skipped: %s", e)
        extra = {}
    sections = _arrange(sections, extra)
    # ---- write
    md_all = "# Temperature-related mortality in Spain — comparison report\n\n" + "\n".join(f"## {t}\n\n{m}\n" for t, m, _ in sections)
    atomic_write_text(md_all, rep / "REPORT.md")
    html = [_HTML_HEAD]
    html_body = _md_to_html(md_all, sections)
    html.append(html_body)
    html.append("</main></body></html>")
    atomic_write_text("".join(html), rep / "report.html")
    try:
        with pd.ExcelWriter(rep / "report_tables.xlsx") as xw:
            for k, t_ in tables.items():
                if t_ is not None and len(t_):
                    t_.head(200000).to_excel(xw, sheet_name=k[:31], index=False)
    except Exception as e:  # noqa: BLE001
        log.warning("Excel tables not written (%s); the parquet outputs hold the same data", e)
    log.info("report written to %s", rep)
    return rep / "report.html"


def _arrange(sections: list, extra: dict) -> list:
    """Insert the epidemiological sections after the matching core section (by its leading number) and renumber 1..n."""
    import re

    after = {"design": 1, "sota": 3, "associations": 3, "risk": 3, "temporal": 3, "similarity": 3, "modifiers": 3, "importance": 6,
             "yearly": 8, "leakage": 8, "projections": 10, "health_system": 10}
    order = ["design", "sota", "associations", "risk", "temporal", "similarity", "modifiers", "importance", "yearly", "leakage",
             "projections", "health_system"]
    out = []
    for t, m, f in sections:
        out.append((t, m, f))
        mm = re.match(r"^(\d+)\.", t)
        n = int(mm.group(1)) if mm else -1
        for k in order:
            if k in extra and after[k] == n:
                out.append(extra.pop(k))
    out += [extra[k] for k in order if k in extra]          # anchors whose core section did not run
    strip = re.compile(r"^[0-9]+[.]\s*")
    return [(str(i) + ". " + strip.sub("", t), m, f) for i, (t, m, f) in enumerate(out, 1)]


_HTML_HEAD = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Heat mortality Spain</title><style>
:root{--surface:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--rule:#e4e3df;--accent:#2a78d6}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--surface:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--rule:#3a3936;--accent:#3987e5}}
:root[data-theme="dark"]{--surface:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--rule:#3a3936;--accent:#3987e5}
body{background:var(--surface);color:var(--ink);font:15px/1.55 system-ui,-apple-system,Segoe UI,sans-serif;margin:0}
main{max-width:1080px;margin:0 auto;padding:24px 16px 80px}h1{font-size:26px}h2{font-size:19px;border-top:1px solid var(--rule);padding-top:18px;margin-top:36px}
table{border-collapse:collapse;font-size:12px;display:block;overflow-x:auto;margin:8px 0 16px}th,td{border-bottom:1px solid var(--rule);padding:3px 8px;text-align:right;white-space:nowrap}
th{color:var(--ink2);font-weight:600}td:first-child,th:first-child{text-align:left}pre{background:rgba(127,127,127,.08);padding:10px;overflow-x:auto;font-size:12px}
img{max-width:100%;height:auto;background:#fcfcfb;border-radius:4px;margin:8px 0}
</style></head><body><main>"""


def _md_to_html(md: str, sections) -> str:
    """Tiny markdown renderer (headings, paragraphs, tables, code blocks, bold) + figures after each section."""
    import html as H
    import re

    out = []
    figs_by_title = {t: f for t, _, f in sections}
    current = None
    lines = md.split("\n")
    i = 0
    in_code = False
    code: list[str] = []

    def inline(s):
        s = H.escape(s)
        s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
        s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
        return s

    def flush_figs():
        if current and figs_by_title.get(current):
            for b in figs_by_title[current]:
                out.append(f'<img alt="figure" src="data:image/png;base64,{b}">')

    while i < len(lines):
        ln = lines[i]
        if ln.startswith("```"):
            if in_code:
                out.append("<pre>" + H.escape("\n".join(code)) + "</pre>")
                code = []
            in_code = not in_code
            i += 1
            continue
        if in_code:
            code.append(ln)
            i += 1
            continue
        if ln.startswith("## "):
            flush_figs()
            current = ln[3:].strip()
            out.append(f"<h2>{inline(current)}</h2>")
        elif ln.startswith("# "):
            out.append(f"<h1>{inline(ln[2:])}</h1>")
        elif ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(lines[i])
                i += 1
            cells = [r.strip("|").split("|") for r in rows if not set(r.replace("|", "").strip()) <= set("-")]
            if cells:
                out.append("<table><thead><tr>" + "".join(f"<th>{inline(c.strip())}</th>" for c in cells[0]) + "</tr></thead><tbody>")
                out += ["<tr>" + "".join(f"<td>{inline(c.strip())}</td>" for c in r) + "</tr>" for r in cells[1:]]
                out.append("</tbody></table>")
            continue
        elif ln.strip():
            out.append(f"<p>{inline(ln)}</p>")
        i += 1
    flush_figs()
    return "\n".join(out)


# ------------------------------------------------------------------------------------------------ housekeeping
def consolidate_all(cfg) -> None:
    from .. import predstore
    from ..forecast import ecmwf, pipeline
    from ..models import dlnm, ml_runner
    from ..validation import runner

    dlnm.consolidate(cfg.path("outputs") / "dlnm")
    predstore.consolidate(cfg)
    ml_runner.consolidate(cfg)
    ecmwf.consolidate(cfg, "tigge")
    pipeline.deep_rows(cfg)
    runner.sim_aggregate(cfg)
    from .. import storage

    atomic_write_text(storage.report(cfg), cfg.path("outputs") / "STORAGE_REPORT.md")


def prune(cfg, apply: bool = False) -> None:
    """Delete transient files: raw downloads (unless storage.keep_raw), empty part directories, old logs (>30 days).
    Dry run unless --apply."""
    import time

    from .. import storage

    root = Path(cfg["paths"]["data_root"])
    victims: list[Path] = []
    if not cfg.get_path("storage.keep_raw", False):
        raw = Path(cfg["paths"]["raw"])
        kept = tuple(cfg.get_path("storage.keep_raw_sources", []) or [])
        kept_names = {"census_grid": "Eurostat_Census", "ghsl": "ghsl_pop", "gisco": "gisco_nuts3"}
        prefixes = tuple(kept_names.get(k, k) for k in kept)
        victims += [p for p in raw.rglob("*") if p.is_file() and not p.name.startswith("momo_")
                    and not (p.relative_to(raw).parts[0] in kept) and not p.name.startswith(prefixes)]
    for d in root.rglob("_parts"):
        if d.is_dir() and not any(d.iterdir()):
            victims.append(d)
    logs = Path(cfg["paths"]["logs"])
    if logs.exists():
        victims += [p for p in logs.glob("*.log") if time.time() - p.stat().st_mtime > 30 * 86400]
    size = sum(p.stat().st_size for p in victims if p.is_file())
    print(f"{'DELETING' if apply else 'would delete'} {len(victims)} files/dirs, {storage.human(size)}")
    for p in victims[:30]:
        print("  ", p)
    if apply:
        for p in victims:
            remove_path(p)
    print(storage.report(cfg))
