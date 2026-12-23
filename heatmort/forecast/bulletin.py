"""Daily heat-health mortality bulletin, per province and Meteoalerta zone, 1-10 days ahead.

  heatmort extend --part bulletin --set bulletin.origin=2026-06-22            # retro: archived ECMWF (TIGGE)
  heatmort extend --part bulletin --set bulletin.source=opendata              # live: today's ECMWF open data

For each province and lead the bulletin gives
  - the forecast daily maximum of each zone (ensemble median, 10-90%), and the probability that it reaches the
    official threshold and the pre-alert / alert tiers (province ensemble downscaled with zone_downscale.parquet,
    including its residual spread);
  - the predicted number of deaths (DLNM forecaster: BLUP curves applied to the ensemble, re-levelled by the last
    28 days' observed/expected ratio; negative-binomial mixture over members) against the expected deaths;
  - the probability of a high-mortality day (deaths above expected + the province's training-years top-quartile
    excess, event E2op of the evaluation) and the forecast heat-attributable deaths.
Models are trained on the usable years BEFORE the origin's year (no look-ahead in retro mode). Observed temperature
lags missing at the origin (reanalysis latency in live mode) are filled by persistence and counted (lags_filled).
Outputs: outputs/bulletin/bulletin_<origin>_<source>.{parquet,html}
"""
from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
import pandas as pd

from .. import metrics as M
from .. import panel as PN
from .. import provinces as P
from ..data import holidays_es
from ..models import dlnm as D
from ..utils import atomic_write_parquet, get_logger
from . import ecmwf
from .pipeline import FoldModels, _lagmat, e1_heat_an, recent_ratio

log = get_logger("bulletin")
TXT = {
    "en": {"title": "Heat-health mortality bulletin", "origin": "Forecast issued", "source": "Weather forecast",
           "prov": "Province", "lead": "Day", "date": "Date", "tmax": "Max. temp. (°C)", "deaths": "Predicted deaths",
           "expected": "Expected", "p_high": "P(high-mortality day)", "heat_an": "Heat-attributable deaths",
           "zones": "Zone forecasts: probability of reaching each threshold", "zone": "Zone", "official": "Official",
           "prealert": "Pre-alert", "alert": "Alert",
           "note": "Prototype for evaluation only. Deaths: all causes, province of residence. Probabilities come from the "
                   "50-member ECMWF ensemble and the model's predictive distribution."},
    "es": {"title": "Boletín de mortalidad por calor", "origin": "Emitido", "source": "Predicción meteorológica",
           "prov": "Provincia", "lead": "Día", "date": "Fecha", "tmax": "T. máx. (°C)", "deaths": "Defunciones previstas",
           "expected": "Esperadas", "p_high": "P(día de alta mortalidad)", "heat_an": "Defunciones atribuibles al calor",
           "zones": "Predicción por zona: probabilidad de alcanzar cada umbral", "zone": "Zona", "official": "Oficial",
           "prealert": "Prealerta", "alert": "Alerta",
           "note": "Prototipo para evaluación. Defunciones por todas las causas, provincia de residencia. Probabilidades del "
                   "conjunto de 50 miembros del ECMWF y de la distribución predictiva del modelo."},
}


def _bcfg(cfg, k, d):
    return cfg.get_path(f"bulletin.{k}", d)


def extend_frame(g: pd.DataFrame, until: pd.Timestamp) -> pd.DataFrame:
    """Append future rows (calendar + population carried forward) up to ``until``."""
    last = g["date"].max()
    if until <= last:
        return g
    dates = pd.date_range(last + pd.Timedelta(days=1), until)
    p = int(g["prov"].iloc[0])
    f = pd.DataFrame({"date": dates, "prov": p})
    f["year"], f["month"], f["doy"], f["dow"] = dates.year, dates.month, dates.dayofyear, dates.dayofweek
    f["time"] = g["time"].iloc[-1] + (dates - last).days
    hol = holidays_es.table([p], sorted(set(dates.year)))
    f["holiday"] = f["date"].isin(set(hol["date"])).astype(int)
    f["pop"] = g["pop"].iloc[-1]
    f["use"] = False
    for c in ("deaths", "base", "base_q99", "tmean", "tmax", "tmin"):
        f[c] = np.nan
    return pd.concat([g, f], ignore_index=True)


def baseline_eta(fm: FoldModels, p: int, g: pd.DataFrame, idx: np.ndarray) -> np.ndarray:
    """Intercept + seasonal/calendar part of the predictive DLNM at rows ``idx`` (no temperature term)."""
    pm, _ = fm.pm[p]
    c = pm.coef.copy()
    bc = fm.base_coef.get(p)
    if bc is not None:
        c[0] = bc[0]
        c[1 + pm.ncb:] = bc[1:]
    B = D._baseline_pred(g.iloc[idx], fm.spec, pm.t0)
    return c[0] + B @ c[1 + pm.ncb:]


def load_members(cfg, origin: pd.Timestamp, source: str, pan: pd.DataFrame) -> pd.DataFrame:
    obs = pan[["prov", "date"] + [v for v in ecmwf.VARS if v in pan]].drop_duplicates(["prov", "date"])
    hist = ecmwf.load_ensemble(cfg, "tigge")
    if source == "opendata":
        path = ecmwf.download_opendata(cfg, origin)
        live = pd.read_parquet(path)
        ens = ecmwf.bias_correct(pd.concat([hist, live]) if len(hist) else live, obs, cfg["forecast"]["bias_correction"])
    else:
        if not len(hist):
            raise FileNotFoundError("no archived TIGGE ensembles (outputs/forecast/ens_tigge_*.parquet)")
        ens = ecmwf.bias_correct(hist, obs, cfg["forecast"]["bias_correction"])
    ens["origin"] = pd.to_datetime(ens["origin"])
    e = ens[ens["origin"] == origin.normalize()]
    if not len(e):
        avail = sorted(ens["origin"].unique())
        raise ValueError(f"no ensemble for origin {origin.date()} ({source}); nearest available: "
                         f"{[str(pd.Timestamp(a).date()) for a in avail[-5:]]}")
    return e


def compute(cfg, origin: pd.Timestamp, source: str = "tigge", provinces: list[int] | None = None,
            fm: FoldModels | None = None, frames: dict | None = None) -> pd.DataFrame:
    origin = pd.Timestamp(origin).normalize()
    leads = list(range(1, int(_bcfg(cfg, "max_lead", 10)) + 1))
    provinces = [int(p) for p in (provinces or cfg["basque"]["provinces"])]
    L = int(cfg["dlnm"]["lag_max"])
    nsim = int(cfg["forecast"]["n_sim"])
    rng = np.random.default_rng(int(cfg.get("seed", 1)) + int(origin.strftime("%Y%m%d")) % 1000)
    pan = PN.load(cfg, "all")
    if frames is None:
        frames = {p: extend_frame(g, origin + pd.Timedelta(days=max(leads))) for p, g in D.province_frames(pan).items()}
    if fm is None:
        yrs = sorted(int(y) for y in pan.loc[pan["use"] & (pan["year"] < origin.year), "year"].unique())
        fm = FoldModels(cfg, {"fold": -1, "train_years": yrs, "test_year": origin.year}, frames)
    ens = load_members(cfg, origin, source, pan)
    od = Path(cfg.path("outputs")) / "zones"
    zt = pd.read_parquet(od / "zone_tiers.parquet") if (od / "zone_tiers.parquet").exists() else None
    ds = pd.read_parquet(od / "zone_downscale.parquet") if (od / "zone_downscale.parquet").exists() else None
    rows, zrows = [], []
    from scipy.stats import norm

    for p in provinces:
        if p not in fm.pm:
            continue
        g = frames[p]
        dates = g["date"].to_numpy()
        pos = np.flatnonzero(dates == np.datetime64(origin))
        if not len(pos):
            continue
        t = int(pos[0])
        e = ens[ens["prov"] == p]
        members = np.sort(e["member"].unique())
        A = {v: e.pivot_table(index="member", columns="lead", values=v).reindex(index=members, columns=leads) for v in ("tmean", "tmax")}
        y = g["deaths"].to_numpy(float)
        use = g["use"].to_numpy(bool)
        mu_dl = fm.dlnm_mu(p)
        r_dl = recent_ratio(y, mu_dl, use)[t]
        x_obs = g["tmean"].to_numpy(float)
        x_fill = pd.Series(x_obs[: t + 1]).ffill().to_numpy()
        n_filled = int(np.isnan(x_obs[max(0, t - L): t + 1]).sum())
        phi = fm.pm[p][0].phi
        coef_sims = rng.multivariate_normal(*fm.red_blup[p], size=nsim, method="svd")
        recent = float(np.nanmean(np.where(use, y, np.nan)[max(0, t - 27): t + 1])) if np.isfinite(np.where(use, y, np.nan)[max(0, t - 27): t + 1]).any() else float(np.nanmean(y[use][-28:]))
        clim_f, X0 = fm.base_glm[p]
        thr2 = fm.thr_e2_train.get(p, np.nan)
        for h in leads:
            d = t + h
            if d >= len(g):
                continue
            eta0 = baseline_eta(fm, p, g, np.array([d]))[0]
            mus, xs = [], []
            for mi in range(len(members)):
                lag = np.array([x_fill[t - (l - h)] if l >= h and t - (l - h) >= 0 else np.nan for l in range(L + 1)])
                for l in range(min(h, L + 1)):
                    lag[l] = A["tmean"].iloc[mi, leads.index(h - l)] if (h - l) in leads else np.nan
                if np.isnan(lag).any():
                    lag = pd.Series(lag).bfill().ffill().to_numpy()
                eta_cb = fm.dlnm_mu(p, lagged=lag[None, :])[0]
                mus.append(np.exp(eta0 + eta_cb) * r_dl)
                xs.append(lag[0])
            mus = np.array(mus)
            size = M.size_from_phi(mus, phi)
            size = np.broadcast_to(np.asarray(size, float), mus.shape)
            samp = M.nb_sample(rng, mus[:, None], size[:, None], max(1, 2000 // len(mus))).reshape(-1)
            mu_clim = float(clim_f.predict(X0[[d]])[0])
            base = float(g["base"].iloc[d]) if np.isfinite(g["base"].iloc[d]) else mu_clim
            an = e1_heat_an(fm, p, np.array(xs), np.full(len(xs), recent), coef_sims)
            tm = A["tmax"][h].to_numpy(float)
            rows.append({"origin": origin, "source": source, "prov": p, "province": P.name(p), "lead": h,
                         "date": pd.Timestamp(dates[d]), "tmax_med": float(np.nanmedian(tm)),
                         "tmax_p10": float(np.nanpercentile(tm, 10)), "tmax_p90": float(np.nanpercentile(tm, 90)),
                         "deaths_mean": float(mus.mean()), "deaths_p10": float(np.percentile(samp, 10)),
                         "deaths_p90": float(np.percentile(samp, 90)), "expected": base, "ratio_recent": float(r_dl),
                         "p_high": float((samp > base + thr2).mean()) if np.isfinite(thr2) else np.nan,
                         "heat_an_med": float(np.median(an)), "heat_an_p90": float(np.percentile(an, 90)),
                         "deaths_obs": float(y[d]) if np.isfinite(y[d]) else np.nan, "lags_filled": n_filled})
            if zt is not None and ds is not None:
                z = zt[zt["prov"] == p].merge(ds[["zone_code", "a", "b", "resid_sd"]], on="zone_code", how="inner")
                for r in z.itertuples():
                    mz = r.a + r.b * tm
                    zr = {"origin": origin, "prov": p, "lead": h, "date": pd.Timestamp(dates[d]), "zone_code": r.zone_code,
                          "zone_name": r.zone_name, "tmax_med": float(np.nanmedian(mz)), "tmax_p10": float(np.nanpercentile(mz, 10)),
                          "tmax_p90": float(np.nanpercentile(mz, 90))}
                    for k in ("official", "prealert", "alert"):
                        c = getattr(r, k, np.nan)
                        zr[f"thr_{k}"] = c
                        zr[f"p_{k}"] = float(np.nanmean(1 - norm.cdf((c - mz) / max(r.resid_sd, 0.3)))) if np.isfinite(c) else np.nan
                    zrows.append(zr)
    out = pd.DataFrame(rows)
    out.attrs["zones"] = pd.DataFrame(zrows)
    return out


def _png(fig) -> str:
    import matplotlib.pyplot as plt

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def render(cfg, b: pd.DataFrame, zones: pd.DataFrame, lang: str = "en") -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    T = TXT.get(lang, TXT["en"])
    origin = pd.Timestamp(b["origin"].iloc[0])
    parts = [f"<!doctype html><html><head><meta charset='utf-8'><title>{T['title']} {origin:%Y-%m-%d}</title>",
             "<style>body{font-family:system-ui,sans-serif;margin:24px;color:#222}table{border-collapse:collapse;margin:8px 0}"
             "td,th{border-bottom:1px solid #ddd;padding:3px 8px;text-align:right;font-size:13px}th{background:#f4f3ef}"
             "td:first-child,th:first-child{text-align:left}.hi{background:#fde3d6}.mid{background:#fdf1d6}"
             "h2{margin-top:28px}.note{color:#666;font-size:12px}</style></head><body>",
             f"<h1>{T['title']}</h1><p>{T['origin']}: <b>{origin:%Y-%m-%d}</b> · {T['source']}: ECMWF ENS ({b['source'].iloc[0]})</p>"]
    for p, g in b.groupby("prov"):
        g = g.sort_values("lead")
        fig, ax = plt.subplots(1, 2, figsize=(9, 2.6))
        ax[0].fill_between(g["date"], g["tmax_p10"], g["tmax_p90"], color="#EB6834", alpha=0.25)
        ax[0].plot(g["date"], g["tmax_med"], color="#EB6834")
        ax[0].set_title(T["tmax"], fontsize=9)
        ax[1].fill_between(g["date"], g["deaths_p10"], g["deaths_p90"], color="#2A78D6", alpha=0.25)
        ax[1].plot(g["date"], g["deaths_mean"], color="#2A78D6", label=T["deaths"])
        ax[1].plot(g["date"], g["expected"], color="#555", ls="--", label=T["expected"])
        if g["deaths_obs"].notna().any():
            ax[1].plot(g["date"], g["deaths_obs"], "ko", ms=3)
        ax[1].legend(fontsize=7, frameon=False)
        ax[1].set_title(T["deaths"], fontsize=9)
        for a in ax:
            a.tick_params(labelsize=7)
            a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d/%m"))
        parts.append(f"<h2>{g['province'].iloc[0]}</h2><img src='data:image/png;base64,{_png(fig)}'/>")
        parts.append(f"<table><tr><th>{T['date']}</th><th>{T['tmax']}</th><th>{T['deaths']}</th><th>{T['expected']}</th>"
                     f"<th>{T['p_high']}</th><th>{T['heat_an']}</th></tr>")
        for r in g.itertuples():
            cls = "hi" if r.p_high >= 0.3 else ("mid" if r.p_high >= 0.15 else "")
            parts.append(f"<tr class='{cls}'><td>{r.date:%a %d/%m}</td><td>{r.tmax_med:.1f} ({r.tmax_p10:.0f}–{r.tmax_p90:.0f})</td>"
                         f"<td>{r.deaths_mean:.0f} ({r.deaths_p10:.0f}–{r.deaths_p90:.0f})</td><td>{r.expected:.0f}</td>"
                         f"<td>{100 * r.p_high:.0f}%</td><td>{r.heat_an_med:.1f}</td></tr>")
        parts.append("</table>")
        if len(zones):
            z = zones[zones["prov"] == p]
            if len(z):
                parts.append(f"<p><b>{T['zones']}</b></p><table><tr><th>{T['zone']}</th><th>{T['date']}</th><th>{T['tmax']}</th>"
                             f"<th>{T['official']}</th><th>{T['prealert']}</th><th>{T['alert']}</th></tr>")
                for r in z.sort_values(["zone_name", "lead"]).itertuples():
                    def cell(k):
                        v, c = getattr(r, f"p_{k}"), getattr(r, f"thr_{k}")
                        if not np.isfinite(v):
                            return "<td>–</td>"
                        cls = "hi" if v >= 0.5 else ("mid" if v >= 0.2 else "")
                        return f"<td class='{cls}'>{100 * v:.0f}% (≥{c:.1f})</td>"
                    parts.append(f"<tr><td>{r.zone_name}</td><td>{r.date:%d/%m}</td><td>{r.tmax_med:.1f}</td>{cell('official')}"
                                 f"{cell('prealert')}{cell('alert')}</tr>")
                parts.append("</table>")
    parts.append(f"<p class='note'>{T['note']}</p></body></html>")
    return "".join(parts)


def auto_origins(cfg) -> list[pd.Timestamp]:
    """The latest archived ECMWF start 2-4 days before each Basque episode (outputs/epi/episodes.parquet)."""
    f = Path(cfg.path("outputs")) / "epi" / "episodes.parquet"
    files = sorted((Path(cfg.path("outputs")) / "forecast").glob("ens_tigge_*.parquet"))
    if not f.exists() or not files:
        return []
    ep = pd.read_parquet(f)
    provs = [int(p) for p in (_bcfg(cfg, "provinces", None) or cfg["basque"]["provinces"])]
    ep = ep[ep["prov"].isin(provs)]
    org = pd.DatetimeIndex(sorted(set(pd.concat([pd.read_parquet(x, columns=["origin"]) for x in files])["origin"])))
    out = set()
    for s in pd.to_datetime(ep["start"]):
        c = org[(org >= s - pd.Timedelta(days=4)) & (org <= s - pd.Timedelta(days=2))]
        if len(c):
            out.add(c.max())
    return sorted(out)


def run(cfg) -> list[Path]:
    src = str(_bcfg(cfg, "source", "tigge"))
    origins = _bcfg(cfg, "origins", None) or [_bcfg(cfg, "origin", None)]
    if origins == "auto":
        origins = auto_origins(cfg)
        if not origins:
            log.warning("bulletin.origins=auto: no Basque episode with an archived ensemble 2-4 days before it")
            return []
    origins = [pd.Timestamp(o) if o else pd.Timestamp.today().normalize() for o in origins]
    lang = str(_bcfg(cfg, "lang", "en"))
    provs = _bcfg(cfg, "provinces", None)
    od = Path(cfg.path("outputs")) / "bulletin"
    od.mkdir(parents=True, exist_ok=True)
    out = []
    pan = PN.load(cfg, "all")
    by_year: dict[int, list] = {}
    for o in origins:
        by_year.setdefault(o.year, []).append(o)
    for year, os_ in by_year.items():
        until = max(os_) + pd.Timedelta(days=int(_bcfg(cfg, "max_lead", 10)))
        frames = {p: extend_frame(g, until) for p, g in D.province_frames(pan).items()}
        yrs = sorted(int(y) for y in pan.loc[pan["use"] & (pan["year"] < year), "year"].unique())
        fm = FoldModels(cfg, {"fold": -1, "train_years": yrs, "test_year": year}, frames)
        for o in os_:
            try:
                b = compute(cfg, o, src, provs, fm=fm, frames=frames)
            except Exception as e:  # noqa: BLE001
                log.error("bulletin %s failed: %s", o.date(), e)
                continue
            z = b.attrs.pop("zones", pd.DataFrame())
            stem = od / f"bulletin_{o:%Y%m%d}_{src}"
            atomic_write_parquet(b, stem.with_suffix(".parquet"))
            if len(z):
                atomic_write_parquet(z, od / f"bulletin_{o:%Y%m%d}_{src}_zones.parquet")
            stem.with_suffix(".html").write_text(render(cfg, b, z, lang), encoding="utf-8")
            out.append(stem.with_suffix(".html"))
            log.info("bulletin %s written", stem.with_suffix(".html"))
    return out
