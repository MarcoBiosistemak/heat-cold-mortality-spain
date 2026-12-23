"""Basque case study (Araba 1, Gipuzkoa 20, Bizkaia 48): short south-wind (foehn) heat bursts and abrupt
"galerna" cool-downs vs sustained heat — and vs Mediterranean heat in comparison provinces.

Event definitions (ERA5-Land, population-weighted, local days; thresholds in configs/default.yaml -> basque)
  foehn burst   daily Tmax ≥ climatology + 4 °C, daytime (10–18 h local) wind FROM the province's downslope
                sector (S for the Cantabrian coast, W for Valencia/Murcia, NW for Málaga: provinces.csv),
                speed ≥ 3 m/s, minimum RH ≤ 50%, in runs of ≤ 2 days (short bursts)
  galerna       a ≥ 5 °C temperature drop within 3 h with the wind turning to W–N (270–360°) 3 h later
  sustained     ≥ 3 consecutive days with mean temperature ≥ the province's P95
Risk model (per province): quasi-Poisson deaths ~ cross-basis(tmean) [as the main DLNM] + burst (lag 0–2)
+ sustained (lag 0–2) + galerna (lag 0–1) + ns(time, 8 df/yr) + dow + holiday. Event RRs are therefore
EXCESS risk beyond what the temperature level itself explains. Pooled by inverse-variance (fixed effect for
≤3 provinces) separately for the Basque and Mediterranean groups, with a z-test of the difference.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import panel as PN
from .. import provinces as P
from ..exposure import meteo
from ..models import dlnm as D
from ..models import glm, splines
from ..utils import atomic_write_parquet, get_logger, write_json

log = get_logger("basque")


def _runs(flag: np.ndarray) -> np.ndarray:
    """Length of the run each True day belongs to (0 for False)."""
    out = np.zeros(len(flag), int)
    i = 0
    while i < len(flag):
        if flag[i]:
            j = i
            while j < len(flag) and flag[j]:
                j += 1
            out[i:j] = j - i
            i = j
        else:
            i += 1
    return out


def hourly_daytime_wind(cfg, prov: int, years: list[int]) -> pd.DataFrame:
    tz = P.info(prov)["tz"]
    frames = []
    for y in years:
        f = cfg.path("interim") / f"hourly_era5land_{y}.parquet"
        if f.exists():
            h = pd.read_parquet(f, filters=[("prov", "==", prov)])
            frames.append(h)
    if not frames:
        return pd.DataFrame()
    h = pd.concat(frames).sort_values("time")
    lt = pd.DatetimeIndex(h["time"]).tz_localize("UTC").tz_convert(tz).tz_localize(None)
    h["ldate"] = lt.normalize()
    h["lhour"] = lt.hour
    day = h[(h["lhour"] >= 10) & (h["lhour"] <= 18)].groupby("ldate").agg(u_day=("u10", "mean"), v_day=("v10", "mean"),
                                                                           ws_day=("ws", "mean"))
    day["wdir_day"] = meteo.wind_from_direction(day["u_day"], day["v_day"])
    # galerna: largest 3-hour drop of the day and the wind direction 3 h after it
    ta = h.set_index("time")["ta"]
    dT3 = (ta.shift(-3) - ta).to_numpy()
    wd = meteo.wind_from_direction(h["u10"].to_numpy(), h["v10"].to_numpy())
    wd_after = pd.Series(wd).shift(-3).to_numpy()
    g = pd.DataFrame({"ldate": h["ldate"].to_numpy(), "dT3": dT3, "wd_after": wd_after})
    idx = g.dropna(subset=["dT3"]).groupby("ldate")["dT3"].idxmin()
    gal = g.loc[idx, ["ldate", "dT3", "wd_after"]].set_index("ldate").rename(columns={"dT3": "drop3h", "wd_after": "wdir_after_drop"})
    return day.join(gal).reset_index().rename(columns={"ldate": "date"})


def events(cfg, g: pd.DataFrame, prov: int) -> pd.DataFrame:
    b = cfg["basque"]
    info = P.info(prov)
    sector = P.parse_sector(info["downslope_from_deg"])
    w = hourly_daytime_wind(cfg, prov, sorted(g["year"].unique().tolist()))
    e = g[["date", "tmean", "tmax", "rh_min", "year", "use"]].merge(w, on="date", how="left")
    clim = meteo.doy_climatology(e["tmax"].where(e["use"]), e["date"])
    e["tmax_anom"] = e["tmax"] - clim
    f = b["foehn"]
    foehn = ((e["tmax_anom"] >= f["min_tmax_anom"]) & P.in_sector(e["wdir_day"].fillna(-999), sector)
             & (e["ws_day"] >= f["min_wind_ms"]) & (e["rh_min"] <= f["max_rh"])).to_numpy()
    runs = _runs(foehn)
    e["foehn_day"] = foehn
    e["burst"] = foehn & (runs <= int(f["max_duration_days"]))
    gl = b["galerna"]
    gsec = P.parse_sector(gl["wind_shift_from"])
    e["galerna"] = ((e["drop3h"] <= -float(gl["drop_c"])) & P.in_sector(e["wdir_after_drop"].fillna(-999), gsec)).to_numpy()
    if not int(info.get("galerna", 0)):
        e["galerna_possible"] = False
    s = b["sustained"]
    hot = (e["tmean"] >= np.nanpercentile(e.loc[e["use"], "tmean"], s["pct"])).to_numpy()
    e["sustained"] = hot & (_runs(hot) >= int(s["min_days"]))
    e["prov"] = prov
    return e


def _window(x: np.ndarray, lags: int) -> np.ndarray:
    out = x.astype(float).copy()
    for l in range(1, lags + 1):
        out = np.maximum(out, np.r_[np.zeros(l), x[:-l].astype(float)])
    return out


def risk_model(cfg, g: pd.DataFrame, e: pd.DataFrame) -> dict | None:
    spec = D.Spec.from_cfg(cfg)
    x = g["tmean"].to_numpy(float)
    rows = g["use"].to_numpy(bool) & np.isfinite(g["deaths"].to_numpy(float))
    if rows.sum() < 300:
        return None
    cb = splines.dlnm_temperature_basis(x[rows], spec.knots_pct, spec.L, spec.lag_nk)
    CB = cb(x)
    rows &= np.isfinite(CB).all(1)
    ev = e.set_index("date").reindex(g["date"])
    E = {"burst": _window(ev["burst"].fillna(False).to_numpy(), 2), "sustained": _window(ev["sustained"].fillna(False).to_numpy(), 2),
         "galerna": _window(ev["galerna"].fillna(False).to_numpy(), 1)}
    names = [k for k, v in E.items() if v[rows].sum() >= 3]
    B = D._baseline_attr(g, rows, spec)
    X = np.column_stack([np.ones(len(g)), CB] + [E[k][:, None] for k in names] + [B])[rows]
    keep = X.std(0) > 0
    keep[0] = True
    f = glm.fit_quasipoisson(X[:, keep], g.loc[rows, "deaths"].to_numpy(float), ridge=1e-8)
    coef = np.zeros(X.shape[1])
    coef[keep] = f.coef
    se = np.zeros(X.shape[1])
    se[keep] = np.sqrt(np.diag(f.vcov))
    out = {"prov": int(g["prov"].iloc[0]), "phi": f.phi}
    for i, k in enumerate(names):
        j = 1 + cb.ncol + i
        out[k] = (float(coef[j]), float(se[j]), int(E[k][rows].sum()))
    return out


def pool(rs: list[dict], term: str) -> dict:
    est = np.array([r[term][0] for r in rs if term in r and r[term][1] > 0])
    se = np.array([r[term][1] for r in rs if term in r and r[term][1] > 0])
    if len(est) == 0:
        return {"est": np.nan, "se": np.nan, "n_prov": 0}
    w = 1 / se ** 2
    m = float((w * est).sum() / w.sum())
    s = float(np.sqrt(1 / w.sum()))
    return {"est": m, "se": s, "rr": float(np.exp(m)), "rr_lo": float(np.exp(m - 1.96 * s)), "rr_hi": float(np.exp(m + 1.96 * s)),
            "n_prov": int(len(est)), "q_het": float((w * (est - m) ** 2).sum())}


def run(cfg) -> None:
    out = cfg.path("outputs") / "basque"
    out.mkdir(parents=True, exist_ok=True)
    df = PN.load(cfg, "all")
    frames = D.province_frames(df)
    groups = {"basque": [p for p in cfg["basque"]["provinces"] if p in frames],
              "mediterranean": [p for p in cfg["basque"]["compare_mediterranean"] if p in frames]}
    ev_all, fits = [], {"basque": [], "mediterranean": []}
    for grp, provs in groups.items():
        for p in provs:
            e = events(cfg, frames[p], p)
            ev_all.append(e.assign(group=grp))
            r = risk_model(cfg, frames[p], e)
            if r is not None:
                fits[grp].append(r)
    if not ev_all:
        log.warning("Basque case study: no provinces available")
        return
    ev = pd.concat(ev_all, ignore_index=True)
    atomic_write_parquet(ev, out / "events_daily.parquet")
    counts = ev[ev["use"]].groupby(["group", "prov", "year"])[["burst", "foehn_day", "galerna", "sustained"]].sum().reset_index()
    atomic_write_parquet(counts, out / "event_counts.parquet")
    eff_rows = []
    for grp, rs in fits.items():
        for r in rs:
            for k in ("burst", "sustained", "galerna"):
                if k in r:
                    eff_rows.append({"group": grp, "prov": r["prov"], "term": k, "est": r[k][0], "se": r[k][1], "n_days": r[k][2],
                                     "rr": np.exp(r[k][0]), "rr_lo": np.exp(r[k][0] - 1.96 * r[k][1]), "rr_hi": np.exp(r[k][0] + 1.96 * r[k][1])})
    eff = pd.DataFrame(eff_rows)
    pooled = {grp: {k: pool(rs, k) for k in ("burst", "sustained", "galerna")} for grp, rs in fits.items()}
    tests = {}
    for k in ("burst", "sustained"):
        a, b = pooled["basque"].get(k, {}), pooled["mediterranean"].get(k, {})
        if a.get("n_prov") and b.get("n_prov"):
            z = (a["est"] - b["est"]) / np.sqrt(a["se"] ** 2 + b["se"] ** 2)
            from scipy import stats

            tests[f"{k}_basque_vs_med"] = {"ratio_rr": float(np.exp(a["est"] - b["est"])), "z": float(z), "p": float(2 * stats.norm.sf(abs(z)))}
    a, b = pooled["basque"].get("burst", {}), pooled["basque"].get("sustained", {})
    if a.get("n_prov") and b.get("n_prov"):
        from scipy import stats

        z = (a["est"] - b["est"]) / np.sqrt(a["se"] ** 2 + b["se"] ** 2)
        tests["basque_burst_vs_sustained"] = {"ratio_rr": float(np.exp(a["est"] - b["est"])), "z": float(z), "p": float(2 * stats.norm.sf(abs(z)))}
    if len(eff):
        atomic_write_parquet(eff, out / "event_effects.parquet")
    write_json({"pooled": pooled, "tests": tests, "groups": groups}, out / "summary.json")
    log.info("Basque case study: %s", tests)
