"""Wu et al. (2025) heat-extreme indicators on DAILY data, with health-based (Montero-style) thresholds.

Daytime = sunrise..sunset; night-time = sunset(d-1)..sunrise(d), labelled d (precedes the deaths of d).
DH = daytime-only heat extreme, NH = night-time-only, CH = compound (both). Weekly strata follow Wu's
Eq. 5: within an ISO week, a type is "consecutive" if it occurs on ≥2 consecutive days (duration class =
longest run 1/2/≥3), otherwise "non-consecutive" (count class 1/2/≥3).

Thresholds (Montero et al., as used by Wu): mortality residuals (seasonality/trend removed) are binned by
2 °C Humidex bins; the threshold is the mid-point of the lowest bin whose mean residual is significantly
above the population-mean baseline (one-sample t test, p<0.05, relaxed to 0.10), else P98. Wu applied it
IN-SAMPLE (thresholds chosen on the same data the model is then fitted on). ``montero_oos`` uses training
years only, so thresholds are never tuned on the evaluation data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ..models import dlnm as D
from ..models import glm, splines


def residuals_for_threshold(g: pd.DataFrame, rows: np.ndarray) -> np.ndarray:
    """Relative residuals (y - mu)/mu of a seasonal+trend+dow baseline without temperature."""
    t = g["time"].to_numpy(float)
    nyears = max(1, len(np.unique(g.loc[rows, "year"])))
    tb = splines.ns_df(t[rows], 4 * nyears)
    X = np.column_stack([np.ones(len(g)), tb(t), D.dow_dummies(g["dow"].to_numpy()), g["holiday"].fillna(0).to_numpy(float)])
    f = glm.fit_quasipoisson(X[rows], g.loc[rows, "deaths"].to_numpy(float), ridge=1e-8)
    mu = f.predict(X)
    return (g["deaths"].to_numpy(float) - mu) / mu


def montero_threshold(h: np.ndarray, r: np.ndarray, bin_c: float = 2.0, fallback_pct: float = 98.0,
                      alphas=(0.05, 0.10), min_n: int = 5) -> dict:
    ok = np.isfinite(h) & np.isfinite(r)
    h, r = h[ok], r[ok]
    if len(h) < 30:
        return {"threshold": float(np.nanpercentile(h, fallback_pct)) if len(h) else np.nan, "method": "fallback", "p": np.nan}
    base = r.mean()
    edges = np.arange(np.floor(h.min() / bin_c) * bin_c, h.max() + bin_c, bin_c)
    med = np.median(h)
    for a in alphas:
        for lo in edges[:-1]:
            if lo + bin_c <= med:
                continue
            sel = (h >= lo) & (h < lo + bin_c)
            if sel.sum() < min_n:
                continue
            t = stats.ttest_1samp(r[sel], base, alternative="greater")
            if t.pvalue < a:
                return {"threshold": float(lo + bin_c / 2), "method": f"montero_p{a}", "p": float(t.pvalue)}
    return {"threshold": float(np.percentile(h, fallback_pct)), "method": f"fallback_P{fallback_pct:g}", "p": np.nan}


def summer_mask(g: pd.DataFrame, weeks=(22, 35)) -> np.ndarray:
    return g["iso_week"].between(weeks[0], weeks[1]).to_numpy()


def thresholds(frames: dict[int, pd.DataFrame], cfg, train_years: list[int] | None = None) -> pd.DataFrame:
    wcfg = cfg["wu"]
    rows = []
    for prov, g in frames.items():
        use = g["use"].to_numpy(bool) & summer_mask(g, wcfg["summer_weeks"])
        if train_years is not None:
            use &= g["year"].isin(train_years).to_numpy()
        if use.sum() < 60:
            continue
        r = residuals_for_threshold(g, g["use"].to_numpy(bool) & (g["year"].isin(train_years).to_numpy() if train_years else True))
        out = {"prov": prov}
        for part in ("day", "night"):
            m = montero_threshold(g[f"humidex_{part}"].to_numpy(float)[use], r[use], wcfg["threshold_bin_c"], wcfg["fallback_pct"])
            out.update({f"thr_{part}": m["threshold"], f"method_{part}": m["method"], f"p_{part}": m["p"]})
        rows.append(out)
    return pd.DataFrame(rows)


def daily_events(g: pd.DataFrame, thr_day: float, thr_night: float) -> pd.DataFrame:
    hd = g["humidex_day"].to_numpy(float) > thr_day
    hn = g["humidex_night"].to_numpy(float) > thr_night
    ev = pd.DataFrame({"DH": hd & ~hn, "NH": hn & ~hd, "CH": hd & hn}, index=g.index)
    for k in ("DH", "NH", "CH"):
        x = ev[k].to_numpy()
        run = np.zeros(len(x), int)
        for i in range(len(x)):
            run[i] = run[i - 1] + 1 if (x[i] and i > 0) else int(x[i])
        ev[f"{k}_run"] = run
    return ev


def daily_strata(ev: pd.DataFrame) -> pd.DataFrame:
    """Daily analogue of Wu's strata: event type × (single day | part of a ≥2-day run), on the day or the day before."""
    out = {}
    for k in ("DH", "NH", "CH"):
        run = ev[f"{k}_run"].to_numpy()
        one = (run == 1).astype(float)
        multi = (run >= 2).astype(float)
        out[f"{k}_1d"] = np.maximum(one, np.r_[0, one[:-1]])
        out[f"{k}_2d+"] = np.maximum(multi, np.r_[0, multi[:-1]])
    return pd.DataFrame(out, index=ev.index)


def weekly_strata(ev: pd.DataFrame, iso_year: pd.Series, iso_week: pd.Series) -> pd.DataFrame:
    """Wu's six weekly factors (CDH, CNH, CCH, NDH, NNH, NCH), each 0 / 1 / 2 / 3 (=≥3)."""
    df = ev[["DH", "NH", "CH"]].copy()
    df["iso_year"], df["iso_week"] = iso_year.to_numpy(), iso_week.to_numpy()
    rows = []
    for (y, w), g in df.groupby(["iso_year", "iso_week"], sort=False):
        rec = {"iso_year": y, "iso_week": w}
        for k in ("DH", "NH", "CH"):
            x = g[k].to_numpy().astype(int)
            runs, cur = [], 0
            for v in x:
                if v:
                    cur += 1
                elif cur:
                    runs.append(cur)
                    cur = 0
            if cur:
                runs.append(cur)
            mx = max(runs) if runs else 0
            rec[f"C{k}"] = min(mx, 3) if mx >= 2 else 0
            rec[f"N{k}"] = min(sum(runs), 3) if (runs and mx < 2) else 0
        rows.append(rec)
    return pd.DataFrame(rows)
