"""Reusable benchmark for temperature-mortality methods.

Two questions any new method should answer before its attributable numbers are used:
  1. Does it recover a KNOWN burden?  ``KnownTruthBenchmark`` keeps a panel's real exposures, calendar and
     population, replaces the deaths by draws from a known exposure-response (six scenarios) and scores any method
     against the true heat and cold attributable deaths: bias, RMSE, 95% interval coverage.
  2. Is its out-of-sample comparison free of leakage?  ``leakage_canaries`` refits a model on panels whose test-year
     (and later) outcomes or exposures were scrambled; predictions for the test year must not change.

Both work on any panel with the columns of heatmort's panel (prov, date, deaths, tmean, use, calendar, pop), so a
region or country other than Spain only needs to build that panel (docs/ADAPTING.md).

A method is a function ``method(df) -> DataFrame`` with columns prov ('ES' for the total, else the unit code as a
string), period ('all' | 'summer'), component ('heat' | 'cold'), est, lo, hi (NaN if no interval) and optionally
perspective ('forw' | 'back'; default 'forw').

    from heatmort.bench import KnownTruthBenchmark, dlnm_method
    bench = KnownTruthBenchmark(cfg)
    res = bench.run({"dlnm": dlnm_method(cfg), "mine": my_method}, scenarios=["dlnm_truth", "hockey_stick"], reps=range(20))
    print(bench.summary(res))
"""
from __future__ import annotations

import zlib
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from ..models import dlnm as D
from ..validation import simulate as S

Method = Callable[[pd.DataFrame], pd.DataFrame]
SCENARIOS = ("dlnm_truth", "hockey_stick", "night_heat", "humidity_interaction", "null_compound", "latent_epidemic")


class KnownTruthBenchmark:
    def __init__(self, cfg):
        self.cfg = cfg
        self.df0, self.pop, self.mmt, self.lvl, self.curves = S._base_panel(cfg)

    def simulate(self, scenario: str, rep: int) -> tuple[pd.DataFrame, dict]:
        """(panel with simulated deaths, truths {'forw': {...}, 'back': {...}}) keyed (prov, period, component)."""
        seed = (int(self.cfg.get("seed", 1)) * 7 + zlib.crc32(scenario.encode()) % 997 + 101 * rep) % (2 ** 31)
        df, tot = S.simulate_panel(self.cfg, self.df0, self.pop, self.mmt, self.lvl, scenario, seed, curves=self.curves)
        ud = df.loc[df["use"], ["prov", "date"]]
        return df, {"forw": S.truth_totals(tot, ud, "forw"), "back": S.truth_totals(tot, ud, "back")}

    def run(self, methods: dict[str, Method], scenarios: Iterable[str] = ("dlnm_truth",), reps: Iterable[int] = range(10)) -> pd.DataFrame:
        rows = []
        for sc in scenarios:
            for rep in reps:
                df, truths = self.simulate(sc, rep)
                for name, fn in methods.items():
                    est = fn(df)
                    for r in est.itertuples():
                        persp = getattr(r, "perspective", "forw") or "forw"
                        tr = truths[persp].get((str(r.prov), r.period, r.component))
                        if tr is None:
                            continue
                        rows.append({"scenario": sc, "rep": rep, "method": name, "prov": str(r.prov), "period": r.period,
                                     "component": r.component, "est": float(r.est), "lo": float(getattr(r, "lo", np.nan)),
                                     "hi": float(getattr(r, "hi", np.nan)), "truth": float(tr)})
        return pd.DataFrame(rows)

    @staticmethod
    def summary(res: pd.DataFrame) -> pd.DataFrame:
        return S.summarise(res)


def dlnm_method(cfg, n_sim: int = 200) -> Method:
    """The reference: two-stage DLNM with BLUPs and joint draws (forward perspective)."""
    def fn(df: pd.DataFrame) -> pd.DataFrame:
        spec = D.Spec.from_cfg(cfg)
        res = D.two_stage(df, spec, list(cfg["dlnm"]["meta_predictors"]), np.random.default_rng(1), n_sim=n_sim, with_periods=False)
        t = res["totals"]
        t = t[t["component"].isin(["heat", "cold"]) & (t["period"] == "all")]
        out = pd.DataFrame({"prov": t["prov"].astype(str), "period": "all", "component": t["component"], "est": t["an"],
                            "lo": t["an_lo"], "hi": t["an_hi"], "perspective": "forw"})
        dd = res["daily"]
        js = dd["date"].dt.month.isin([6, 7, 8, 9])
        summ = dd[js].groupby("prov")["an_heat"].sum()
        extra = pd.DataFrame({"prov": [str(p) for p in summ.index] + ["ES"], "period": "summer", "component": "heat",
                              "est": list(summ.to_numpy()) + [float(summ.sum())], "lo": np.nan, "hi": np.nan, "perspective": "forw"})
        return pd.concat([out, extra], ignore_index=True)
    return fn


def leakage_canaries(fit_predict: Callable[[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray], np.ndarray], df: pd.DataFrame,
                     test_year: int, seed: int = 1, tol: float = 1e-9) -> pd.DataFrame:
    """Generic canary test. ``fit_predict(fit_panel, train_mask, predict_panel, test_mask)`` fits on the rows
    ``train_mask`` of ``fit_panel`` and returns predictions for the rows ``test_mask`` of ``predict_panel``.
    The fitting panel is altered from the test year onwards - outcomes scrambled, or exposures scrambled - while the
    prediction panel stays the original; test predictions must be identical (within ``tol``, relative). A positive
    control (the same model allowed to train on the altered test year) shows that the check can fail."""
    df = df.sort_values(["prov", "date"]).reset_index(drop=True)
    yr = df["date"].dt.year.to_numpy()
    ok = df["use"].to_numpy(bool) & df["deaths"].notna().to_numpy()
    train, test = ok & (yr < test_year), ok & (yr == test_year)
    ref = np.asarray(fit_predict(df, train, df, test), float)
    rng = np.random.default_rng(seed)
    later = yr >= test_year
    expo = [c for c in df.columns if c.startswith(("tmean", "tmax", "tmin", "tday", "tnight", "humidex", "utci"))]
    rows = []

    def rel(pred):
        return float(np.nanmax(np.abs(pred - ref) / np.maximum(np.abs(ref), 1e-12))) if len(ref) else 0.0

    for name, cols in (("outcome", ["deaths"]), ("exposure", expo)):
        alt = df.copy()
        for c in cols:
            alt.loc[later, c] = rng.permutation(alt.loc[later, c].to_numpy()) * (1.3 if c == "deaths" else 1.0)
        r = rel(np.asarray(fit_predict(alt, train, df, test), float))
        rows.append({"alteration": name, "max_rel_change": r, "pass": bool(r <= tol)})
    alt = df.copy()
    alt.loc[later, "deaths"] = rng.permutation(alt.loc[later, "deaths"].to_numpy()) * 1.3
    r = rel(np.asarray(fit_predict(alt, train | test, df, test), float))
    rows.append({"alteration": "positive_control", "max_rel_change": r, "pass": bool(r > tol)})
    return pd.DataFrame(rows)
