"""The deep-model forecasts are leak-free BY CONSTRUCTION. A stand-in for neuralforecast records every frame
the wrapper passes: the fit data end before the first origin, every forecast frame ends at its origin, the future
frame carries exogenous variables only, and forecasts issued before a cut do not change when later deaths are
scrambled (the check that neuralforecast's cross_validation path failed)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from heatmort import folds as FO
from heatmort.models import deep


class _Model:
    pass


class NHITS(_Model):
    pass


class FakeNF:
    calls: list = []

    def __init__(self, models, freq):
        self.models = models

    def fit(self, df, static_df=None, val_size=0):
        FakeNF.calls.append(("fit", pd.to_datetime(df["ds"]).max(), None, set(df.columns)))

    def predict(self, df, static_df=None, futr_df=None):
        last = df.sort_values("ds").groupby("unique_id").tail(7)
        level = last.groupby("unique_id")["y"].mean()                 # depends on the history only
        FakeNF.calls.append(("predict", pd.to_datetime(df["ds"]).max(), pd.to_datetime(futr_df["ds"]), set(futr_df.columns)))
        f = futr_df[["unique_id", "ds"]].copy()
        f["NHITS"] = f["unique_id"].map(level).to_numpy(float) * (1 + 0.001 * futr_df["tmean"].to_numpy(float))
        f["NHITS-lo-90"], f["NHITS-hi-90"] = f["NHITS"] * 0.8, f["NHITS"] * 1.2
        return f


def test_deep_forecasts_use_only_the_past(quick_cfg, monkeypatch):
    from heatmort import panel

    monkeypatch.setattr(deep, "make_model", lambda name, cfg, n, seed_offset=0: NHITS())
    cfg = quick_cfg
    fold = FO.load(cfg)[0]
    H = int(max(cfg["forecast"]["horizons"]))
    FakeNF.calls = []
    a = deep.run_fold(cfg, "nhits", fold, nf_cls=FakeNF)
    test_start = pd.Timestamp(f"{fold['test_year']}-01-01")
    fits = [c for c in FakeNF.calls if c[0] == "fit"]
    preds = [c for c in FakeNF.calls if c[0] == "predict"]
    assert len(fits) == 1 and fits[0][1] <= test_start - pd.Timedelta(days=H)
    assert len(preds) >= 365
    for _, hist_end, fut_ds, fut_cols in preds:
        assert "y" not in fut_cols and fut_ds.min() == hist_end + pd.Timedelta(days=1)
        assert fut_ds.max() == hist_end + pd.Timedelta(days=H)
    assert len(a) and (a["origin"] < a["date"]).all() and set(a["lead"]) <= set(cfg["forecast"]["horizons"])
    # scrambling deaths after a cut leaves every forecast issued up to the cut identical
    cut = pd.Timestamp(f"{fold['test_year']}-07-15")
    df = panel.load(cfg, "all")
    d2 = df.copy()
    m = (d2["date"] > cut) & d2["deaths"].notna()
    d2.loc[m, "deaths"] = np.random.default_rng(1).permutation(d2.loc[m, "deaths"].to_numpy()) * 1.7
    monkeypatch.setattr(panel, "load", lambda cfg, sg="all", columns=None: d2)
    b = deep.run_fold(cfg, "nhits", fold, nf_cls=FakeNF)
    j = a.merge(b, on=["prov", "date", "lead"], suffixes=("_o", "_v"))
    j = j[j["origin_o"] <= cut]
    assert len(j) > 1000 and np.allclose(j["mu_o"], j["mu_v"], rtol=0, atol=0)
    late = a.merge(b, on=["prov", "date", "lead"], suffixes=("_o", "_v"))
    assert not np.allclose(late.loc[late["origin_o"] > cut + pd.Timedelta(days=7), "mu_o"],
                           late.loc[late["origin_o"] > cut + pd.Timedelta(days=7), "mu_v"])   # the test has power


def test_canary_reads_missing_probabilities_as_not_applicable():
    from heatmort.validation import leakage as LK

    nan = np.nan
    g = pd.DataFrame({"p_e2op_o": [nan, nan], "p_e2op_v": [nan, nan], "p_e3_o": [nan, nan], "p_e3_v": [nan, nan]})
    rec = {"max_rel_diff_pred": 0.0, **LK._prob_diffs(g)}
    assert LK._forecast_pass(rec, 1e-9)                         # deep rows: identical forecasts, no probabilities
    g2 = g.assign(p_e3_o=[0.1, 0.2], p_e3_v=[0.1, 0.25])
    assert not LK._forecast_pass({"max_rel_diff_pred": 0.0, **LK._prob_diffs(g2)}, 1e-9)    # a real change fails
    g3 = g.assign(p_e3_o=[0.1, 0.2], p_e3_v=[0.1, nan])
    assert not LK._forecast_pass({"max_rel_diff_pred": 0.0, **LK._prob_diffs(g3)}, 1e-9)    # appearing NaN fails
    assert not LK._forecast_pass({"max_rel_diff_pred": 0.19, **LK._prob_diffs(g)}, 1e-9)    # forecast change fails
