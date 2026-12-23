"""Stages 3-5 on the quick synthetic panel (6 provinces x 5 years)."""
import importlib.util
import json
import os

import numpy as np
import pandas as pd
import pytest


def test_ml_cv_and_attribution(quick_cfg):
    from heatmort.models import ml_runner
    from heatmort.predstore import load

    ml_runner.run(quick_cfg, models=["baseline", "gbm", "gbm_monotone"])
    pred = load(quick_cfg)
    assert {"baseline", "gbm", "gbm_monotone"} <= set(pred["model"])
    assert set(pred["test_year"]) == {2018, 2019}
    o = quick_cfg.path("outputs") / "ml"
    tot = pd.read_parquet(o / "totals.parquet")
    pt = tot[(tot["boot"] == 0) & (tot["period"] == "all")]
    assert (pt[pt["component"] == "heat"]["an"].sum() > 0) and (pt[pt["component"] == "cold"]["an"].sum() > 0)
    assert tot["boot"].nunique() == 3                       # point + 2 bootstrap refits
    imp = pd.read_parquet(o / "shap_importance.parquet")
    assert imp.iloc[0]["group"] == "temperature" or imp["group"].eq("temperature").head(5).any()
    curves = pd.read_parquet(o / "curves.parquet")
    assert np.isclose(curves.groupby(["model", "prov"])["rr"].min(), 1.0).all()


@pytest.mark.skipif(importlib.util.find_spec("neuralforecast") is None, reason="neuralforecast not installed")
def test_deep_one_fold(quick_cfg):
    from heatmort.models import deep

    deep.run(quick_cfg, models=["nhits"], array_index=0)
    files = list((quick_cfg.path("outputs") / "forecast" / "_parts").glob("deep_nhits_f0.parquet"))
    assert files
    d = pd.read_parquet(files[0])
    assert set(d["lead"]) <= {1, 3, 7} and (d["mu"] > 0).all()


def test_forecast_perfect_and_ensemble(quick_cfg):
    from heatmort.forecast import ecmwf, pipeline

    pipeline.run(quick_cfg, "perfect")
    pipeline.run(quick_cfg, "ecmwf")
    sc = pipeline.evaluate(quick_cfg)
    main = sc[sc["test"].isna()] if "test" in sc else sc
    p = main[(main["source"] == "perfect") & (main["model"] == "dlnm_fc")]
    assert (p["auc_e1"] > 0.95).all()          # model-defined emergencies are ~trivial with a perfect forecast
    assert (p["auc_e2"] > 0.6).all()
    t = main[(main["source"] == "tigge") & (main["model"] == "dlnm_fc")].sort_values("lead")
    assert t["crps"].iloc[-1] >= t["crps"].iloc[0] - 1e-6   # skill degrades with lead under ensemble spread
    # BC-30 removes a constant bias
    obs = pd.DataFrame({"prov": 1, "date": pd.date_range("2019-01-01", periods=200), "tmean": 10.0, "tmax": 15.0,
                        "tmin": 5.0, "td_mean": 5.0, "humidex_mean": 10.0})
    ens = pd.DataFrame({"origin": obs["date"], "member": 0, "prov": 1, "lead": 1, "date": obs["date"] + pd.Timedelta(days=1),
                        "tmean": 12.0, "tmax": 17.0, "tmin": 7.0, "td_mean": 6.0, "humidex_mean": 12.0})
    bc = ecmwf.bias_correct(ens, obs, "bc30")
    assert np.allclose(bc["tmean"].iloc[60:], 10.0)


def test_validation_suite(quick_cfg):
    from heatmort.models import dlnm
    from heatmort.validation import checks, compare, runner, simulate

    dlnm.run(quick_cfg, stage="all", engine="python")
    quick_cfg["validation"]["sim"]["scenarios"] = ["null_compound"]
    quick_cfg["validation"]["sim"]["n_rep"] = 1
    quick_cfg["validation"]["sim"]["methods"] = ["dlnm", "wu"]
    task = [t for t in simulate.tasks(quick_cfg) if t["scenario"] == "null_compound"][0]
    simulate.run_task(quick_cfg, task)
    s = runner.sim_aggregate(quick_cfg)
    assert {"dlnm", "wu_daily", "wu_weekly"} <= set(s["method"])
    nat = s[(s["level"] == "national") & (s["method"] == "dlnm") & (s["component"] == "heat") & (s["period"] == "all")]
    assert abs(nat["rel_bias"].iloc[0]) < 0.35
    nc = checks.negative_control(quick_cfg)
    assert "pooled" in set(nc["prov"])
    checks.transfer(quick_cfg, array_index=0)
    compare.run(quick_cfg)
    out = quick_cfg.path("outputs") / "validation"
    pooled = pd.read_parquet(out / "cv_pooled.parquet")
    assert "skill_crps_vs_baseline" in pooled and (pooled.set_index("model").loc["gbm", "skill_crps_vs_baseline"] > 0)
    assert (out / "cv_dm_tests.parquet").exists() and (out / "momo_daily.parquet").exists()
    for k in ("cv_by_ccaa", "cv_annual", "cv_annual_summary", "cv_best_model", "cv_by_province_year"):
        assert (out / f"{k}.parquet").exists(), k
    an = pd.read_parquet(out / "cv_annual_summary.parquet")
    assert {"province", "ccaa", "spain"} <= set(an["level"]) and (an["mape"] >= 0).all()


def test_basque_and_report(quick_cfg):
    from heatmort.basque import analysis
    from heatmort.report import build

    analysis.run(quick_cfg)
    s = json.load(open(quick_cfg.path("outputs") / "basque" / "summary.json"))
    assert set(s["groups"]) == {"basque", "mediterranean"}
    ev = pd.read_parquet(quick_cfg.path("outputs") / "basque" / "events_daily.parquet")
    assert ev.loc[ev["prov"].isin([20, 48]), "burst"].sum() > 0
    html = build.run(quick_cfg)
    txt = html.read_text()
    assert "Two-stage DLNM" in txt and "data:image/png;base64" in txt
    assert "Study design: target, features and demographics" in txt
    import re

    nums = [int(n) for n in re.findall(r"<h2>(\d+)\. ", txt)]
    assert nums == list(range(1, len(nums) + 1))            # sections renumbered in reading order
    assert (html.parent / "REPORT.md").exists() and (html.parent / "report_tables.xlsx").exists()
    from heatmort import storage

    assert "files:" in storage.report(quick_cfg)


@pytest.mark.skipif(not os.environ.get("HEATMORT_SLOW"), reason="set HEATMORT_SLOW=1 for the CLI smoke test (~5 min)")
def test_cli_smoke(tmp_path, monkeypatch):
    from heatmort import cli

    monkeypatch.setenv("HEATMORT_DATA", str(tmp_path))
    with pytest.raises(SystemExit) as e:
        cli.main(["smoke", "--skip", "deep_nhits_tft", "--set", "models.deep.accelerator=cpu"])
    assert e.value.code == 0
