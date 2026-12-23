"""COVID stress test against a known truth: synthetic 2015-2021 with COVID waves and the true heat log-RR halved
in 2020-2021. The frozen pre-pandemic models must give heat slopes near 1 in 2018-2019 and clearly below 1 in
2020-2021 (all-cause and non-COVID targets)."""
import numpy as np
import pandas as pd
import pytest

from heatmort import config


@pytest.fixture(scope="module")
def covid_cfg(tmp_path_factory):
    from heatmort import synthetic
    from heatmort.utils import setup_logging

    setup_logging("WARNING")
    root = tmp_path_factory.mktemp("hm_covid")
    cfg = config.load(overrides=["provinces=[28, 41, 48, 46, 8]", "years.start=2015", "years.end=2021",
                                 "folds.test_years=[2019]", "models.gbm.n_estimators=250",
                                 "covid.stress.test_years=[2018, 2019, 2020, 2021]", "covid.stress.n_sim=60"],
                      synthetic=True, data_root=str(root))
    synthetic.make_quick(cfg, covid_heat_scale={2020: 0.5, 2021: 0.5})
    return cfg


def test_covid_deaths_in_panel(covid_cfg):
    from heatmort import panel as PN

    a = PN.load(covid_cfg, "all")
    by = a.groupby("year")[["deaths", "covid_deaths"]].sum()
    assert by.loc[2019, "covid_deaths"] == 0 and by.loc[2020, "covid_deaths"] > 0.02 * by.loc[2020, "deaths"]
    assert not a.loc[a["year"] == 2020, "use"].any()                  # COVID years excluded from the main analyses
    assert PN.load(covid_cfg, "age_85p")["covid_deaths"].isna().all()          # ISCIII ages do not match MoMo groups


def test_stress_test_recovers_attenuated_heat(covid_cfg):
    from heatmort.validation import covid

    covid.run(covid_cfg)
    v = covid_cfg.path("outputs") / "validation"
    R = pd.read_parquet(v / "covid_stress.parquet")
    P = pd.read_parquet(v / "covid_stress_pooled.parquet")
    S = pd.read_parquet(v / "covid_stress_summer.parquet")
    assert {"allcause", "allcause_adj", "noncovid"} <= set(R["target"])
    for model in ("dlnm", "gbm"):
        pre = P[(P["model"] == model) & (P["target"] == "allcause") & (P["group"] == "pre")].iloc[0]
        cov = P[(P["model"] == model) & (P["target"] == "noncovid") & (P["group"] == "covid")].iloc[0]
        assert 0.85 < pre["beta_heat"] < 1.2, (model, pre["beta_heat"])
        assert 0.3 < cov["beta_heat"] < 0.7, (model, cov["beta_heat"])              # truth 0.5
        assert cov["beta_heat_hi"] < pre["beta_heat_lo"]
        allc = P[(P["model"] == model) & (P["target"] == "allcause") & (P["group"] == "covid")].iloc[0]
        assert allc["diff_vs_pre_heat_p"] < 0.01
    r = R[(R["model"] == "dlnm") & (R["target"] == "allcause")]
    assert (r.loc[r["test_year"] <= 2019, "frozen_gain"] > 0).all()                # the frozen term helps in normal years
    assert (r.loc[r["test_year"] <= 2019, "oe_hot_baseline"] > r.loc[r["test_year"] <= 2019, "oe_hot_frozen"]).all()
    s = S[(S["model"] == "dlnm") & (S["target"] == "allcause")]
    assert (s["an_heat_frozen_lo"] <= s["an_heat_frozen"]).all() and (s["an_heat_frozen"] <= s["an_heat_frozen_hi"]).all()
    assert (s.loc[s["test_year"] >= 2020, "an_heat_recal"] < s.loc[s["test_year"] >= 2020, "an_heat_frozen"]).all()


def test_report_has_covid_section(covid_cfg):
    from heatmort.report import build

    build.run(covid_cfg)
    md = (covid_cfg.path("report") / "REPORT.md").read_text()
    assert "COVID stress test" in md and "beta_heat" in md
