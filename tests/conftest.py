"""Shared fixtures: a quick synthetic panel built through the real code path (hourly -> daily -> MoMo CSV ->
parser -> panel), 6 provinces x 5 years, created once per test session."""
from __future__ import annotations

import os
import shutil

import pytest

from heatmort import config
from heatmort.utils import setup_logging

QUICK_PROVS = [1, 20, 48, 41, 28, 46]
QUICK = ["provinces=" + str(QUICK_PROVS), "years.start=2015", "years.end=2019", "folds.test_years=[2018, 2019]",
         "dlnm.n_sim=200", "models.gbm.n_estimators=150", "models.gbm.n_boot=2", "models.gbm.shap_sample=300",
         "models.ebm.max_bins=32", "models.ebm.interactions=2", "models.deep.max_steps=10", "models.deep.input_size=28",
         "models.deep.horizon=7", "models.deep.batch_size=4", "forecast.horizons=[1, 3, 7]", "forecast.n_sim=20",
         "validation.sim.n_rep=2", "validation.sim.provinces_per_rep=4", "validation.sim.years=[2015, 2016, 2017, 2018, 2019]",
         "validation.n_boot=50", "sources.tigge.members=4", "validation.sim.dlnm_n_sim=50", "basque.provinces=[1, 20, 48]", "basque.compare_mediterranean=[46, 41]"]


@pytest.fixture(scope="session")
def quick_cfg(tmp_path_factory):
    setup_logging("WARNING")
    root = tmp_path_factory.mktemp("hm_quick")
    cfg = config.load(overrides=QUICK, synthetic=True, data_root=str(root))
    from heatmort import synthetic

    synthetic.make_quick(cfg)
    from heatmort import folds

    folds.write(cfg)
    yield cfg
    if not os.environ.get("HEATMORT_KEEP_TEST_DATA"):
        shutil.rmtree(root, ignore_errors=True)


@pytest.fixture()
def tmp_cfg(tmp_path):
    return config.load(overrides=["provinces=[48, 41]", "years.start=2018", "years.end=2019"], synthetic=True,
                       data_root=str(tmp_path))
