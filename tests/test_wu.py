import numpy as np
import pandas as pd

from heatmort.wu import indicators as I


def test_weekly_strata_classification():
    ev = pd.DataFrame({"DH": [1, 1, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0],
                       "NH": [0] * 14, "CH": [0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0]}).astype(bool)
    yr = pd.Series([2019] * 14)
    wk = pd.Series([30] * 7 + [31] * 7)
    st = I.weekly_strata(ev, yr, wk).set_index("iso_week")
    assert st.loc[30, "CDH"] == 3 and st.loc[30, "NDH"] == 0
    assert st.loc[30, "NCH"] == 2 and st.loc[30, "CCH"] == 0
    assert st.loc[31, "NDH"] == 2 and st.loc[31, "CDH"] == 0


def test_montero_detects_planted_threshold():
    rng = np.random.default_rng(0)
    h = rng.uniform(15, 40, 3000)
    r = rng.normal(0, 0.1, 3000) + 0.15 * (h > 33)
    m = I.montero_threshold(h, r)
    assert 31 <= m["threshold"] <= 35 and m["method"].startswith("montero")


def test_wu_run(quick_cfg):
    import json

    from heatmort.wu import design

    design.run(quick_cfg)
    out = quick_cfg.path("outputs") / "wu"
    s = json.load(open(out / "summary.json"))
    assert {"weekly_2stage", "weekly_pooled"} <= set(s["comparison"])
    eff = pd.read_parquet(out / "effects.parquet")
    assert {"daily_2stage", "weekly_2stage", "weekly_pooled"} <= set(eff["design"])
    # the synthetic truth has NO compound day-night effect: the daily design must not find one
    c = s["comparison"]["CH_vs_DH"]["daily_2stage(2d+)"]
    assert c is None or c["lo"] < 1.0 < c["hi"] or abs(np.log(c["ratio"])) < 0.1
