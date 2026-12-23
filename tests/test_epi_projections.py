"""Epidemiological layer, health-system inputs, projections (CMIP6 x EUROPOP x DLNM), outcome file,
yearly / by-CCAA validation tables and leave-one-CCAA-out transfer."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from heatmort import config


@pytest.fixture(scope="module")
def dlnm_groups(quick_cfg):
    """Two-stage DLNM for every age/sex subgroup (python mirror), once for this module."""
    from heatmort.models import dlnm

    if not (quick_cfg.path("outputs") / "dlnm" / "blup_python.parquet").exists() or \
            pd.read_parquet(quick_cfg.path("outputs") / "dlnm" / "blup_python.parquet")["subgroup"].nunique() < 5:
        dlnm.run(quick_cfg, stage="subgroups", engine="python")
    return quick_cfg


# ----------------------------------------------------------------------------------------- unit tests
def test_feature_names_must_exist():
    from heatmort import features

    cfg = config.load(overrides=["models.features.exposures=[tmean, wind_speed]"], synthetic=True)
    with pytest.raises(ValueError, match="wind_speed"):
        features.FeatureSpec.from_cfg(cfg)
    ok = features.FeatureSpec.from_cfg(config.load(synthetic=True), pollution=True)
    assert "ws_mean" in ok.exposures and "o3_mda8" in ok.pollutants


def test_eurostat_age_bands_and_islands():
    from heatmort.data import static as S
    from heatmort.projections import demography as D

    codes = ["TOTAL", "Y_LT5"] + [f"Y{a}-{a + 4}" for a in range(5, 100, 5)] + ["Y_GE100", "Y_GE85", "Y15-64", "Y_GE65"]
    keep = D.disjoint_bands(codes)
    assert "Y_GE100" in keep and "Y_GE85" not in keep and "Y15-64" not in keep and "Y95-99" in keep
    # a minimal JSON-stat cube: 2 projections x 2 sexes x 3 ages x 3 Balearic islands x 2 years
    dims = {"freq": ["A"], "projection": ["BSL", "LMRT"], "unit": ["NR"], "sex": ["T", "F"], "age": ["TOTAL", "Y_LT5", "Y_GE5"],
            "geo": ["ES531", "ES532", "ES533"], "time": ["2025", "2050"]}
    ids = list(dims)
    size = [len(v) for v in dims.values()]
    vals = np.arange(1, int(np.prod(size)) + 1, dtype=float)
    js = {"id": ids, "size": size, "value": vals.tolist(),
          "dimension": {k: {"category": {"index": {c: i for i, c in enumerate(v)}}} for k, v in dims.items()}}
    df = D.parse(S.parse_jsonstat(js))
    assert set(df["prov"]) == {7} and set(df["sex"]) == {"all", "F"}
    long = S.parse_jsonstat(js)
    exp = long[(long["projection"] == "BSL") & (long["sex"] == "T") & (long["age"] == "TOTAL") & (long["time"] == "2050")]["value"].sum()
    got = df[(df["sex"] == "all") & (df["age_lo"] == 0) & (df["age_hi"] == 200) & (df["year"] == 2050)]["pop"].iloc[0]
    assert got == pytest.approx(exp)


def test_synthetic_cmip6_is_read_like_the_cds(tmp_path):
    from heatmort.data import copernicus as C
    from heatmort.projections import cmip6
    from heatmort.synthetic import write_synthetic_cmip6

    cfg = config.load(synthetic=True, data_root=str(tmp_path))
    z = write_synthetic_cmip6(cfg, "mpi_esm1_2_lr", "ssp5_8_5", "tas", 2015, 2030, tmp_path / "x.zip")
    year, month, lat, lon, x = cmip6.read_monthly(C.unpack_netcdfs(z))
    assert lon.min() < 0 and np.all(np.diff(lon) > 0) and np.all(np.diff(lat) < 0)
    assert year.min() == 2015 and year.max() == 2030 and set(month) == set(range(1, 13))
    assert 0 < np.nanmean(x) < 30                      # converted to °C
    with pytest.raises(RuntimeError, match="not valid"):
        write_synthetic_cmip6(cfg, "mpi_esm1_2_lr", "bad_ssp", "tas", 2015, 2030, tmp_path / "y.zip")
    assert C.is_invalid_request("400 Client Error: the request you have submitted is not valid")
    assert not C.is_invalid_request("Connection reset by peer")


def test_outcome_file_layout(tmp_path):
    from heatmort.data import momo, outcome

    rows = []
    for d in pd.date_range("2019-01-01", "2019-01-31"):
        for prov in ("Bizkaia", "48", "Gipuzkoa"):
            if prov == "48":
                continue
            for sex in ("hombre", "mujer"):
                for age in ("65-74", "75-84", "85+"):
                    rows.append({"date": d.date(), "prov": prov, "sex": sex, "age": age, "count": 2})
    f = tmp_path / "adm.csv"
    pd.DataFrame(rows).iloc[5:].to_csv(f, index=False)          # first rows missing -> zero-filled calendar
    cfg = config.load(overrides=[f"outcome.file={f}", "outcome.name=admissions"], synthetic=True, data_root=str(tmp_path))
    d = outcome.load(cfg)
    assert set(d["prov"]) == {48, 20} and set(d["sex"]) == {"M", "F", "all"}
    s = momo.subgroup(d, sex="all", age=["65-74", "75-84", "+85"])
    assert len(s) == 2 * 31 and s["obs"].sum() == pytest.approx(2 * 31 * 2 * 3 * 2 - 5 * 2)


def test_yearly_accuracy_and_best_model():
    from heatmort.validation import compare

    rng = np.random.default_rng(0)
    rows = []
    for m, bias in (("dlnm_blup", 1.0), ("gbm", 1.03), ("baseline", 1.10)):
        for prov in (1, 20, 41):
            for d in pd.date_range("2019-01-01", "2019-12-31"):
                y = rng.poisson(20)
                rows.append({"model": m, "prov": prov, "date": d, "test_year": 2019, "y": y, "mu": 20 * bias,
                             "hot5": d.month == 7 and d.day < 10, "cold5": d.month == 1 and d.day < 10})
    p = pd.DataFrame(rows)
    p["ccaa"] = p["prov"].map({1: "PV", 20: "PV", 41: "AN"})
    an = compare.annual_accuracy(p)
    es = an[(an["level"] == "spain") & (an["season"] == "year")].set_index("model")
    assert es.loc["baseline", "pct_error"] == pytest.approx(10, abs=1.5)
    assert set(an["season"]) >= {"year", "summer_JJAS", "winter_JFM_D", "hot5_days", "cold5_days"}
    s = compare.annual_summary(an)
    assert (s["mape"] >= 0).all()
    tab = pd.DataFrame({"model": ["dlnm_blup", "gbm", "baseline"], "prov": [1, 1, 1], "crps_adj": [1.0, 0.95, 1.2], "crps": [1, 1, 1.3],
                        "crps_hot5": [2.0, 1.9, 2.5]})
    b = compare.best_model(tab, tab.rename(columns={"prov": "ccaa"}).assign(ccaa="PV"), tab.drop(columns="prov"))
    r = b[(b["level"] == "province") & (b["metric"] == "crps_adj")].iloc[0]
    assert r["best"] == "gbm" and r["gain_vs_dlnm_pct"] == pytest.approx(5.0)


# ----------------------------------------------------------------------------------------- integration
def test_epi_layer(dlnm_groups, tmp_path):
    from heatmort.epi import run as E

    cfg = dlnm_groups
    w = E.run(cfg, parts=["descriptives", "risk", "associations", "similarity", "modifiers"])
    o = cfg.path("outputs") / "epi"
    for k in ("descriptives_province", "descriptives_ccaa", "risk_province", "risk_ccaa", "curves_ccaa", "associations",
              "association_fit", "clusters_province", "modifiers"):
        assert k in w and (o / f"{k}.parquet").exists(), k
    r = pd.read_parquet(o / "risk_province.parquet")
    a = r[r["subgroup"] == "all"]
    assert (a["rr_heat"] > 1).mean() >= 0.5 and (a["rr_cold"] > 1).mean() >= 0.5
    g = r.groupby("subgroup")["rate100k_heat"].mean()
    assert g["age_85p"] > g["age_lt65"]                       # the age gradient of the synthetic truth
    assoc = pd.read_parquet(o / "associations.parquet")
    assert {"province", "ccaa", "national"} <= set(assoc["level"])
    cl = pd.read_parquet(o / "clusters_province.parquet")
    assert cl["stability"].between(0, 1).all() and cl["k"].iloc[0] >= 2


def test_projections_and_health_system(dlnm_groups, tmp_path):
    from heatmort.epi import health_system as H
    from heatmort.projections import run as PR

    cfg = dlnm_groups
    cfg["projections"].update({"models": ["mpi_esm1_2_lr", "miroc6"], "experiments": ["ssp5_8_5", "bad_ssp"],
                               "year_chunks": [[2015, 2100]], "periods": [[2041, 2060], [2081, 2100]], "n_sim": 40,
                               "min_models": 2})
    PR.run(cfg, "all")
    o = cfg.path("outputs") / "projections"
    d = pd.read_parquet(o / "impacts.parquet")
    assert {"present", "no_climate_change", "ssp5_8_5"} <= set(d["experiment"])
    es = d[(d["level"] == "spain") & (d["stratum"] == "all") & (d["adaptation"] == "none")]
    pres = es[es["experiment"] == "present"].set_index("component")["an"]
    fut = es[(es["experiment"] == "ssp5_8_5") & (es["model"] == "ensemble") & (es["demography"] == "fixed") &
             (es["period"] == "2081-2100")].set_index("component")
    assert fut.loc["heat", "an"] > pres["heat"] and fut.loc["cold", "an"] < pres["cold"]
    assert (fut["an_lo"] <= fut["an"]).all() and (fut["an"] <= fut["an_hi"]).all()
    ad = d[(d["level"] == "spain") & (d["stratum"] == "all") & (d["experiment"] == "ssp5_8_5") & (d["model"] == "ensemble") &
           (d["period"] == "2081-2100") & (d["demography"] == "fixed") & (d["component"] == "heat")].set_index("adaptation")["an"]
    assert ad["heat_reduced_50"] < ad["none"] and ad["mmt_shift"] < ad["none"]
    dec = pd.read_parquet(o / "decomposition.parquet")
    assert np.allclose(dec["change_total"], dec["change_warming"] + dec["change_ageing"] + dec["change_interaction"])
    chk = pd.read_parquet(o / "check_present.parquet")
    c = chk[(chk["level"] == "spain") & (chk["component"] == "heat") & (chk["stratum"] != "all")]
    assert c["ratio_projection_vs_dlnm"].between(0.8, 1.25).all()
    av = pd.read_parquet(o / "cmip6_availability.parquet")
    assert set(av.loc[av["experiment"] == "bad_ssp", "status"]) == {"unavailable"}
    # health-system lens with filled-in inputs
    ind = tmp_path / "hs.csv"
    ind.write_text("ccaa,ccaa_name,hospital_beds_per_1000,regional_heat_plan\nPV,País Vasco,3.4,1\nAN,Andalucía,2.6,1\n"
                   "MD,Madrid,3.0,0\nVC,Comunitat Valenciana,2.5,1\n")
    thr = tmp_path / "thr.csv"
    thr.write_text("prov,zone,threshold_tmax_c,pop_share\n48,litoral,26.4,0.7\n48,interior,32.6,0.3\n41,campiña,41.5,\n")
    cfg["inputs"] = {"health_system": str(ind), "heat_alert_thresholds": str(thr)}
    out = H.run(cfg)
    bc = out["burden_capacity"]
    assert "hospital_beds_per_1000" in bc and bc["health_service"].notna().all()
    assert any(c.startswith("proj_rate100k_heat_ssp5_8_5") for c in bc.columns)
    ac = out["alert_coverage"].set_index("prov")
    assert ac.loc[48, "threshold_tmax_c"] == pytest.approx(0.7 * 26.4 + 0.3 * 32.6)
    fa = out["alert_days_future"]
    e = fa[(fa["model"] == "ensemble") & (fa["prov"] == 41)].set_index("period")["alert_days_per_year"]
    now = fa[(fa["model"] == "observed") & (fa["prov"] == 41)]["alert_days_per_year"].iloc[0]
    assert e["2081-2100"] >= e["2041-2060"] >= now


def test_transfer_ccaa(dlnm_groups):
    from heatmort.predstore import load
    from heatmort.validation import checks

    groups = checks.ccaa_groups(dlnm_groups)
    pv = [i for i, (c, _) in enumerate(groups) if c == "PV"][0]
    checks.transfer_ccaa(dlnm_groups, array_index=pv)
    p = load(dlnm_groups)
    held = p[p["model"].isin(["dlnm_loco", "gbm_loco"])]
    assert set(held["prov"]) == {1, 20, 48} and set(held["model"]) == {"dlnm_loco", "gbm_loco"}
    assert np.isfinite(held["mu"]).all() and (held["mu"] > 0).all()


def test_eurostat_projection_check(monkeypatch):
    """heatmort check parses a small real-layout Eurostat answer exactly as the projections step does."""
    import requests

    from heatmort import checks

    ages = ["TOTAL", "Y_LT5"] + [f"Y{a}-{a + 4}" for a in range(5, 85, 5)] + ["Y_GE85"]
    dims = {"freq": ["A"], "unit": ["NR"], "projection": ["BSL"], "sex": ["T", "M", "F"], "age": ages, "geo": ["ES213"],
            "time": [str(y) for y in range(2025, 2101)]}
    size = [len(v) for v in dims.values()]
    js = {"id": list(dims), "size": size, "value": {str(i): 1000.0 for i in range(int(np.prod(size)))},
          "dimension": {k: {"category": {"index": {c: i for i, c in enumerate(v)}}} for k, v in dims.items()}}

    class R:
        def raise_for_status(self):
            pass

        def json(self):
            return js

    monkeypatch.setattr(requests, "get", lambda *a, **k: R())
    name, msg, ok = checks.eurostat_projection_check(config.load(synthetic=True))
    assert ok and "2025-2100" in msg and "18 age bands" in msg


def test_coefficients_come_from_the_python_mirror(tmp_path):
    """R's ns() is a rotation of heatmort's basis: R BLUP coefficients must never meet the Python basis."""
    from heatmort.epi import risk

    cfg = config.load(synthetic=True, data_root=str(tmp_path))
    d = cfg.path("outputs") / "dlnm"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"prov": [48], "subgroup": ["all"], "blup": [[0.1, 0.2]]}).to_parquet(d / "blup_r.parquet")
    with pytest.raises(FileNotFoundError, match="Python mirror"):
        risk.load_blup(cfg)
    pd.DataFrame({"prov": [48], "subgroup": ["all"], "blup": [[0.3, 0.4]]}).to_parquet(d / "blup_python.parquet")
    assert risk.load_blup(cfg)["blup"].iloc[0].tolist() == [0.3, 0.4]
    assert risk.engine_dir(cfg)[1] == "python"
