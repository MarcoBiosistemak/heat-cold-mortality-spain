"""zones, forecast decision analysis, bulletin, episodes, method analyses and the reusable benchmark."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from heatmort import panel as PN
from heatmort.models import dlnm as D

PDF_TEXT = """© Agencia Estatal de Meteorología
DETALLE DE MUNICIPIOS POR ZONAS METEOROLÓGICAS
7501 Araba/ Álava
750101 Cuenca del Nervión
750102 Llanada alavesa
002 010 036
750101 Cuenca del Nervión
01002 Amurrio
01010 Ayala/Aiara
750102 Llanada alavesa
01059 Vitoria-Gasteiz
01036 Laguardia
© Agencia Estatal de Meteorología
7548 Bizkaia
754801 Bizkaia litoral
48020 Bilbao
48044 Getxo
754802 Bizkaia interior
48027 Durango
"""


def _dlnm(cfg):
    if not (Path(cfg.path("outputs")) / "dlnm" / "blup_python.parquet").exists():
        D.run(cfg, stage="subgroups", engine="python")


def test_parse_zone_listing_and_matching():
    from heatmort.zones import meteoalerta as MA

    d = MA.parse_zone_listing(PDF_TEXT)
    assert set(d["zone_code"]) == {750101, 750102, 754801, 754802}
    assert d.groupby("zone_code").size().to_dict() == {750101: 2, 750102: 2, 754801: 2, 754802: 1}
    # a municipality listed under a zone of another province would be dropped
    assert (d["muni_code"].str[:2].astype(int) == d["zone_code"].astype(str).str[2:4].astype(int)).all()
    chk = MA.check_listing(d)
    assert chk["munis_in_2plus_zones"] == 0 and chk["n_munis"] == 7
    zt = d.drop_duplicates("zone_code")[["zone_code", "zone_name", "prov"]]
    thr = pd.DataFrame({"prov": [48, 48, 1, 1], "zone": ["interior", "litoral", "Llanada alavesa", "Cuenca del Nervión"]})
    m = MA.match_meteosalud(None, thr, zt).set_index("zone")["zone_code"].to_dict()
    assert m == {"interior": 754802, "litoral": 754801, "Llanada alavesa": 750102, "Cuenca del Nervión": 750101}


def test_zone_thresholds_synthetic(quick_cfg):
    from heatmort.zones import exposure as ZE
    from heatmort.zones import meteoalerta as MA
    from heatmort.zones import thresholds as ZT

    _dlnm(quick_cfg)
    MA.run_static(quick_cfg)
    for y in range(2014, 2020):
        ZE.daily_year(quick_cfg, y)
    ZE.consolidate(quick_cfg)
    ds = pd.read_parquet(ZE.out_dir(quick_cfg) / "zone_downscale.parquet")
    assert (ds["r2"] > 0.9).all()
    out = ZT.run(quick_cfg)
    tz = out["zone_tiers"]
    both = tz.dropna(subset=["prealert", "alert"])
    assert len(both) and (both["alert"] >= both["prealert"]).all()
    ev = out["rule_eval"]
    assert ev["share_heat_an"].dropna().between(0, 1).all()
    e = ev[(ev["mode"] == "half") & (ev["period"] == "train")].pivot_table(index="prov", columns="rule", values="alert_days_per_season")
    assert (e["alert"] <= e["prealert"] + 1e-9).all()


def test_value_and_reliability_properties():
    from heatmort.forecast import decision as DC

    rng = np.random.default_rng(0)
    y = rng.random(5000) < 0.1
    v_perf = DC.value_curve(y, y.astype(float))
    assert np.allclose(v_perf["value"].dropna(), 1.0)
    v_clim = DC.value_curve(y, np.full(len(y), y.mean()))
    assert (v_clim["value"].dropna() <= 1e-9).all()
    p = np.clip(0.1 + 0.3 * (y - 0.1) + rng.normal(0, 0.05, len(y)), 0, 1)
    mu = DC.murphy(y.astype(float), p)
    assert mu["res"] > 0 and mu["brier"] < mu["unc"]
    nb = DC.net_benefit(y, y.astype(float))
    assert (nb["net_benefit"] >= nb["treat_all"] - 1e-12).all()


def test_decision_and_episodes(quick_cfg):
    from heatmort.epi import episodes as EP
    from heatmort.forecast import decision as DC
    from heatmort.forecast import pipeline as FP

    _dlnm(quick_cfg)
    if not (Path(quick_cfg.path("outputs")) / "forecast" / "rows_perfect.parquet").exists():
        FP.run_source(quick_cfg, "perfect")
    out = DC.run(quick_cfg)
    sc = out["decision_scores"]
    assert len(sc) and sc["auc"].between(0, 1).all()
    b = out["decision_budget"]
    fixed = ~(b["model"].str.startswith("rule_") & (b["budget"] == "official_matched"))   # rules use their own days there
    assert (b["excess_selected"] <= b["excess_best_possible"] + 1e-6)[fixed].all()
    toy = pd.DataFrame({"date": pd.date_range("2019-07-01", periods=10), "tmax": [30, 36, 37, 38, 30, 36, 36, 30, 36, 37]})
    assert EP.find_episodes(toy, 35, 3) == [(pd.Timestamp("2019-07-02"), pd.Timestamp("2019-07-04"))]
    quick_cfg["episodes"] = dict(quick_cfg.get("episodes", {}) or {}, train_last_year=2017, n_sim=50)
    ep = EP.run(quick_cfg)["episodes"]
    assert len(ep) and (ep["heat_an_lo"] <= ep["heat_an"] + 1e-6).all() and (ep["heat_an"] <= ep["heat_an_hi"] + 1e-6).all()


def test_bulletin_retro_no_lookahead(quick_cfg):
    from heatmort.forecast import bulletin as BU
    from heatmort.forecast import ecmwf
    from heatmort.utils import atomic_write_parquet

    _dlnm(quick_cfg)
    fd = Path(quick_cfg.path("outputs")) / "forecast"
    if not list(fd.glob("ens_tigge_*.parquet")):
        atomic_write_parquet(ecmwf.synthetic_ensemble(quick_cfg, list(pd.date_range("2019-06-01", "2019-07-31")), members=4),
                             fd / "ens_tigge_2019.parquet")
    pan = PN.load(quick_cfg, "all")
    b = BU.compute(quick_cfg, pd.Timestamp("2019-07-01"), "tigge", [48])
    assert set(b["lead"]) == set(range(1, 11)) and (b["deaths_p10"] <= b["deaths_p90"]).all()
    assert b["p_high"].between(0, 1).all()
    # changing deaths AFTER the origin must not change the bulletin
    import heatmort.panel as PNm

    orig = PNm.load

    def altered(cfg, subgroup="all", columns=None):
        d = orig(cfg, subgroup, columns)
        if "deaths" in d:
            d.loc[d["date"] > pd.Timestamp("2019-07-01"), "deaths"] *= 2.0
        return d

    PNm.load = altered
    try:
        b2 = BU.compute(quick_cfg, pd.Timestamp("2019-07-01"), "tigge", [48])
    finally:
        PNm.load = orig
    assert np.allclose(b["deaths_mean"], b2["deaths_mean"]) and np.allclose(b["p_high"], b2["p_high"])
    html = BU.render(quick_cfg, b, b.attrs.get("zones", pd.DataFrame()), "es")
    assert "Boletín" in html and "<img" in html


def test_method_analyses(quick_cfg):
    from heatmort.methods import mechanisms as MM
    from heatmort.methods import multiverse as MV
    from heatmort.methods import precision as PR
    from heatmort.methods import weekly as WK

    _dlnm(quick_cfg)
    c, d = MM.run_rep(quick_cfg, 0, models=("gbm",))
    assert np.allclose(d["true_true"], d["truth_fwd"], rtol=0.03)
    hot = c[c["pct"] >= 99]
    assert (hot["days_above"] <= 0.012 * c.groupby("prov")["days_above"].max().reindex(hot["prov"]).to_numpy()).all()
    for prof in ("short", "displacement"):
        w = WK.lag_profile(prof)
        assert np.isclose(w.sum(), 1.0 if prof == "short" else 0.6)
    WK.run_task(quick_cfg, "short", [0])
    wk = WK.consolidate(quick_cfg)
    assert (wk["ideal_weekly"] < wk["truth"]).all()           # averaging a convex hot end loses deaths
    PR.run_task(quick_cfg, 2)
    pr = PR.consolidate(quick_cfg)["precision"]
    assert (pr["se_heat_blup"] <= pr["se_heat_s1"] * 1.5).mean() > 0.8
    assert len(MV.specs(quick_cfg)) == 576 and sum(s["is_main"] for s in MV.specs(quick_cfg)) == 1


def test_bench_leakage_and_truth(quick_cfg):
    from heatmort.bench import KnownTruthBenchmark, dlnm_method, leakage_canaries
    from heatmort.models import glm

    _dlnm(quick_cfg)
    df = PN.load(quick_cfg, "all")
    df = df[df["prov"].isin([48, 28])]

    def fit_predict(fit_panel, tr, pred_panel, te):
        out = np.full(te.sum(), np.nan)
        for p in fit_panel["prov"].unique():
            a = (fit_panel["prov"] == p).to_numpy()
            def X(d):
                w = 2 * np.pi * d["doy"].to_numpy(float) / 365.25
                return np.column_stack([np.ones(len(d)), d["tmean"].to_numpy(float), np.sin(w), np.cos(w)])
            f = glm.fit_quasipoisson(X(fit_panel[a & tr]), fit_panel.loc[a & tr, "deaths"].to_numpy(float))
            sel = (pred_panel["prov"] == p).to_numpy()
            out[sel[te]] = f.predict(X(pred_panel[sel & te]))
        return out

    res = leakage_canaries(fit_predict, df, 2018).set_index("alteration")
    assert res.loc["outcome", "pass"] and res.loc["exposure", "pass"] and res.loc["positive_control", "pass"]
    bench = KnownTruthBenchmark(quick_cfg)
    r = bench.run({"dlnm": dlnm_method(quick_cfg, n_sim=50)}, scenarios=["dlnm_truth"], reps=[0])
    s = bench.summary(r)
    nat = s[(s["level"] == "national") & (s["component"] == "heat") & (s["period"] == "all")]
    assert len(nat) == 1 and abs(nat["rel_bias"].iloc[0]) < 0.35


def test_extend_tasks_and_cli(quick_cfg):
    from heatmort import cli, extend

    assert len(extend.tasks(quick_cfg, "weekly")) == 16
    assert len(extend.tasks(quick_cfg, "precision")) == 7
    assert len(extend.tasks(quick_cfg, "zones-exposure")) == 5
    args = cli.build_parser().parse_args(["extend", "--part", "summary"])
    assert args.part == "summary"


def test_pdf_text_skips_unreadable_pages(tmp_path, monkeypatch):
    import pypdf

    from heatmort.zones import meteoalerta as MA

    class Page:
        def __init__(self, t):
            self.t = t

        def extract_text(self):
            if self.t is None:
                raise pypdf.errors.LimitReachedError("Reached maximum number of tokens per stream.")
            return self.t

    class Reader:
        def __init__(self, path):
            self.pages = [Page(None), Page(PDF_TEXT), Page(None)]

    monkeypatch.setattr(pypdf, "PdfReader", Reader)
    monkeypatch.setattr(MA, "_pdfminer_page", lambda path, i: "")
    d = MA.parse_zone_listing(MA.pdf_text(tmp_path / "x.pdf"))
    assert d["zone_code"].nunique() == 4


def test_island_zones_and_typos():
    from heatmort.zones import meteoalerta as MA

    txt = """6590 Gran Canaria
659001 Norte de Gran Canaria
35001 Agaete
35016 Palmas de Gran Canaria, Las
6454 Mallorca
645402 Norte y nordeste de Mallorca
07001 Alaró
6453 Ibiza y Formentera
645301 Ibiza y Formentera
07024 Formentera
"""
    d = MA.parse_zone_listing(txt)
    assert d.set_index("muni_code")["zone_code"].to_dict() == {"35001": 659001, "35016": 659001, "07001": 645402, "07024": 645301}
    assert set(d["prov"]) == {35, 7}
    zt = pd.DataFrame({"zone_code": [251, 252], "zone_name": ["Pirineo de Lleida", "Depresión central de Lleida"], "prov": [25, 25]})
    thr = pd.DataFrame({"prov": [25, 25], "zone": ["Depresión central de Lleida", "Pirieno de Lleida"]})
    m = MA.match_meteosalud(None, thr, zt).set_index("zone")
    assert m.loc["Pirieno de Lleida", "zone_code"] == 251 and m.loc["Pirieno de Lleida", "match_score"] > 0.5
