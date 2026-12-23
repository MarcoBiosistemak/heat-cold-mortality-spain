import gzip

import numpy as np
import pandas as pd
import pytest

from heatmort.data import momo

REAL_ROWS = '''ambito,"cod_ambito","cod_ine_ambito","nombre_ambito","cod_sexo","nombre_sexo","cod_gedad","nombre_gedad","fecha_defuncion","defunciones_observadas","defunciones_estimadas_base","defunciones_estimadas_base_q01","defunciones_estimadas_base_q99","defunciones_atrib_exc_temp","defunciones_atrib_def_temp"
ccaa,"AN",1,"Andalucía","1","hombres","+65","edad >= 65","2015-01-01",108.88,83.25,63,105,0,5.5
ccaa,"AN",1,"Andalucía","1","hombres","+85","edad >= 85","2015-01-01",35.57,27.39,16,40,0,1.61
ccaa,"AN",1,"Andalucía","1","hombres","0-14","edad 0-14","2015-01-01",0,0.61,0,3,0,0
ccaa,"AN",1,"Andalucía","1","hombres","15-44","edad 15-44","2015-01-01",3.05,3.06,0,8,0,0.02
ccaa,"AN",1,"Andalucía","1","hombres","45-64","edad 45-64","2015-01-01",29.44,17.47,9,28,0,0.6
ccaa,"AN",1,"Andalucía","1","hombres","65-74","edad 65-74","2015-01-01",32.5,19.73,10,31,0,1.23
ccaa,"AN",1,"Andalucía","1","hombres","75-84","edad 75-84","2015-01-01",41.69,34.15,21,48,0,2.08
provincia,"SE",41,"Sevilla","1","hombres","75-84","edad 75-84","2015-01-01",11.5,10.1,4,18,0,0.4
provincia,"BI",48,"Bizkaia","6","mujeres","+85","edad >= 85","2015-01-01",7.25,6.9,2,13,0,0.2
'''


def test_real_header_rows_utf8(tmp_path):
    p = tmp_path / "m.csv.gz"
    with gzip.open(p, "wt", encoding="utf-8") as fh:
        fh.write(REAL_ROWS)
    assert momo._header_ok(REAL_ROWS.splitlines()[0])
    df = momo.read_raw(p)
    assert df.loc[df["ambito"] == "ccaa", "nombre_ambito"].iloc[0] == "Andalucía"   # not AndalucÃ­a
    prov, agg, audit = momo.harmonise(df)
    assert sorted(prov["prov"].unique()) == [41, 48]
    assert set(prov["sex"]) == {"M", "F"}
    assert prov.loc[prov["prov"] == 41, "obs"].iloc[0] == pytest.approx(11.5)
    assert len(agg) == 7 and audit["non_integer_obs_share"] > 0


def test_mojibake_file_is_repaired(tmp_path):
    p = tmp_path / "m.csv"
    p.write_text(REAL_ROWS.replace("Andalucía", "AndalucÃ\xada"), encoding="utf-8")
    df = momo.read_raw(p)
    assert (df["nombre_ambito"] == "Andalucía").any()


def test_overlapping_ages_never_summed():
    d = pd.DataFrame({"prov": 1, "date": pd.Timestamp("2020-01-01"), "sex": "all",
                      "age": ["+65", "+85", "65-74", "75-84", "0-14", "15-44", "45-64"],
                      "obs": [10.0, 3, 4, 3, 0.5, 1, 2], "base": 1.0, "base_q01": 0.0, "base_q99": 2.0,
                      "momo_heat": 0.0, "momo_cold": 0.0})
    with pytest.raises(ValueError):
        momo.subgroup(d, "all", ["+65"])                       # overlapping group refused
    s = momo.subgroup(d, "all", "all")                         # built from the disjoint set only
    assert s["obs"].iloc[0] == pytest.approx(3 + 4 + 3 + 0.5 + 1 + 2)   # never adds +65
    with pytest.raises(ValueError):                            # +85 missing -> cannot build 'all'
        momo.subgroup(d[d["age"] != "+85"], "all", "all")
    s = momo.subgroup(d, "all", ["65-74", "75-84", "+85"])
    assert s["obs"].iloc[0] == pytest.approx(10.0)            # equals MoMo's own +65


def test_discover_links():
    html = '<p>Los datos están disponibles <a href="/public/momo/data">aquí</a> en formato CSV, y se actualizan</p>'
    assert momo.discover_links(html, "https://momo.isciii.es/panel_momo/")[0] == "https://momo.isciii.es/public/momo/data"


def test_synthetic_momo_roundtrip(quick_cfg):
    prov = pd.read_parquet(quick_cfg.path("interim") / "deaths_province.parquet")
    truth = pd.read_parquet(quick_cfg.path("interim") / "synthetic_truth.parquet")
    s = momo.subgroup(prov, "all", "all")
    t = truth.groupby(["prov", "date"])["obs"].sum().reset_index()
    m = s.merge(t, on=["prov", "date"], suffixes=("", "_t"))
    assert np.allclose(m["obs"], m["obs_t"], atol=0.05)
    men = momo.subgroup(prov, "M", "all")
    women = momo.subgroup(prov, "F", "all")
    assert np.isclose(men["obs"].sum() + women["obs"].sum(), s["obs"].sum(), rtol=1e-6)
    audit = __import__("json").load(open(quick_cfg.path("interim") / "momo_audit.json"))
    assert audit["n_provinces"] == 6 and not audit["unresolved_provinces"]
