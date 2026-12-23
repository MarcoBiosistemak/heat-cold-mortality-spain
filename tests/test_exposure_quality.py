"""Exposure matching: EPSG:3035 projection, Census 2021 grid with 65+ weights (and GHSL fallback), 65+
weighted exposures in the panel, elevation diagnostic, AEMET helpers, ISCIII COVID file parsing."""
import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from heatmort.exposure import laea, weights


def test_laea_epsg_example_and_roundtrip():
    # IOGP Guidance Note 7-2, EPSG:3035 example: 50°N 5°E -> E 3962799.45, N 2999718.85
    x, y = laea.forward(5.0, 50.0)
    assert x == pytest.approx(3962799.45, abs=0.01) and y == pytest.approx(2999718.85, abs=0.01)
    lon = np.array([-16.25, -2.93, 3.0, -18.1, -5.3])        # Tenerife, Bilbao, Mallorca, El Hierro, Ceuta
    lat = np.array([28.46, 43.26, 39.6, 27.7, 35.9])
    lo2, la2 = laea.inverse(*laea.forward(lon, lat))
    assert np.allclose(lo2, lon, atol=1e-9) and np.allclose(la2, lat, atol=1e-9)
    clon, clat, res = laea.parse_grd_id(["CRS3035RES1000mN2329000E3274000", "junk"])
    assert res[0] == 1000 and np.isnan(clon[1])
    assert clon[0] == pytest.approx(laea.inverse(3274500, 2329500)[0])


def test_census_grid_with_65plus_and_ghsl_fallback(tmp_cfg):
    from heatmort import synthetic
    from heatmort.data import static as S

    synthetic.write_static(tmp_cfg)
    pts = pd.read_parquet(tmp_cfg.path("interim") / "pop_points.parquet")
    assert {"lat", "lon", "pop", "pop65", "prov", "src"} <= set(pts.columns)
    assert set(pts["src"]) == {"census2021"}
    assert (pts["pop65"] <= pts["pop"] + 1e-9).all() and pts["pop65"].notna().all()
    tot = pd.read_json(tmp_cfg.path("interim") / "pop_grid_totals.json").T
    assert np.allclose(tot["grid_pop"].astype(float) / tot["ine_pop"].astype(float), 1.0, atol=0.01)   # census matches INE
    # the 65+ population lives further from the capital than the total population
    for p, g in pts.groupby("prov"):
        la, lo = g["lat"].to_numpy(), g["lon"].to_numpy()
        c = (np.average(la, weights=g["pop"]), np.average(lo, weights=g["pop"]))
        d = np.hypot(la - c[0], lo - c[1])
        assert np.average(d, weights=g["pop65"]) > np.average(d, weights=g["pop"])
    assert (tmp_cfg.path("interim") / "pop_points_ghsl.parquet").exists()
    # province whose census total disagrees with INE -> GHSL weights
    (tmp_cfg.path("interim") / "pop_points.parquet").unlink()
    tmp_cfg["sources"]["popgrid"]["ine_tolerance"] = 1e-6
    S.build_popgrid(tmp_cfg, src_tif=tmp_cfg.path("raw") / "synthetic_ghsl.tif",
                    census_src=tmp_cfg.path("raw") / "Eurostat_Census-GRID_2021_V3.zip")
    pts2 = pd.read_parquet(tmp_cfg.path("interim") / "pop_points.parquet")
    assert set(pts2["src"]) == {"ghsl"} and pts2["pop65"].notna().all()
    # 65+ weights are a different weighting of the same grid
    lat, lon = np.arange(44.0, 36.0, -0.1), np.arange(-7.0, -1.0, 0.1)
    w_all = weights.build(pts, lat, lon, col="pop")
    w_65 = weights.build(pts, lat, lon, col="pop65")
    assert w_all.W.shape == w_65.W.shape and abs(w_all.W - w_65.W).sum() > 0


def test_census_reader_gpkg_and_csv_columns(tmp_path):
    from heatmort.data import static as S

    csv = "GRD_ID,T,Y_GE65,EMP\nCRS3035RES1000mN2329000E3274000,120,30,50\nCRS3035RES1000mN2329000E3275000,-9999,,0\n"
    z = tmp_path / "grid.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("data/ESTAT_Census_2021_V3.csv", csv)
        zf.writestr("metadata.csv", "a,b\n1,2\n")
    chunks = list(S._census_chunks(z))
    df = pd.concat(chunks)
    assert list(df.columns) == ["GRD_ID", "T", "Y_GE65"] and len(df) == 2
    import sqlite3

    g = tmp_path / "grid.gpkg"
    con = sqlite3.connect(g)
    con.execute("CREATE TABLE gpkg_contents (table_name TEXT)")
    con.execute("INSERT INTO gpkg_contents VALUES ('census')")
    con.execute("CREATE TABLE census (fid INTEGER, GRD_ID TEXT, T INTEGER, Y_GE65 INTEGER)")
    con.execute("INSERT INTO census VALUES (1, 'CRS3035RES1000mN2329000E3274000', 99, 20)")
    con.commit()
    con.close()
    d2 = pd.concat(S._census_chunks(g))
    assert d2.iloc[0]["T"] == 99 and d2.iloc[0]["Y_GE65"] == 20


def test_age_weighted_exposures_reach_the_panel(quick_cfg):
    from heatmort import panel as PN

    e = pd.read_parquet(quick_cfg.path("interim") / "exposures_2018.parquet")
    assert {"tmean_65", "tmax_65", "tnight_65", "humidex_mean_65"} <= set(e.columns)
    old = PN.load(quick_cfg, "age_85p")
    allp = PN.load(quick_cfg, "all")
    assert (old["exposure_weights"] == "pop65").all() and (allp["exposure_weights"] == "pop").all()
    m = old.merge(allp[["prov", "date", "tmean"]], on=["prov", "date"], suffixes=("", "_all"))
    assert np.allclose(m["tmean"], m["tmean_65"], equal_nan=True)
    assert np.allclose(m["tmean_wtot"], m["tmean_all"], equal_nan=True)
    assert (m["tmean"] - m["tmean_all"]).abs().mean() > 0.05
    assert PN.load(quick_cfg, "age_65p")["deaths"].sum() > PN.load(quick_cfg, "age_85p")["deaths"].sum()


def test_elevation_offsets_synthetic(tmp_cfg):
    from heatmort import synthetic
    from heatmort.exposure import elevation

    synthetic.write_static(tmp_cfg)
    pts = pd.read_parquet(tmp_cfg.path("interim") / "pop_points.parquet")
    lat, lon = np.round(np.arange(43.6, 37.0, -0.1), 4), np.round(np.arange(-6.6, -2.4, 0.1), 4)
    weights.cached(tmp_cfg, "era5land_smoke", lat, lon)
    assert elevation.download_dem(tmp_cfg) is not None
    off = elevation.offsets(tmp_cfg)
    assert set(off["kind"]) == {"pop", "pop65"} and set(off["prov"]) == set(tmp_cfg.provinces())
    assert np.allclose(off["dT"], -0.0065 * off["dz"])
    dem = elevation.load_dem(tmp_cfg)
    z = elevation.sample(dem, pts["lat"].to_numpy(), pts["lon"].to_numpy())
    p = int(off["prov"].iloc[0])
    sel = pts["prov"] == p
    assert off[(off["prov"] == p) & (off["kind"] == "pop")]["z_pop"].iloc[0] == pytest.approx(np.average(z[sel], weights=pts.loc[sel, "pop"]))


def test_aemet_helpers_and_compare(tmp_cfg):
    from heatmort.data import aemet

    assert aemet.dms("432124N") == pytest.approx(43 + 21 / 60 + 24 / 3600)
    assert aemet.dms("025356W") == pytest.approx(-(2 + 53 / 60 + 56 / 3600))
    assert aemet.num("21,4") == pytest.approx(21.4) and np.isnan(aemet.num("Ip"))
    ch = aemet.chunks([2019], 6)
    assert ch == [("2019-01-01", "2019-06-30"), ("2019-07-01", "2019-12-31")]
    dates = pd.date_range("2019-01-01", "2019-12-31")
    t = 15 + 8 * np.sin(2 * np.pi * (dates.dayofyear - 110) / 365) + np.random.default_rng(1).normal(0, 2, len(dates))
    pd.DataFrame({"indicativo": "1082", "prov": 48, "date": dates, "tmed": t + 0.4, "tmax": t + 5, "tmin": t - 5}).to_parquet(
        tmp_cfg.path("interim") / "aemet_daily.parquet")
    exp = pd.DataFrame({"prov": 48, "date": dates, "tmean": t})
    c = aemet.compare(tmp_cfg, exp)
    assert c.iloc[0]["bias_exposure_minus_station"] == pytest.approx(-0.4) and c.iloc[0]["r_anomaly"] > 0.99
    assert aemet.api_key() is None or isinstance(aemet.api_key(), str)


def test_isciii_covid_parsing_keeps_navarra(tmp_path):
    from heatmort.data import covid

    csv = ("provincia_iso,sexo,grupo_edad,fecha,num_casos,num_hosp,num_uci,num_def\n"
           "NA,H,80+,2020-04-01,10,3,1,2\nNA,M,70-79,2020-04-01,5,1,0,1\nNA,NC,NC,2020-04-03,1,0,0,1\n"
           "BI,M,80+,2020-04-02,7,2,0,3\nNC,H,80+,2020-04-02,1,0,0,4\n")
    p = tmp_path / "c.csv"
    p.write_text(csv)
    df, audit = covid.harmonise(covid.read_raw(p))
    a = df[df["sex"] == "all"].groupby("prov")["covid_deaths"].sum()
    assert a[31] == 4 and a[48] == 3                          # Navarra ("NA") is not a missing value
    assert df[(df["prov"] == 31) & (df["sex"] == "M")]["covid_deaths"].sum() == 2     # H = men
    assert df[(df["prov"] == 31) & (df["sex"] == "F")]["covid_deaths"].sum() == 1     # M = women
    assert audit["unknown_province_deaths"] == 4
    assert df.groupby(["prov", "sex"])["date"].nunique().eq(3).all()                 # daily grid completed with zeros


def test_coastal_snapping_excludes_foreign_land(tmp_cfg):
    import json

    from shapely.geometry import box, mapping

    from heatmort.data import static as S

    interim = tmp_cfg.path("interim")
    # Bizkaia as a box whose "coastline" is at 43.40 N; Portugal as a box to the west
    feats = [{"type": "Feature", "properties": {"prov": 48}, "geometry": mapping(box(-3.4, 43.0, -2.4, 43.40))}]
    (interim / "provinces.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    pt = [{"type": "Feature", "properties": {"name": "PT+FR"}, "geometry": mapping(box(-4.4, 43.0, -3.405, 43.6))}]
    (interim / "foreign.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": pt}))
    lon = np.array([-3.0, -3.0, -3.0, -3.41, -2.0])
    lat = np.array([43.2, 43.408, 43.46, 43.2, 43.2])      # inside, 0.9 km offshore, 6.7 km offshore, foreign, 30 km east
    prov, snapped = S.assign_provinces(tmp_cfg, lon, lat, return_snapped=True)
    assert prov.tolist() == [48, 48, 0, 0, 0]
    assert snapped.tolist() == [False, True, False, False, False]
    assert S.assign_provinces(tmp_cfg, lon, lat, snap_km=0).tolist() == [48, 0, 0, 0, 0]


def test_keep_raw_and_reaggregate(tmp_cfg):
    from heatmort.exposure import aggregate as A
    from heatmort.utils import keep_raw

    assert keep_raw(tmp_cfg, "era5land") and keep_raw(tmp_cfg, "census_grid") and not keep_raw(tmp_cfg, "cams")
    interim = tmp_cfg.path("interim")
    (interim / "manifest_era5land.json").write_text("{}")
    (interim / "weights_era5land_iberia_abc.npz").write_bytes(b"x")
    (interim / "hourly_era5land_2019.parquet").write_bytes(b"x")
    A.reset_aggregation(tmp_cfg, ["era5land"])
    assert not list(interim.glob("*era5land*"))
