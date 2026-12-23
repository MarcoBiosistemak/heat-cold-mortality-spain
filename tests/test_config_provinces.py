import numpy as np

from heatmort import config
from heatmort import provinces as P


def test_expand_nested_default(monkeypatch):
    monkeypatch.delenv("HEATMORT_DATA", raising=False)
    monkeypatch.setenv("USER", "alice")
    cfg = config.load()
    assert cfg["paths"]["data_root"] == "/scratch/alice/heatmort_data"
    assert cfg["paths"]["panel"] == "/scratch/alice/heatmort_data/panel"
    monkeypatch.setenv("HEATMORT_DATA", "/x/y")
    assert config.load()["paths"]["raw"] == "/x/y/raw"


def test_overrides_and_smoke_replace():
    cfg = config.load(overrides=["models.gbm.n_boot=7", "provinces=[1, 2]"], smoke=True)
    assert cfg["models"]["gbm"]["n_boot"] == 7
    assert cfg.provinces() == [1, 2]
    assert list(cfg["sources"]["era5land"]["boxes"]) == ["smoke"]       # _replace: true
    assert cfg["sources"]["era5"]["boxes"] == {}
    assert cfg.smoke


def test_52_provinces_and_nuts_islands():
    t = P.table()
    assert len(t) == 52 and t["ine_code"].tolist() == list(range(1, 53))
    m = P.nuts3_to_prov()
    assert m["ES532"] == 7 and m["ES533"] == 7 and m["ES531"] == 7
    assert m["ES705"] == 35 and m["ES708"] == 35 and m["ES704"] == 35
    assert m["ES709"] == 38 and m["ES703"] == 38 and m["ES706"] == 38 and m["ES707"] == 38
    assert m["ES630"] == 51 and m["ES640"] == 52
    assert len(set(m.values())) == 52


def test_resolve_names_codes_mojibake():
    assert P.resolve("48") == 48 and P.resolve(1) == 1
    assert P.resolve("Araba/Álava") == 1 and P.resolve("Álava") == 1 and P.resolve("Vizcaya") == 48
    assert P.resolve("Gipuzkoa") == 20 and P.resolve("Guipúzcoa") == 20
    assert P.resolve("AndalucÃ\xada") is None                    # a CCAA, not a province
    assert P.fix_mojibake("AndalucÃ\xada") == "Andalucía"
    assert P.resolve("CÃ¡diz") == 11
    assert P.resolve("Coruña, A") == 15 and P.resolve("Balears, Illes") == 7
    assert P.resolve("Santa Cruz de Tenerife") == 38 and P.resolve("Palmas, Las") == 35
    assert P.resolve("ES-BI") == 48


def test_sector():
    s = P.parse_sector("300-30")
    assert P.in_sector(np.array([310, 10, 100]), s).tolist() == [True, True, False]


def test_synthetic_runs_use_their_own_folder(tmp_path, monkeypatch):
    import pytest

    monkeypatch.setenv("HEATMORT_DATA", str(tmp_path))
    real = config.load(smoke=True)
    syn = config.load(smoke=True, synthetic=True)
    assert real["paths"]["data_root"] == f"{tmp_path}/smoke"
    assert syn["paths"]["data_root"] == f"{tmp_path}/smoke_synthetic"
    assert syn["paths"]["interim"].startswith(f"{tmp_path}/smoke_synthetic/")
    # a folder that holds synthetic inputs is refused for real data
    (tmp_path / "smoke").mkdir()
    (tmp_path / "smoke" / config.SYNTHETIC_MARKER).write_text("x")
    with pytest.raises(RuntimeError, match="SYNTHETIC"):
        config.load(smoke=True)
