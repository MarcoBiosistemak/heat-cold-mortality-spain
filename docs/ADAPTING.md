# Running heatmort for another region or country

heatmort was built for Spain's 52 provinces, but nothing in the modelling is Spanish. This guide lists what
you need to change, in the order the pipeline uses it, and what you can reuse without running the pipeline at all.

## 0. What you can reuse directly

| You want to... | Use | Needs |
|---|---|---|
| Fit a two-stage DLNM with BLUPs and correct national/regional intervals | `heatmort.models.dlnm.two_stage(df, spec, predictors, rng)` | a panel (section 3) |
| Check that a new method recovers a known burden | `heatmort.bench.KnownTruthBenchmark` | a panel + a fitted DLNM (for realistic true curves) |
| Check a model comparison for leakage | `heatmort.bench.leakage_canaries(fit_predict, panel, test_year)` | a panel |
| Draw provinces jointly when adding them up | `heatmort.epi.risk.common_z` + `joint_row_draws` | BLUP rows with `blup_loading`, `vcov_beta` |
| Compare alert thresholds with mortality risk, zone by zone | `heatmort.zones` | zone → municipality list, municipal polygons |
| Ask whether a forecast is worth acting on | `heatmort.forecast.decision` | forecast rows (section 6) |

See `examples/bench_custom_method.py` for a complete script that scores your own method against the DLNM.

## 1. Spatial units

The units are read from `heatmort/resources/provinces.csv`. Point the environment variable
`HEATMORT_UNITS` to your own CSV with the same columns:

```
ine_code,name,iso,ccaa,nuts3,tz,lat,lon,climate_zone,downslope_from_deg,galerna
```

- `ine_code`: an integer key (1..N) used as `prov` everywhere.
- `ccaa`: the region that runs the health service (used for regional totals and holidays: a subdivision code
  understood by the python-holidays package).
- `nuts3`: NUTS 2021 level-3 code(s) separated by `|` (boundaries are taken from GISCO; any European country works).
- `tz`: IANA time zone (deaths are counted by local civil day).
- `climate_zone`, `downslope_from_deg`, `galerna`: only used by the Basque case study; leave empty.

Set `HEATMORT_COUNTRY` to the ISO code of the country (holidays), e.g. `HEATMORT_COUNTRY=PT`.

## 2. Exposure

- `sources.era5land.boxes`: one box (N, W, S, E) covering your units.
- Population weights: the Eurostat Census 2021 1-km grid covers the EU (total and residents 65+); outside the EU
  set `sources.popgrid.primary: ghsl`.
- Everything else (local days, day/night, Humidex, UTCI, CAMS) is generic.

## 3. Outcome

MoMo is Spanish. Provide any daily count by unit with `outcome.file` (layout in `heatmort/data/outcome.py`:
`date, prov, [sex, age], count`). The model-free outcomes of the threshold, episode and forecast-value analyses
(observed/expected deaths, excess deaths) need an expected-count column `base` from an independent model (MoMo's
role in Spain); without it those outcomes are left empty and only the model-based ones are reported.

The minimal panel for `two_stage` and the benchmark has, per unit and day: `prov, date, deaths, tmean, use, year,
month, doy, dow, time, holiday, pop` (and `tmax`, `tnight`, `humidex_mean` for alternative exposures).

## 4. Folds and the model comparison

`folds.test_years` sets the rolling test years. Every model receives the same masks (`heatmort.folds.masks`), so
adding a model means adding it to `heatmort/models/ml_runner.py`; the leakage audit (`heatmort validate --part
leakage`) then covers it automatically.

## 5. Alert thresholds and zones

`inputs/heat_alert_thresholds.csv` lists your official thresholds by zone (`prov, province, zone,
threshold_tmax_c, ...`). For zone-level analyses provide `inputs/meteoalerta_zone_municipalities.csv`
(`zone_code, zone_name, muni_code`) and set `zones.sources.lau_url` to municipal polygons whose `LAU_ID` matches
`muni_code` (GISCO LAU covers Europe).

## 6. Forecasts

`heatmort forecast --step tigge-download` retrieves past ECMWF ensembles for any area
(`sources.tigge.area`); `--step live` and `heatmort extend --part bulletin --set bulletin.source=opendata` use
ECMWF open data, which is global.

## 7. What to check first

1. `heatmort exposure-check`: grid population vs official totals per unit (within 5% here).
2. `heatmort extend --part precision`: how many deaths your units have and the precision you can expect
   (`outputs/methods/precision_fit.parquet` gives the deaths needed for a ±10% interval on the heat RR).
3. The known-truth benchmark on your own panel before trusting any attributable number.
