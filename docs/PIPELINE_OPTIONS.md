# Pipeline options, models, metrics and outputs

All options live in `configs/default.yaml` (smoke overrides in `configs/smoke.yaml`). Override any key on the
command line: `heatmort <cmd> --set dlnm.n_sim=2000 --set 'provinces=[1, 20, 48]'`. A YAML mapping containing
`_replace: true` replaces the default mapping instead of merging (used for the smoke download boxes).

## 1. Data and exposures

| Key | Default | Meaning |
|---|---|---|
| `paths.data_root` | `${HEATMORT_DATA:-/scratch/$USER/heatmort_data}` | everything is written below this folder |
| `years.start` / `years.end` | 2015 / 2026 | death years (MoMo starts 2015-01-01) |
| `years.exposure_spinup_days` | 45 | exposures start this many days earlier (21-day lags) |
| `provinces` | `all` | or a list of INE codes |
| `covid.mode` | `exclude` | `exclude` (2020–2022 not used for fitting/scoring), `model` (kept, with an extra 16 df/yr time spline inside the COVID years — sensitivity analysis), `include` |
| `covid.stress.*` | see §7b | the COVID stress test (pre-pandemic models applied to 2018–2025) |
| `storage.max_files`, `keep_raw` | `${HEATMORT_MAX_FILES}` (500,000 on Hyperion, 20,000 on Atlas, set by `slurms/modules.sh`), false | file budget for `data_root`; raw NetCDF/GRIB deleted after aggregation |
| `sources.momo.urls`, `panel_url` | MoMo direct CSV + panel | tried in order, header validated |
| `sources.momo.provisional_days` | 60 | MoMo corrects the last 28 days for reporting delay and revises them; the last 60 days are flagged and never used |
| `sources.era5land.boxes` | Iberia+Balearics+Ceuta/Melilla, Canarias | monthly hourly requests per box |
| `sources.era5.boxes`, `min_weight_coverage` | Ceuta/Melilla box, 0.5 | ERA5 0.25° replaces ERA5-Land where land cells cover < 50% of the province population |
| `sources.utci.*` | v1_1 consolidated | ERA5-HEAT UTCI hourly, area subset |
| `sources.cams.*` | ensemble median, validated ≤ 2024, interim after | O₃, PM2.5, PM10, NO₂; area requested first, full domain cropped locally if refused |
| `sources.ine.population_table`, `edes_table` | 56950, 46318 | INE wstempus tables; Eurostat `demo_r_pjangrp3` is the population fallback |
| `sources.popgrid.primary` | `census2021` | population weights from the Eurostat Census 2021 1-km grid (`ghsl`: GHS-POP 2020, as Ballester et al.) |
| `sources.popgrid.ine_tolerance` | 0.10 | per province the census grid total must match INE within 10%, else GHSL is used for that province |
| `sources.popgrid.compare_ghsl` | true | also keep GHSL points for the census-vs-GHSL weighting check |
| `sources.popgrid.coast_snap_km` | 2.0 | populated cells just outside the generalised coastline go to the nearest province (never Portugal/France/Andorra/Gibraltar cells; not for Ceuta/Melilla) |
| `storage.keep_raw_sources` | era5land, era5, utci, census_grid, ghsl, gisco | raw files kept so `heatmort exposures --reaggregate` can recompute province series after a change of weights, with no new download |
| `sources.census_grid.url` | Eurostat_Census-GRID_2021_V3.zip | CSV or GeoPackage inside; GRD_ID in EPSG:3035 (projected in-house, `exposure/laea.py`) |
| `sources.dem.erddap` | NOAA ERDDAP ETOPO_2022_v1_30s | 30″ surface elevation subset for the lapse-rate diagnostic |
| `sources.aemet.*` | enabled, 2 stations/province, 6-month chunks, years 2018/2019/2022/2023 | optional station check; needs `~/.aemetrc` |
| `sources.covid.url` | ISCIII `casos_hosp_uci_def_sexo_edad_provres.csv` | COVID-19 deaths by province of residence, sex, age and date of death |
| `sources.flu.enabled` | false | ERVISS national weekly ILI/ARI (no open regional series exists) |
| `sources.tigge.*` | 00 UTC, 50 members + control, 0.5°, steps 6–360 h, JJAS 2022–2026 | `months: [1..12]` for heat AND cold forecasts |
| `exposure.*` | all true | day/night split, local-time days, Humidex, wind, pollutants, UTCI |
| `exposure.age_weights` | true | also average ERA5-Land/ERA5 with the weights of residents aged 65+ (`*_65` columns) |
| `exposure.lapse_rate.diagnostic` / `apply` / `gamma_k_per_km` | true / false / 6.5 | elevation of residents vs grid cells; `apply` shifts temperatures by −γ·dz per province (sensitivity run) |

**Population weighting.** The Eurostat **Census 2021 population grid** (1 km², EPSG:3035; total residents and
residents aged 65+ per cell; a census count, not a model) is projected to geographic coordinates (exact
ellipsoidal LAEA, `exposure/laea.py`) and assigned to provinces by point-in-polygon (GISCO NUTS 2021; island
NUTS3 merged into Illes Balears / Las Palmas / Santa Cruz de Tenerife; Ceuta ES630, Melilla ES640). For each
province the grid total is checked against INE (1 January 2021); outside ±10% the GHSL 2020 grid (30″) is
used for that province instead (with 65+ = INE 65+ share). Cells are mapped to the nearest cell of each
meteorological grid; province value = Σ w·x / Σ w over cells with data (sea cells dropped, weights
renormalised, covered share reported). Two weightings: all residents (`pop`) and residents aged 65+
(`pop65`). 1 km is finer than any grid used (ERA5-Land ≈ 9 km). `heatmort exposure-check` reports grid vs INE,
the agreement of census and GHSL weights (overlap index, centroid distance), the effect of 65+ weights on
hot/cold days, the elevation mismatch between residents and grid cells (ETOPO 2022; implied lapse-rate shift)
and, with an AEMET key, the comparison with weather stations (bias, RMSE, anomaly correlation, hot-day kappa).

**Daily exposures (local civil day, Europe/Madrid or Atlantic/Canary):** `tmean tmax tmin` (from hourly
values), `tday` (sunrise→sunset), `tnight` (sunset of d−1 → sunrise of d, labelled d so it precedes the
deaths of d), `td_mean rh_mean rh_min`, `humidex_mean/max/min/day/night` (computed on the grid, then
weighted), `ws_mean ws_max u_mean v_mean wdir_mean`, `dT3_min dT3_max` (largest 3-h fall/rise), `utci_mean/
max/min`, `o3_mda8 o3_mean pm25 pm10 no2`. Sunrise/sunset: NOAA solar algorithm per province and day.

**Panel** (`panel/panel.parquet`, one file): province × day × subgroup with deaths, MoMo benchmark columns
(`base`, `base_q01`, `base_q99`, `momo_heat`, `momo_cold` — never features), population (1-January stocks
interpolated daily), `share80`, calendar, holidays (national + regional, python-holidays subdivisions), flags
`covid`, `provisional`, `use`, `exposure_weights`, `covid_deaths` (ISCIII, all-age subgroups). Subgroups
(`panel.subgroups`): all, men, women, <65, **65+**, 65–74, 75–84, 85+ — built ONLY from MoMo's disjoint age
groups (0-14/15-44/45-64/65-74/75-84/+85; 65+ = their sum); MoMo's `+65` is never added to the bands. Subgroups
with `weights: pop65` (all 65+ groups) use the 65+-weighted exposures in place of tmean, tmax, tmin, tday,
tnight, humidex (the all-resident values remain as `<name>_wtot`).

## 2. Shared folds

`folds.test_years: [2018, 2019, 2023, 2024, 2025, 2026]`, `min_train_years: 3`. Fold f trains on every usable
year before the test year (COVID years excluded) and tests on that year. Written once to
`outputs/folds.json`; every model (DLNM CV, ML, deep, forecasting, transfer, weekly Wu CV) reads it.

## 3. Aim A — two-stage DLNM (`dlnm.*`)

| Key | Default | |
|---|---|---|
| `engine` | auto | R reference when R + dlnm + mixmeta load, and always the Python mirror too (`dlnm.always_python`) |
| `var_knots_pct` | [10, 75, 90] | natural spline of temperature (location-specific percentiles) |
| `lag_max`, `lag_nk` | 21, 3 | natural spline of lag with intercept and 3 log-spaced knots (`dlnm::logknots`) |
| `df_time_per_year` | 8 | ns(time) for season and trend; + day of week + holiday |
| `meta_predictors` | [tmean_avg, tmean_iqr] | add `share80` (share aged 80+) as in Janoš et al. |
| `mmt_range_pct` | [1, 99] | MMT searched on the BLUP curve within P1–P99 (MC CI of the MMT reported) |
| `n_sim` | 1000 | Monte Carlo draws from the BLUP covariance for attributable-number CIs |
| `extreme_pct` | [2.5, 97.5] | extreme heat/cold components |

Stage-2 structure adapts to the number of provinces: unstructured Ψ (REML) when m ≥ 2k+2, diagonal Ψ below,
fixed effects below 3; meta-predictors dropped when m ≤ 2q+1 (smoke). Outputs (`outputs/dlnm/`, one file
per table and engine `{r,python}`): `blup_*` (MMT with CI, BLUP coefficients/vcov, stage-1 MMT), `curves_*`
(RR with 95% CI and the stage-1 curve on a temperature grid), `daily_*` (daily AF/AN, heat/cold/extremes),
`totals_*` (province × period × component with CIs; periods: all, each year, each JJAS and DJFM season,
each month; `prov = ES` sums with draw-wise national CIs), `meta_*.json` (Q, I², Wald tests, Ψ).
Optional `inla_blup.csv` (R-INLA hierarchical DLNM, `models.inla.enabled`).

**Predictive DLNM (for the shared CV).** ns(time) cannot extrapolate to a held-out year, so the CV variant
uses 3 annual harmonics + a linear trend + dow + holiday with the same cross-basis: `dlnm_prov`
(province-only) and `dlnm_blup` (full cross-basis coefficients shrunk by a diagonal-Ψ multivariate
meta-analysis, baseline re-estimated with the temperature term as offset).

## 4. Aim B — Wu et al. on daily data (`wu.*`)

Humidex (Masterton & Richardson, Wu Eq. 1–2) from hourly ERA5-Land; daytime/night-time means from sunrise
and sunset; DH/NH/CH events; health-based thresholds (Montero: residuals of a seasonal/trend baseline,
2 °C Humidex bins, one-sided t test p<0.05 relaxed to 0.10, else P98). `threshold_method`:
`montero_insample` (as published) or `montero_oos` (training years only). Thresholds' leave-one-year-out
SD is reported (instability of data-driven thresholds).
Designs: `daily_2stage` (degree-2 B-spline of daily Humidex, knot P80, lag 0–21 + daily strata DH/NH/CH ×
1 day / ≥2-day run at lag 0–1), `weekly_2stage` (Wu Eq. 5 per province: weekly mean Humidex, lag 0–4
weeks with logknots(4,2) ≈ 1 and 2 weeks, six strata CDH/CNH/CCH/NDH/NNH/NCH with 1/2/≥3 days, ns(year,4),
ns(week,3)), `weekly_pooled` (their single curve + province factor + log-population offset).
Outputs (`outputs/wu/`): `thresholds`, `effects` (pooled strata RRs per design), `attributable` (summer
heat AN per province and design), `weekly_cv` (out-of-sample weekly deviance), `summary.json` (weekly
aggregation bias = relative difference vs the daily design, CH-vs-DH ratios per design, VIFs, correlation of
strata with Humidex, condition number).

## 5. Aim C — ML/DL challengers (`models.*`)

Features (`heatmort/features.py`, white-listed): tmean lags 0–21; for tmax, tmin, tday, tnight, humidex,
wind: lag 0, lag 1, means of lags 0–2, 3–6, 7–13, 14–21; anomaly from the province day-of-year climatology
and within-province percentile of tmean (pooling across climates); calendar (annual harmonics, dow,
holiday, year, month); static (province mean/IQR temperature, share 80+, latitude); province as a
categorical feature; log(population/1e5) as offset (init score) so trees model rates. `gbm_pollution` adds
O₃ (MDA8), PM2.5, PM10, NO₂. The main GBM excludes pollutants so its attribution is the total temperature
effect, comparable with the DLNM.

| Model | Notes |
|---|---|
| `baseline` | province GLM, season + trend + dow + holiday, no temperature (skill reference) |
| `gbm` | LightGBM Poisson; early stopping on the last training year, then refit on all training years |
| `gbm_pollution` | + pollutants (sensitivity: temperature effect conditional on pollution) |
| `gbm_monotone` | heat-excess and cold-excess features around the province P75 (`models.gbm_monotone.ref_pct`), monotone(+) constraints → guaranteed U/J shape |
| `xgb` | XGBoost count:poisson |
| `ebm` | Explainable Boosting Machine (interpret), Poisson deviance, 10 pairwise interactions |
| `nhits`, `tft` | neuralforecast, negative-binomial output, masked COVID/provisional targets, future-known exogenous temperatures, GPU; forecasters only |
| INLA | optional Bayesian hierarchical DLNM (`R/inla_dlnm.R`) |

**Attribution (counterfactual).** For each province the ML optimum is found by predicting every day with all
temperature variables set to a constant c (other temperature variables set to their conditional means on days
with tmean ≈ c) over P1–P99; MMT = argmin. Heat AN = μ(observed) − μ(days above the MMT replaced by the
optimum), cold likewise, total = all days replaced (backward perspective). CIs: moving-block bootstrap
(28-day blocks common to all provinces) refits, `models.gbm.n_boot` (30) in chunks of
`models.gbm.boot_chunk` (5) per array task. SHAP: exact TreeSHAP (LightGBM/XGBoost built-ins) on
`shap_sample` rows; importance and temperature-dependence tables.
Outputs: `outputs/cv/predictions.parquet` (all models, all folds: y, mu, phi/size), `outputs/ml/{totals,
mmt, curves, daily, shap_importance, shap_dependence}.parquet`.

### 5b. Challengers and the shared cases

- `gbm_cb` (`models.gbm_cb.enabled`): LightGBM whose temperature history is also given as the DLNM cross-basis
  (ns temperature with knots at the training P10/P75/P90 × ns lag 0–21 with log knots: 20 columns) — the DLNM as
  feature maker; attribution with bootstrap CIs like the GBM.
- `hybrid` (`models.hybrid.enabled`): the province predictive DLNM fitted on the training cases gives the offset
  (log expected deaths) and LightGBM learns only the rest; prediction only; `outputs/ml/shap_hybrid.parquet` =
  what the GBM adds beyond the DLNM, by theme.
- `automl` (`models.automl.*`: `estimators` [lgbm, xgboost, rf, extra_tree], `max_iter` 40): FLAML search inside
  each fold, ranked by the Poisson deviance of counts on the LAST TRAINING YEAR, best configuration refitted on all
  training years; rates per 100,000 with population weights; dispersion from the hold-out year; point attribution
  only; `outputs/ml/automl/best_f*.json` = chosen learner per fold.
- **Cases**: `heatmort.folds.masks(df, fold, L)` is the only definition of training and test cases (usable days of
  the training / test years with deaths and the full 0–L-day temperature history, L = max of `dlnm.lag_max` and
  `models.features.temp_lags`); every model uses it, every fit writes a ledger entry (`outputs/cv/_ledger`).

## 6. Aim D — forecasting (`forecast.*`)

`horizons` [1,2,3,5,7,10,15]; `emergency_quantile` 0.75; `season_months` [6,7,8,9]; `bias_correction`
`bc30` (mean ensemble-mean error over the 30 latest start dates already verified at the start date, per
province × lead × variable — Janoš et al.) | `qm` (empirical quantile mapping) | `none`; `n_sim` coefficient
draws. Forecasters per fold: `clim`, `dlnm_fc` (EARLY-ADAPT-style: predictive DLNM × recent O/E), `gbm_direct`
(one LightGBM per lead; recent deaths + target-day temperatures with lags observed up to the origin and
forecast after), `nhits`/`tft` (perfect forecast). Ensemble members enter each model and the predictive
distribution is the NB mixture over members.
Emergency definitions: **E1** Janoš (model-defined; replicated, mortality term treated as known), **E2**
observed excess over MoMo's baseline in the top quartile, **E3** observed deaths above MoMo's q99, **E2op** as E2
with the threshold fixed on the fold's training years (the leak-free operational score; E1/E2 set it on the
evaluation period, as Janoš et al.). Predictive samples by inverse CDF of common uniforms (a row's draws depend
only on its own prediction).
Outputs: `outputs/forecast/rows_{perfect,tigge}.parquet` (every forecast with probabilities and events),
`scores.parquet` (AUC + DeLong CI, Brier, Brier skill vs clim, CRPS, deviance, PIT; paired DeLong and DM tests
vs `dlnm_fc`), `ens_tigge_<year>.parquet`, `live_<date>.parquet`.

## 7. Validation (`validation.*`)

`sim.n_rep` 200 per scenario; `sim.scenarios` [dlnm_truth, hockey_stick, night_heat, humidity_interaction,
null_compound] + latent_epidemic; `sim.provinces_per_rep` 52; `sim.years`; `sim.methods` [dlnm, gbm, wu];
`sim.reps_per_task` 5; `block_days` 28; `n_boot` 1000; `dm_lag` 14; `negative_control_lead` 7.
Outputs (`outputs/validation/`): `sim_results`, `sim_summary` (bias, relative bias, RMSE, coverage ± MC SE,
CI width, rejection rate), `cv_{pooled,by_province,basque,by_zone,by_fold,dm_tests,transfer}`,
`cv_by_ccaa`, `cv_by_province_year`, `cv_annual` (observed vs predicted yearly / Jun–Sep / winter / hottest- and
coldest-5%-day totals per model, province, CCAA and Spain, % error), `cv_annual_summary` (MAPE, median APE, bias,
share of province-years within ±5%), `cv_best_model` (best and runner-up per province / CCAA / Spain on
level-adjusted CRPS, CRPS and hot-day CRPS, gain vs DLNM, ties < 1%), `cv_transfer_ccaa` and
`cv_transfer_ccaa_by_ccaa` (leave-one-CCAA-out, `validate --part transfer-ccaa`, job 53: all provinces of a
community held out; DLNM pooled from the rest of Spain, GBM trained without them),
`cv_by_season`, `cv_by_month`, `cv_coverage` (rows per model vs the common days), RMSE / MAE / R² in every score
table, `cases_audit` (every fit vs the canonical cases), `leakage_canary` (+ `.json`; `validate --part leakage`, job
54; `validation.leakage.*`: `fold` 0, `cut_month_day` 07-15, `models`, `forecast`, `deep`, `deep_max_steps`,
`tolerance` 1e-9: variants repeat / outcomes_scrambled / exposures_scrambled / after_cut_scrambled and the
positive control `leaky_control`),
`agreement_af`, `agreement_summary` (CCC with bootstrap CI, Bland–Altman, CI overlap), `momo_{daily,seasonal,
monthly_national}`, `edes_check`, `negative_control_{dlnm,gbm}`.

## 7b. COVID stress test (`covid.stress.*`, `heatmort validate --part covid`, job 52)

| Key | Default | |
|---|---|---|
| `train_years` | 2015–2019 | models are frozen on these years; a test year ≤ 2019 uses only the years before it |
| `test_years` | 2018–2025 | 2018–2019 normal-year references, 2020–2022 COVID, 2023–2025 post-COVID |
| `targets` | allcause, allcause_adj, noncovid | all-cause; all-cause + spline of same-day COVID deaths; all-cause − COVID deaths |
| `df_time_per_year` | 12 | flexible baseline re-estimated in each test year (province intercept + ns(time)) + dow + holiday |
| `models` | dlnm, gbm | frozen DLNM (meta-shrunk cross-basis) and frozen LightGBM (counterfactual heat/cold terms) |
| `n_sim`, `min_train_years`, `subgroups` | 500, 2, [all] | MC draws for the summer attribution CI |

Per model × target × test year: calibration slopes `beta_heat`, `beta_cold` of the frozen heat and cold
log-RR terms (1 = unchanged association) with cluster-robust CIs (calendar weeks), `frozen_gain` (out-of-sample
share of baseline deviance explained by the frozen term), O/E on the hottest/coldest 5% of days for the
baseline-only, frozen and recalibrated fits; pooled by period with the COVID − pre difference; June–September
heat-attributable deaths (frozen with MC CI, recalibrated, MoMo). Outputs: `outputs/validation/covid_stress
{,_pooled,_summer}.parquet`, `covid_stress_summary.json`. Validated on synthetic data with COVID waves and a
known halved heat effect in 2020–2021 (`tests/test_covid_stress.py`).

## 8. Aim E — Basque case study (`basque.*`)

Provinces [1, 20, 48] vs Mediterranean [3, 12, 46, 30, 29]; foehn: Tmax anomaly ≥ 4 °C, daytime wind from the
province's downslope sector (`provinces.csv` column `downslope_from_deg`: S on the Cantabrian coast, W in
Valencia/Murcia, NW in Málaga), ≥ 3 m/s, RH ≤ 50%, runs ≤ 2 days; galerna: ≥ 5 °C drop in 3 h with wind
turning to 270–360°; sustained: ≥ 3 days ≥ P95. Excess risk beyond temperature (cross-basis in the model).
Outputs (`outputs/basque/`): `events_daily`, `event_counts`, `event_effects`, `summary.json` (pooled RRs,
Basque vs Mediterranean and burst vs sustained z-tests).

## 7c. DLNM sensitivity (`dlnm.sensitivity`, `heatmort dlnm --stage sensitivity`, job 22)

Variants (default): `main`, `lag28` (lag 0–28), `janos_spec` (fit 2015–2019, no holidays, meta-predictors mean,
IQR, share 80+ — Janoš et al. 2025), `df_time_6`, `df_time_10`; `dlnm.sensitivity_n_sim` 300. Outputs
`outputs/dlnm/sensitivity_{summary,totals,blup}.parquet`.

## 8b. Epidemiological layer (`epi.*`, `heatmort epi [--part ...]`, job 70)

| Part | What | Outputs (`outputs/epi/`) |
|---|---|---|
| `descriptives` | deaths/yr, crude rate, summer/winter ratio, climate (mean, P1, P99, summer Tmax, tropical/hot nights, Humidex, UTCI), wind, RH, pollutants, share 65+/80+/85+, urban/rural shares, elevation of residence — per province and CCAA (population-weighted) | `descriptives_province`, `descriptives_ccaa` |
| `risk` | per province × subgroup: RR at P99/P97.5/P1/P2.5 vs MMT (95% CI), MMT, AF/AN (MC CIs), deaths per 100,000 per year, stage-1 log RRs; per CCAA: pooled curves on the percentile scale (`epi.curve_n_sim` draws), RRs, draw-wise summed AN | `risk_province`, `risk_ccaa`, `curves_ccaa` |
| `associations` | DLNM per temperature feature (tmean, tmax, tmin, tnight, Humidex, UTCI; RR at P99/P1 vs the feature's MMT; QAIC with the tmean model's dispersion) and per-IQR RRs (lag 0–1) of wind, RH, O3, PM2.5, PM10, NO2, crude and temperature-adjusted; REML pooling to CCAA and Spain with I² | `associations`, `association_fit` |
| `similarity` | Ward clusters of risk-curve profiles, k by silhouette (≤ `epi.kmax`), co-assignment stability over `epi.cluster_draws` MC draws; context clusters (+ climate, population); CCAA profiles, clusters and distances | `clusters_province`, `cluster_profiles`, `cluster_coassignment`, `clusters_ccaa`, `ccaa_distance` |
| `modifiers` | univariate REML meta-regression of stage-1 log RRs (heat P99, cold P1) on climate, ageing (share 65+/80+), urbanisation, rural 65+, elevation and every filled-in health-system indicator; multivariable (tmean, share80, urban share) | `modifiers`, `modifier_data` |
| `temporal` | two-stage DLNM per period of `epi.periods` (default 2015–2019 vs 2023–2025); RR at the same temperatures (province P99/P1 over all usable days) vs each period's MMT; difference with z-test; pooled (REML) for Spain and per CCAA; AF per period | `temporal_province`, `temporal_summary`, `temporal_af` |
| `benchmark` | Spain's summer heat-related deaths in the published windows (Janoš 2025: 1 Jun–30 Sep 2022–2024; Ballester 2023: 30 May–4 Sep 2022) and every summer: main, main with weekly deaths/7, sum of age curves, Janoš specification, MoMo's own, the published values | `benchmark_published`, `benchmark_wide` |
| `health_system` | burden vs projected burden vs capacity per CCAA and health service; alert coverage (alert days, share of heat deaths on alert days, Tmax at RR 1.10 vs official threshold); future alert days per SSP/period | `burden_capacity`, `alert_coverage`, `alert_days_future`, `health_system_inputs_province` |

Inputs (`inputs.*`): `inputs/health_system_indicators.csv` (wide: one row per CCAA, or long: level, code,
indicator, value) and `inputs/heat_alert_thresholds.csv` (one row per meteosalud zone). Empty cells are ignored.

## 8c. Projections (`projections.*`, `heatmort projections --step ...`, jobs 71–72)

| Key | Default | |
|---|---|---|
| `models` | 10 CMIP6 GCMs (CDS names) | unavailable model × experiment chunks are skipped and listed in `outputs/projections/cmip6_availability.parquet` |
| `experiments` | ssp1_2_6, ssp2_4_5, ssp5_8_5 | |
| `variables` | tas, tasmax | tas drives the projections, tasmax the future alert days |
| `base_period` / `periods` | 2015–2034 / seven 20-year windows 2021–2040 … 2081–2100 | delta = period mean − base mean per province, GCM, SSP and calendar month |
| `map_periods` | 2041–2060, 2081–2100 | mapped in the report and used in the health-system table |
| `min_models`, `n_sim` | 3, 200 | an SSP needs ≥ 3 GCMs; MC draws per GCM (pooled for the ensemble eCI) |
| `adaptation` | none; heat_reduced_50 (heat log RR × 0.5); mmt_shift (curve shifted by the annual-mean warming) | |
| `demography.datasets` | proj_25rp5 | Eurostat EUROPOP2025 regional baseline (NUTS 3, 5-year ages, 2025–2100) |

Expected deaths per age stratum = smoothed day-of-year mean of the observed deaths × projected/observed
population of the stratum (chained ratio); attributable deaths with the province × stratum BLUP curve, forward
perspective, heat/cold split at the MMT. Experiments `present` (no change) and `no_climate_change` (ageing alone)
are always computed. Outputs (`outputs/projections/`): `impacts` (level province/ccaa/spain × stratum × model
incl. `ensemble` × experiment × period × demography fixed/projected × adaptation × component heat/cold/net: AN,
95% CI, AF, deaths, population, rate per 100,000, `extrap_days`, `extrap_heat_an`, present-day reference),
`decomposition` (change = warming + ageing + interaction), `warming` (annual/JJA/DJF change per province, GCM
and ensemble range), `check_present` (projection machinery on today's climate vs the DLNM attribution), and
`interim/cmip6_monthly`, `cmip6_deltas`, `population_projections`.

## 8d. Alternative outcome (`outcome.*`)

`outcome.file` = a CSV/parquet of daily counts by province (date, prov, optional sex and age in MoMo's groups,
count) replaces MoMo deaths in the panel; set `paths.panel` and `paths.outputs` to separate folders. Every
analysis runs unchanged. `outcome.name` labels the report.

## 9. Deviations from the papers (deliberate, documented)

- Wu used ARIMA residuals for the thresholds; here a seasonal/trend/dow quasi-Poisson baseline (same role,
  no extra dependency). Wu fitted weekly NUTS3 Europe-wide; here Spanish provinces, daily first.
- Janoš forecast heat-related mortality with weekly deaths/7; MoMo gives daily deaths, used directly.
- MoMo's observed deaths are non-integer (delay/coverage corrected): quasi-Poisson and Poisson objectives use
  them as they are; NB likelihoods (deep models) and distributional scores (CRPS, log score, PIT) round to
  the nearest integer.
- The GBM attribution is backward-perspective, the DLNM forward-perspective; the simulation scores each
  against its own truth and reports both.

## 10. Commands ↔ Slurm jobs

| Job | Command(s) | Resources |
|---|---|---|
| 10 | `download static` (polygons, INE, census grid, GHSL, EDeS, ISCIII COVID), `download momo`, `momo` | 2 CPU, 16 GB |
| 11 / 12 | `exposures --sources era5land,era5,utci` / `--sources cams` (array: years) | 4 CPU, 32/48 GB, 12 h |
| 13 | `daily`, `momo`, `panel`, `folds`, `storage` | 8 CPU, 64 GB |
| 14 | `exposure-check` (grid vs INE, census vs GHSL, 65+ weights, elevation, AEMET) | 4 CPU, 24 GB |
| 20 / 21 | `dlnm --stage subgroups` (array from `dlnm --count-tasks`, 8) / `consolidate`, `dlnm --stage cv`, `wu`, `dlnm --stage inla` | 4–8 CPU |
| 22 | `dlnm --stage sensitivity` | 8 CPU, 48 GB, 12 h |
| 30 | `ml` (array from `ml --count-tasks`) | 16 CPU, 64 GB |
| 31 | `deep` (GPU array from `deep --count-tasks`) | any GPU (`--gres=gpu:1`; `--gpu-partition preemption` for A100s), 8 CPU, 40 GB |
| 40 / 41 | `forecast --step tigge-download` (array of months) / `perfect`, `ecmwf`, `evaluate` | 4 / 16 CPU (41: 96 GB → icelake/emerald nodes) |
| 50 / 51 | `validate --part sim` / `--part transfer` (arrays) | 8 CPU |
| 52 | `validate --part covid` (COVID stress test) | 16 CPU, 64 GB |
| 53 | `validate --part transfer-ccaa` (array: autonomous communities) | 8 CPU, 48 GB |
| 54 | `validate --part leakage` (canary tests, single-threaded fits) | 8 CPU, 96 GB, 24 h |
| 60 | `basque` | 4 CPU |
| 70 | `epi` (after 21 and 72) | 8 CPU, 48 GB |
| 71 | `projections --step download` (array: GCM × SSP, `%2`) | 2 CPU, 16 GB, 12 h |
| 72 | `projections --step climate,demography` (HM_STEP=prep) → `--step impact` (array: experiments, after 21) → `--step consolidate` | 4 CPU, 32 GB |
| 99 | `consolidate`, `validate --part sim-aggregate,negative-control,compare`, `report`, `storage`, `prune` | 8 CPU |
