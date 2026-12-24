# Figures of the two papers

Each folder has the data (`data/`, one CSV per panel or group of panels), the script (`make_figures.py`) and the result (`figures/`, PDF and PNG).

| Paper 1 (`1_burden/`) | What it shows | Data |
|---|---|---|
| Figure 1 | How heat deaths are calculated: Bizkaia, summer of 2025 | `fig1_bizkaia_summer2025.csv`, `fig1_bizkaia_risk_curve.csv` |
| Figure 2 | How many deaths, where and when | `fig2_provinces.csv`, `fig2_years.csv` |
| Figure 3 | Which warm days bring the deaths, and how the total depends on the optimum | `fig3_kind_of_day.csv`, `fig3_optimum_curve.csv` |
| Figure 4 | What humidity, wind, pollution and local weather events add | `fig4_other_weather.csv` |
| Figure 5 | The method tested where the true number is known | `fig5_known_answer.csv`; all 200 runs: `simulation_standard_model_200_runs.csv` |

| Paper 2 (`2_alerts/`) | What it shows | Data |
|---|---|---|
| Figure 1 | How the comparison works: Zaragoza, summer of 2025 | `fig1_zaragoza_summer2025.csv` |
| Figure 2 | At what level of risk the official thresholds lie | `fig2_risk_levels.csv`, `fig2_zone_gaps.csv` |
| Figure 3 | Deaths per alert with the same number of alert days, in each province, summer and day of the week | `fig3_deaths_per_alert_day.csv` |
| Figure 4 | Deaths on hot days, by the forecast and by temperature | `fig4_official_days_split.csv`, `fig4_hot_days.csv` |

Columns that end in `_lo` and `_hi` are the limits of the 95% interval.

## Results of paper 2 with all their decimals

`2_alerts/results/` holds the tables written by `analyses/p2_weekday.py`. Methods: `official` (official rule, rebuilt), `marg90` (the hottest days), `clim` (recent deaths and season, without temperature), `tl` (temperature and recent deaths), `gbm_direct` (machine-learning forecast), `dlnm_fc` (statistical forecast). Outcomes: `excess` (observed minus expected deaths on the alert day), `ex_3` and `ex_7` (the same over 3 and 7 days), `exw` (excess corrected for the day of the week), `an_heat_obs` (heat deaths, model). `v`, `lo`, `hi`: value and 95% interval; `d`: difference from the official rule; `r`: ratio to it.
