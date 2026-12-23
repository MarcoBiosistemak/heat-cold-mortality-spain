# Deaths from heat and cold in Spain: code and data

*[Versión en español](README.es.md)*

This repository belongs to two papers:

1. **Deaths from heat and cold in Spain, 2015–2026: how many, how we know, and how sure we can be.**
   How many deaths are associated with heat and cold in the 52 provinces, and how far the calculation can be trusted.
2. **Which Days Should Trigger a Heat Alert? An Observational Comparison of Temperature Thresholds and Forecasts of Deaths in the 52 Provinces of Spain, 2023–2026.**
   Whether the official temperature thresholds or a forecast of deaths choose better days for an alert.

Authors: Marco Capó and Ane Fullaondo, Biosistemak Institute for Health Systems Research (Bilbao, Spain).

All data are open, and all deaths are daily counts by province: there are no personal data here.

## What is in each folder

| Folder | What it holds |
|---|---|
| `papers/` | The data behind every figure of the main texts (small CSV files) and the scripts that draw them |
| `heatmort/` | The Python package: downloads, population-weighted temperature, statistical model, machine learning, simulations, alerts, forecasts |
| `R/` | The reference statistical model in R (packages `dlnm` and `mixmeta`) |
| `analyses/` | Further analyses that read the results of the package |
| `inputs/` | Official 2026 heat thresholds by zone, the previous ones, and the number of alerts issued in 2025 (Ministry of Health) |
| `configs/` | Every option of the analysis, in one file |
| `slurms/` | Job scripts to run everything on a computing cluster |
| `docs/` | How to run it, data sources, how to adapt it to another country, how to avoid leakage in model comparisons |
| `tests/` | Automatic tests, on made-up data |

## Redraw the figures (one minute)

You need Python 3.10 or later.

```bash
pip install numpy pandas matplotlib
python papers/1_burden/make_figures.py
python papers/2_alerts/make_figures.py
```

The figures appear in `papers/1_burden/figures/` and `papers/2_alerts/figures/`.

## Test the method on made-up data (about ten minutes)

```bash
pip install -e .[ml,test]
pytest -q tests
```

## Repeat the whole study

It takes tens of gigabytes of downloads and a computing cluster: see [`docs/RUNNING.md`](docs/RUNNING.md).
Free keys are needed (Copernicus, ECMWF and AEMET). **Keep them in your home folder, never in this one.**

## How a number of heat deaths is obtained

1. For each province we take the deaths and the mean temperature of every day.
2. A statistical model learns how the risk of death changes with temperature. The lowest point of that curve is the *optimum temperature*.
3. Each day warmer than the optimum has a *relative risk*: 1.64 means 64% more deaths than at the optimum. Of 1.64 deaths, 0.64 are due to heat, which is 39%.
4. That share of the day's deaths is added up over all the days and provinces.

Heat deaths are therefore calculated, not counted one by one. The first paper shows when the calculation is right and when it is not.

## Data sources and credits

Deaths: MoMo, Instituto de Salud Carlos III. Population: INE and Eurostat. Temperature: ERA5-Land (Copernicus Climate Change Service) and AEMET stations
(© AEMET). Weather forecasts: ECMWF (TIGGE). Air pollution: CAMS (Copernicus). Thresholds and alerts: Ministerio de Sanidad. Map of the provinces: © Instituto
Geográfico Nacional, through [es-atlas](https://github.com/martgnz/es-atlas). Neither the European Commission nor ECMWF is responsible for any use of
their data here. Links and licences: [`docs/DATA_SOURCES.md`](docs/DATA_SOURCES.md).

## Licence and citation

Code: MIT ([`LICENSE`](LICENSE)). The data keep the licences of their sources. To cite this work, see [`CITATION.cff`](CITATION.cff).

The package also has modules that the two papers do not use, such as projections of future climate.
