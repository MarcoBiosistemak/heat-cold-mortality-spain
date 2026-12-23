# Running the whole study

The study was run on a cluster with the Slurm queue system. Nothing here is specific to it except `slurms/modules.sh`, which loads Python and R: edit it for yours.

## 1. Keys

| Service | What for | Where to get it | Where to keep it |
|---|---|---|---|
| Copernicus Climate Data Store | temperature | https://cds.climate.copernicus.eu | `~/.cdsapirc` (two lines: `url:` and `key:`) |
| Copernicus Atmosphere Data Store | air pollution | https://ads.atmosphere.copernicus.eu | `~/.adsapirc` (same format) |
| ECMWF Data Store | archived weather forecasts | https://ecds.ecmwf.int | `~/.ecdsapirc` (same format) |
| AEMET OpenData | weather stations | https://opendata.aemet.es | `~/.aemet_api_key` (the key alone) |

Keep these files readable only by you (`chmod 600 ~/.cdsapirc ~/.adsapirc ~/.ecdsapirc ~/.aemet_api_key`). Never copy a key into this folder. `heatmort check` says whether each service answers.

## 2. Install

```bash
export HEATMORT_DATA=/path/with/space/heatmort_data     # at least 50 GB free
WITH_DL=1 bash slurms/setup_login.sh                    # Python, R packages and tests; WITH_DL=1 adds the deep-learning models
```

Without a cluster: `pip install -r slurms/requirements-lock.txt && pip install -e .[ml,geo,test]`, and in R `Rscript R/install_packages.R`.

## 3. Run

```bash
sbatch slurms/00_check_env.slurm          # is everything in place?
sbatch slurms/01_smoke.slurm              # the whole chain on two provinces and made-up data
bash slurms/submit_all.sh                 # downloads, temperature, models, simulations (paper 1; days, mostly waiting for downloads)
bash slurms/submit_alerts.sh              # when the previous step has finished: zones, stations, alerts, heat waves (paper 2) and further checks
bash slurms/status.sh                     # progress
```

Add the e-mail options of your cluster to the job files if you want to be told when they end. Every step can be repeated: finished parts are skipped.

## 4. Where the results are

Everything is written under `$HEATMORT_DATA/outputs/`:

| Folder | Content |
|---|---|
| `dlnm/` | risk curves and heat and cold deaths (R is the reference; Python is the check) |
| `epi/` | results by province, age, sex and year; other weather variables; heat waves |
| `validation/` | comparison of methods on unseen years, simulations with a known answer, checks |
| `zones/` | thresholds and risk in the 182 alert zones |
| `forecast/` | forecasts of deaths and the comparison with the official rule |

Then use the scripts of `analyses/`. Options are explained in [`PIPELINE_OPTIONS.md`](PIPELINE_OPTIONS.md).
