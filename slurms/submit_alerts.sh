#!/bin/bash
# Zones, alerts, heat waves and further checks. Run from the project folder when `submit_all.sh` has finished.
#   bash slurms/submit_alerts.sh
# The analysis with weather stations (95) needs a free AEMET key in ~/.aemet_api_key.
set -euo pipefail
mkdir -p slurms/logs
sb() { sbatch --parsable "$@"; }
j80=$(sb slurms/80_zones_static.slurm)
j81=$(sb --dependency=afterok:$j80 slurms/81_zones_exposure.slurm)
j82=$(sb --dependency=afterok:$j81 slurms/82_zones_thresholds.slurm)
j83=$(sb --dependency=afterany:$j82 slurms/83_decision.slurm)
j84=$(sb slurms/84_episodes.slurm)
j85=$(sb --dependency=afterany:$j82:$j84 slurms/85_retrospective_forecasts.slurm)
j86=$(sb slurms/86_mechanisms.slurm)
j87=$(sb slurms/87_weekly.slurm)
j88=$(sb slurms/88_precision.slurm)
j89=$(sb slurms/89_multiverse.slurm)
j92=$(sb slurms/92_burden_split.slurm)
j93=$(sb --dependency=afterok:$j82 slurms/93_zones_bootstrap.slurm)
j94=$(sb --dependency=afterany:$j83 slurms/94_decision_vintage.slurm)
j96=$(sb slurms/96_review_burden.slurm)
dep97=$j82:$j83:$j94
if [ -s "$HOME/.aemet_api_key" ] || [ -n "${AEMET_API_KEY:-}" ]; then
  j95=$(sb --dependency=afterok:$j82 slurms/95_stations.slurm); dep97=$dep97:$j95
else
  echo "no AEMET key: job 95 (weather stations) not submitted"
fi
j97=$(sb --dependency=afterany:$dep97 slurms/97_review_alerts.slurm)
j90=$(sb --dependency=afterany:$j97:$j85:$j86:$j87:$j88:$j89:$j92:$j93:$j96 slurms/90_finish.slurm)
echo "submitted; the last job is $j90"
