#!/bin/bash
#SBATCH --job-name=hm_01b_smoke_real
#SBATCH --output=slurms/logs/01b_smoke_real_%A.out
#SBATCH --error=slurms/logs/01b_smoke_real_%A.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
# Whole chain on 2 provinces (Bizkaia, Sevilla) x 2 years with REAL downloads (CDS queue: can take hours) into
# ${HEATMORT_DATA}/smoke. CAMS is left out here (full-domain monthly files can take a day); job 12 tests it.
# Resumable: if it hits the time limit, resubmit; finished months are skipped.
set -euo pipefail
NEED_R=1 NEED_CUDA=0 source slurms/env.sh || exit 1
heatmort smoke --real --set models.deep.accelerator=cpu --set sources.cams.enabled=false
