#!/bin/bash
#SBATCH --job-name=hm_20_dlnm
#SBATCH --output=slurms/logs/20_dlnm_%A_%a.out
#SBATCH --error=slurms/logs/20_dlnm_%A_%a.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --array=0-7
# Two-stage DLNM per subgroup (array: all, men, women, <65, 65+, 65-74, 75-84, 85+; size from
# `heatmort dlnm --count-tasks`), R reference + Python mirror. 65+ subgroups use 65+-weighted exposures.
set -euo pipefail
NEED_R=1 NEED_CUDA=0 source slurms/env.sh || exit 1
heatmort dlnm --stage subgroups --engine auto
