#!/bin/bash
#SBATCH --job-name=hm_31_deep
#SBATCH --output=slurms/logs/31_deep_%A_%a.out
#SBATCH --error=slurms/logs/31_deep_%A_%a.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1
#SBATCH --array=0-11
# N-HiTS and TFT (negative-binomial output) on the GPU, one (model, fold) per array task.
# Any GPU of the general partition (Hyperion: RTX 3090 24 GB, A100, A6000 — all fine for these small models).
# 40G keeps two jobs per RTX 3090 node (94 GB, 2 GPUs). A100s without queueing: submit_all.sh --gpu-partition preemption
# (preemptable: jobs are requeued and simply rerun their (model, fold)).
set -euo pipefail
NEED_R=0 NEED_CUDA=1 source slurms/env.sh || exit 1
heatmort deep --set models.deep.accelerator=gpu
