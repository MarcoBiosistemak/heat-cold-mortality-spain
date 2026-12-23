#!/bin/bash
#SBATCH --job-name=hm_02_gpu_probe
#SBATCH --output=slurms/logs/02_gpu_probe_%A.out
#SBATCH --error=slurms/logs/02_gpu_probe_%A.err
#SBATCH --partition=general
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:1
# Deep models (N-HiTS, TFT) on the GPU on the synthetic smoke panel: checks torch+CUDA and neuralforecast.
# Run 01_smoke first.
set -euo pipefail
NEED_R=0 NEED_CUDA=1 source slurms/env.sh || exit 1
python -c 'import torch; print("cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")'
heatmort deep --smoke --synthetic --set models.deep.accelerator=gpu
