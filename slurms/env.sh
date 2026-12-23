#!/bin/bash
# Shared environment for every heatmort job (sourced by the .slurm files, which run from the project folder).
# NEED_R=1 loads R (DLNM reference, INLA); NEED_CUDA=1 loads CUDA when the site profile names a module.
# The Python module used to build the venv is recorded in ${VENV}/heatmort_site.env by setup_login.sh and
# loaded again here, so jobs always run with the interpreter the venv was built from.
PROJECT_ROOT=${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
export USER=${USER:-$(id -un)}
export VENV=${VENV:-/scratch/${USER}/heatmort_venv}
export HEATMORT_DATA=${HEATMORT_DATA:-/scratch/${USER}/heatmort_data}
source "${PROJECT_ROOT}/slurms/modules.sh" || { return 1 2>/dev/null || exit 1; }
[[ -f "${VENV}/bin/activate" ]] || { echo "[STOP] no environment at ${VENV}: run bash slurms/setup_login.sh first"; return 1 2>/dev/null || exit 1; }
PY_MODULE_USED=""
[[ -f "${VENV}/heatmort_site.env" ]] && source "${VENV}/heatmort_site.env"
PY_MODULE_USED=${PY_MODULE_USED:-${PY_CANDIDATES%% *}}
_hm_nounset=0; [[ $- == *u* ]] && _hm_nounset=1 && set +u          # Lmod scripts are not 'set -u' clean
module purge
if [[ "${PY_MODULE_USED}" != "uv" ]]; then
  module load "${PY_MODULE_USED}" || { echo "[STOP] module ${PY_MODULE_USED} (the venv was built with it) does not load"; return 1 2>/dev/null || exit 1; }
fi
if [[ "${NEED_CUDA:-0}" == "1" && -n "${CUDA_MODULE:-}" ]]; then
  module load "${CUDA_MODULE}" 2>/dev/null || echo "[INFO] ${CUDA_MODULE} not loaded (torch brings its own CUDA runtime)"
fi
if [[ "${NEED_R:-1}" == "1" ]]; then
  module load "${R_MODULE}" || echo "[WARN] could not load ${R_MODULE}: the DLNM falls back to the Python mirror"
fi
[[ ${_hm_nounset} == 1 ]] && set -u
export R_LIBS_USER=/scratch/${USER}/R_libs/${R_LIB_TAG}
# modules first, venv last; PYTHONPATH (set by SciPy-bundle and friends) must never shadow the venv
unset PYTHONPATH
source "${VENV}/bin/activate"
[[ "$(command -v python)" == "${VENV}/bin/python" ]] || { echo "[STOP] python is $(command -v python), not ${VENV}/bin/python"; return 1 2>/dev/null || exit 1; }
cd "${PROJECT_ROOT}"
mkdir -p slurms/logs
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-1}}
export MKL_NUM_THREADS=${OMP_NUM_THREADS} OPENBLAS_NUM_THREADS=${OMP_NUM_THREADS}
export MPLBACKEND=Agg
echo "[INFO] ${HM_SITE} job ${SLURM_JOB_ID:-local}${SLURM_ARRAY_TASK_ID:+[${SLURM_ARRAY_TASK_ID}]} on $(hostname) | $(python --version 2>&1) (${PY_MODULE_USED}) | data ${HEATMORT_DATA} | $(date)"
