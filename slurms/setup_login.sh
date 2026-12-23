#!/bin/bash
# One-off environment setup. Run INTERACTIVELY on a login node from the project folder (or `sbatch slurms/setup_env.slurm`):
#   bash slurms/setup_login.sh 2>&1 | tee slurms/logs/setup.log            # CPU stack + R packages + tests (~20 min)
#   WITH_DL=1 bash slurms/setup_login.sh 2>&1 | tee slurms/logs/setup.log  # + torch 2.5.1 (CUDA 12.4) + neuralforecast
#   WITH_INLA=1 ...                                                        # + try R-INLA (optional)
#   PY_CANDIDATES=uv ...                                                   # force the standalone CPython route
#   HM_SITE=atlas ...                                                      # Atlas-EDR profile (normally auto-detected)
# What it does: picks Python ${PY_VERSION} (EasyBuild module, or a standalone CPython via uv), creates the venv on
# /scratch, installs the exact tested versions from the site lock file (wheels only: nothing compiles), installs the
# R packages into /scratch/$USER/R_libs/<R version>, runs the test suite and `heatmort check`.
# Safe to rerun; to start over: rm -rf /scratch/$USER/heatmort_venv
set -euo pipefail
export USER=${USER:-$(id -un)}
VENV=${VENV:-/scratch/${USER}/heatmort_venv}
source slurms/modules.sh
export R_LIBS_USER=/scratch/${USER}/R_libs/${R_LIB_TAG}
mkdir -p slurms/logs "${R_LIBS_USER}"
stop() { echo "[STOP] $*"; exit 1; }
ml() { set +u; module "$@"; local rc=$?; set -u; return ${rc}; }      # Lmod is not 'set -u' clean
pyver_ok() { "$1" -c "import sys; sys.exit(0 if '%d.%d' % sys.version_info[:2] == '${PY_VERSION}' else 1)" >/dev/null 2>&1; }
echo "[INFO] site ${HM_SITE}: Python ${PY_VERSION} from [${PY_CANDIDATES}], ${R_MODULE}, lock ${LOCK}, venv ${VENV}"

ensure_uv() {   # uv binary in ${HM_UV_DIR}/bin (only for the standalone-CPython fallback)
  [[ -x "${HM_UV_DIR}/bin/uv" ]] && return 0
  mkdir -p "${HM_UV_DIR}/bin"
  if curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="${HM_UV_DIR}/bin" UV_NO_MODIFY_PATH=1 sh; then
    [[ -x "${HM_UV_DIR}/bin/uv" ]] && return 0
  fi
  # second route: any Python >= 3.8 with pip (e.g. the Anaconda module) fetches the uv wheel from PyPI
  local cand
  for cand in "$(command -v python3 || true)" "Python/Python-3.10.9-Anaconda3-2023.03-1"; do
    [[ -z "${cand}" ]] && continue
    if [[ "${cand}" == */* && ! -x "${cand}" ]]; then ml load "${cand}" >/dev/null 2>&1 || continue; cand=$(command -v python3); fi
    if "${cand}" -m pip install --quiet --target "${HM_UV_DIR}/pkg" uv 2>/dev/null; then
      ln -sf "${HM_UV_DIR}/pkg/bin/uv" "${HM_UV_DIR}/bin/uv"; ml purge; return 0
    fi
  done
  stop "could not install uv (needs https://astral.sh or PyPI); load a Python ${PY_VERSION} module and rerun"
}

# ------------------------------------------------------------------------------ 1. Python + venv
PY_MODULE_USED=""
[[ -f "${VENV}/heatmort_site.env" ]] && source "${VENV}/heatmort_site.env"      # rerun: keep the first choice
if [[ -z "${PY_MODULE_USED}" ]]; then
  for cand in ${PY_CANDIDATES}; do
    if [[ "${cand}" == "uv" ]]; then PY_MODULE_USED=uv; break; fi
    ml purge
    if ml load "${cand}" >/dev/null 2>&1 && pyver_ok python3; then PY_MODULE_USED="${cand}"; break; fi
    echo "[INFO] ${cand}: not available or not Python ${PY_VERSION}; trying the next option"
  done
fi
[[ -n "${PY_MODULE_USED}" ]] || stop "no Python ${PY_VERSION} (tried: ${PY_CANDIDATES})"
ml purge
if [[ "${PY_MODULE_USED}" == "uv" ]]; then
  ensure_uv
  export UV_PYTHON_INSTALL_DIR="${HM_UV_DIR}/python"
  [[ -f "${VENV}/bin/activate" ]] || "${HM_UV_DIR}/bin/uv" venv --seed --python "${PY_VERSION}" "${VENV}"
else
  ml load "${PY_MODULE_USED}" || stop "module ${PY_MODULE_USED} does not load"
  unset PYTHONPATH
  [[ -f "${VENV}/bin/activate" ]] || python3 -m venv "${VENV}"
fi
ml load "${R_MODULE}" || stop "module ${R_MODULE} not found (module avail R)"
unset PYTHONPATH
printf 'PY_MODULE_USED=%q\nHM_SITE_USED=%q\n' "${PY_MODULE_USED}" "${HM_SITE}" > "${VENV}/heatmort_site.env"
source "${VENV}/bin/activate"
PY="${VENV}/bin/python"
[[ "$(command -v python)" == "${PY}" ]] || stop "python is $(command -v python), not ${PY}"
pyver_ok "${PY}" || stop "the venv is not Python ${PY_VERSION}: rm -rf ${VENV} and rerun"
echo "[OK] $("${PY}" --version 2>&1) from ${PY_MODULE_USED}; installing into ${VENV}"

# ------------------------------------------------------------------------------ 2. Python packages
"${PY}" -m pip install -U pip wheel "setuptools<81"
"${PY}" -m pip install --only-binary=:all: -r "${LOCK}" \
  || { echo "[WARN] the exact lock did not install; falling back to the version ranges"; "${PY}" -m pip install --prefer-binary -r slurms/requirements.txt; }
"${PY}" -m pip install --no-deps -e .
if [[ "${WITH_DL:-0}" == "1" ]]; then
  # torch from the PyTorch CUDA index FIRST, then neuralforecast constrained so pip never swaps that torch
  "${PY}" -m pip install "${TORCH_SPEC}" --index-url "${TORCH_INDEX}"
  "${PY}" -m pip install --prefer-binary -c "${DL_CONSTRAINTS}" -r "${DL_LOCK}" \
    || "${PY}" -m pip install --prefer-binary -c "${DL_CONSTRAINTS}" -r slurms/requirements-dl.txt
fi

# ------------------------------------------------------------------------------ 3. R packages
Rscript R/install_packages.R $([[ "${WITH_INLA:-0}" == "1" ]] && echo --inla) || echo "[WARN] R packages incomplete: the Python DLNM mirror will be used"

# ------------------------------------------------------------------------------ 4. tests + check
if [[ "${HM_SKIP_TESTS:-0}" != "1" ]]; then
  "${PY}" -m pytest -q tests -p no:cacheprovider -x || stop "tests failed (see above)"
fi
heatmort check || true
echo "[DONE] environment ready at ${VENV} (${HM_SITE}, ${PY_MODULE_USED}). Next: sbatch slurms/00_check_env.slurm ; sbatch slurms/01_smoke.slurm"
