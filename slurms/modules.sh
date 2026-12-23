#!/bin/bash
# Site profiles: the ONLY place where module names and lock files are set. Sourced by env.sh and setup_login.sh.
# HM_SITE=hyperion|atlas (detected from the host name; override with `export HM_SITE=atlas`).
#
# Hyperion (probed Oct 2026): Rocky Linux 8.10 (glibc 2.28), Lmod 8.7, EasyBuild toolchains up to 2025a,
#   NVIDIA driver 570 (CUDA <= 12.8), /scratch beegfs 2 TiB + 10 M files per user, internet on compute nodes.
#   Python: EasyBuild Python/3.11.3-GCCcore-12.3.0 is a hidden module (SciPy-bundle/2023.07-gfbf-2023a depends
#   on it); R/4.4.1-gfbf-2023a uses the same gfbf-2023a toolchain, so both load side by side.
# Atlas-EDR: CentOS 7 (glibc 2.17), Python/3.10.4-GCCcore-11.3.0, R/4.2.1-foss-2022a.
hm_detect_site() {
  case "$(hostname 2>/dev/null)" in
    hyperion*) echo hyperion ;;
    atlas*)    echo atlas ;;
    *)         echo hyperion ;;
  esac
}
HM_SITE=${HM_SITE:-$(hm_detect_site)}
export HM_SITE
case "${HM_SITE}" in
  hyperion)
    # candidates for Python 3.11, tried in order (the first that loads AND gives python3.11 wins);
    # "uv" = a standalone CPython 3.11 installed by setup_login.sh under /scratch (no module needed)
    PY_CANDIDATES=${PY_CANDIDATES:-"Python/3.11.3-GCCcore-12.3.0 SciPy-bundle/2023.07-gfbf-2023a uv"}
    R_MODULE=${R_MODULE:-R/4.4.1-gfbf-2023a}
    CUDA_MODULE=${CUDA_MODULE:-}                       # not needed: the torch wheels bring the CUDA 12.4 runtime
    PY_VERSION=3.11
    LOCK=slurms/requirements-lock.txt                  # Python 3.11, manylinux_2_28
    DL_LOCK=slurms/requirements-dl-lock.txt
    DL_CONSTRAINTS=slurms/constraints-dl.txt
    TORCH_SPEC="torch==2.5.1"
    TORCH_INDEX=https://download.pytorch.org/whl/cu124
    R_LIB_TAG=4.4
    HM_MAX_FILES_DEFAULT=500000                        # beegfs allows 10 M files: the budget is only a tidiness guard
    ;;
  atlas)
    PY_CANDIDATES=${PY_CANDIDATES:-"Python/3.10.4-GCCcore-11.3.0"}
    R_MODULE=${R_MODULE:-R/4.2.1-foss-2022a}
    CUDA_MODULE=${CUDA_MODULE:-CUDA/12.1.1}
    PY_VERSION=3.10
    LOCK=slurms/atlas/requirements-lock.txt            # Python 3.10, manylinux2014 (LightGBM 3.3.5: glibc 2.17)
    DL_LOCK=slurms/atlas/requirements-dl-lock.txt
    DL_CONSTRAINTS=slurms/atlas/constraints-dl.txt
    TORCH_SPEC="torch==2.5.1"
    TORCH_INDEX=https://download.pytorch.org/whl/cu121
    R_LIB_TAG=4.2
    HM_MAX_FILES_DEFAULT=20000                         # Atlas beegfs chunk-file quota is the binding limit
    ;;
  *)
    echo "[STOP] unknown HM_SITE=${HM_SITE} (hyperion | atlas)"; return 1 2>/dev/null || exit 1 ;;
esac
export HEATMORT_MAX_FILES=${HEATMORT_MAX_FILES:-${HM_MAX_FILES_DEFAULT}}
export HM_UV_DIR=${HM_UV_DIR:-/scratch/${USER:-$(id -un)}/heatmort_uv}   # uv binary + standalone Python (fallback only)
