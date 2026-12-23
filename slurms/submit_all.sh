#!/bin/bash
# heatmort — the whole study as dependency-chained Slurm jobs. Run from the project folder on a login node.
#
#   bash slurms/submit_all.sh                     data stage, then (automatically) everything else
#   bash slurms/submit_all.sh --stage data        downloads, exposures, panel only
#   bash slurms/submit_all.sh --stage models      models/forecast/validation/report (panel must exist)
#   options: --skip-cams  --skip-tigge  --skip-deep  --skip-sim  --skip-covid  --skip-projections
#            --gpu-partition preemption   GPU jobs on the preemption partition (Hyperion A100s; requeued if preempted)
#            --dry-run                    print the sbatch commands instead of submitting
#
# Data stage:   10 static+MoMo+census grid+COVID deaths -> 11 ERA5-Land/ERA5/UTCI (array: years) + 12 CAMS (array: years)
#               -> 13 panel -> 14 exposure check (census vs INE/GHSL, 65+ weights, elevation, AEMET) ; 19 launcher
# Model stage:  20 DLNM (array: subgroups) -> 21 consolidate + DLNM CV + Wu (+ INLA) ; 22 DLNM sensitivity variants
#               30 ML (array: model x fold + model x bootstrap chunk)      31 deep (GPU array: model x fold)
#               40 TIGGE download (array: months)  -> 41 forecasting (after 31, 40)
#               50 simulation (array: scenario x replicate chunk; after 21)   51 transfer (array: provinces)
#               52 COVID stress test      53 leave-one-CCAA-out (array: autonomous communities)   54 leakage audit
#               60 Basque case study
#               71 CMIP6 download (array: GCM x SSP) -> 72 prep -> 72 impact (array: experiments, after 21) -> 72 consolidate
#               70 epidemiological layer + health-system lens (after 21, 22 and the projections)
#               99 report (after everything; afterany so one failure does not block it)
# Downloads are resumable: if an array task times out, resubmit the same .slurm (completed chunks are skipped).
set -euo pipefail
mkdir -p slurms/logs
STAGE=all; FLAGS=""
SKIP_CAMS=0; SKIP_TIGGE=0; SKIP_DEEP=0; SKIP_SIM=0; SKIP_COVID=0; SKIP_PROJ=0; GPU_PART=""; DRY=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage) STAGE="$2"; shift 2 ;;
    --skip-cams) SKIP_CAMS=1; FLAGS+=" $1"; shift ;;
    --skip-tigge) SKIP_TIGGE=1; FLAGS+=" $1"; shift ;;
    --skip-deep) SKIP_DEEP=1; FLAGS+=" $1"; shift ;;
    --skip-sim) SKIP_SIM=1; FLAGS+=" $1"; shift ;;
    --skip-covid) SKIP_COVID=1; FLAGS+=" $1"; shift ;;
    --skip-projections) SKIP_PROJ=1; FLAGS+=" $1"; shift ;;
    --gpu-partition) GPU_PART="$2"; FLAGS+=" $1 $2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    *) echo "[!] unknown argument $1" >&2; exit 1 ;;
  esac
done
if [[ ${DRY} == 1 ]]; then
  _CNT=$(mktemp); echo 1000 > "${_CNT}"
  sb() { local n; n=$(( $(cat "${_CNT}") + 1 )); echo "${n}" > "${_CNT}"; echo "sbatch $*" >&2; echo "${n}"; }
else
  sb() { sbatch --parsable "$@"; }
fi
GPU_OPTS=()
[[ -n "${GPU_PART}" ]] && GPU_OPTS=(--partition="${GPU_PART}" --requeue)
hm() { (NEED_R=0 source slurms/env.sh >/dev/null && heatmort "$@" 2>/dev/null) | grep -E '^[0-9]+$' | tail -1; }

if [[ "${STAGE}" == "all" || "${STAGE}" == "data" ]]; then
  NY=$(NEED_R=0 source slurms/env.sh >/dev/null && python -c "from heatmort import config; from heatmort.exposure.aggregate import exposure_years; print(len(exposure_years(config.load())))")
  j10=$(sb slurms/10_download_static.slurm)
  j11=$(sb --dependency=afterok:${j10} --array=0-$((NY-1))%3 slurms/11_exposures.slurm)
  dep13="afterok:${j11}"
  if [[ ${SKIP_CAMS} == 0 ]]; then
    j12=$(sb --dependency=afterok:${j10} --array=0-$((NY-1))%2 slurms/12_cams.slurm)
    dep13="${dep13},afterany:${j12}"
  fi
  j13=$(sb --dependency=${dep13} slurms/13_panel.slurm)
  j14=$(sb --dependency=afterok:${j13} slurms/14_exposure_check.slurm)
  echo "data: 10=${j10} 11=${j11}[${NY} years] 12=${j12:-skipped} 13=${j13} 14=${j14}"
  if [[ "${STAGE}" == "all" ]]; then
    j19=$(sb --dependency=afterok:${j13} --export=ALL,HM_SUBMIT_FLAGS="${FLAGS}" slurms/19_launch_models.slurm)
    echo "launcher 19=${j19} will submit the model stage when the panel exists"
  fi
  exit 0
fi

# ------------------------------------------------------------------------------ model stage (panel exists)
[[ ${DRY} == 1 || -f "${HEATMORT_DATA:-/scratch/${USER}/heatmort_data}/panel/panel.parquet" ]] || { echo "[STOP] no panel yet: run the data stage first"; exit 1; }
(NEED_R=0 source slurms/env.sh >/dev/null && heatmort folds >/dev/null 2>&1) || true
NML=$(hm ml --count-tasks); NDL=$(hm deep --count-tasks); NSIM=$(hm validate --part sim --count-tasks)
NPROV=$(hm validate --part transfer --count-tasks); NTG=$(hm forecast --count-tasks); NSG=$(hm dlnm --count-tasks)
NCC=$(hm validate --part transfer-ccaa --count-tasks); NCM=$(hm projections --step download --count-tasks)
NPI=$(hm projections --step impact --count-tasks)
echo "array sizes: dlnm=${NSG} ml=${NML} deep=${NDL} sim=${NSIM} transfer=${NPROV} transfer-ccaa=${NCC} tigge-months=${NTG} cmip6=${NCM} projections=${NPI}"
for v in NSG NML NDL NSIM NPROV NTG NCC NCM NPI; do [[ -n "${!v}" ]] || { echo "[STOP] could not count tasks (${v}); run: NEED_R=0 source slurms/env.sh && heatmort ml --count-tasks"; exit 1; }; done
j20=$(sb --array=0-$((NSG-1)) slurms/20_dlnm.slurm)
j21=$(sb --dependency=afterany:${j20} slurms/21_dlnm_cv.slurm)
j22=$(sb --dependency=afterany:${j20} slurms/22_dlnm_sensitivity.slurm)
j30=$(sb --array=0-$((NML-1)) slurms/30_ml.slurm)
NIMP=$(hm validate --part importance --count-tasks); j32=$(sb --array=0-$((NIMP-1)) slurms/32_importance.slurm)
dep41="afterany:${j21}"
if [[ ${SKIP_DEEP} == 0 && ${NDL} -gt 0 ]]; then j31=$(sb ${GPU_OPTS[@]+"${GPU_OPTS[@]}"} --array=0-$((NDL-1)) slurms/31_deep.slurm); dep41="${dep41}:${j31}"; fi
if [[ ${SKIP_TIGGE} == 0 && ${NTG} -gt 0 ]]; then j40=$(sb --array=0-$((NTG-1))%2 slurms/40_tigge.slurm); dep41="${dep41}:${j40}"; fi
j41=$(sb --dependency=${dep41} slurms/41_forecast.slurm)
dep99="afterany:${j21}:${j30}:${j32}:${j41}"
if [[ ${SKIP_SIM} == 0 ]]; then j50=$(sb --dependency=afterany:${j21} --array=0-$((NSIM-1)) slurms/50_validation_sim.slurm); dep99="${dep99}:${j50}"; fi
j51=$(sb --array=0-$((NPROV-1)) slurms/51_transfer.slurm)
if [[ ${SKIP_COVID} == 0 ]]; then j52=$(sb slurms/52_covid.slurm); dep99="${dep99}:${j52}"; fi
j53=$(sb --array=0-$((NCC-1)) slurms/53_transfer_ccaa.slurm)
j54=$(sb slurms/54_leakage_audit.slurm)
j60=$(sb slurms/60_basque.slurm)
dep70="afterany:${j21}:${j22}"
if [[ ${SKIP_PROJ} == 0 && ${NCM} -gt 0 ]]; then
  j71=$(sb --array=0-$((NCM-1))%2 slurms/71_cmip6.slurm)
  j72p=$(sb --dependency=afterany:${j71} --export=ALL,HM_STEP=prep slurms/72_projections.slurm)
  j72i=$(sb --dependency=afterok:${j72p},afterany:${j21} --array=0-$((NPI-1)) --export=ALL,HM_STEP=impact slurms/72_projections.slurm)
  j72c=$(sb --dependency=afterany:${j72i} --export=ALL,HM_STEP=consolidate slurms/72_projections.slurm)
  dep70="${dep70}:${j72c}"
fi
j70=$(sb --dependency=${dep70} slurms/70_epi.slurm)
j99=$(sb --dependency=${dep99}:${j51}:${j53}:${j54}:${j60}:${j70} slurms/99_report.slurm)
echo "models: 20=${j20} 21=${j21} 22=${j22} 30=${j30} 31=${j31:-skipped} 40=${j40:-skipped} 41=${j41} 50=${j50:-skipped} 51=${j51} 52=${j52:-skipped} 53=${j53} 54=${j54} 60=${j60}"
echo "projections: 71=${j71:-skipped} 72prep=${j72p:-skipped} 72impact=${j72i:-skipped} 72consolidate=${j72c:-skipped} | epi 70=${j70} | report 99=${j99}"
echo "monitor: bash slurms/status.sh"
