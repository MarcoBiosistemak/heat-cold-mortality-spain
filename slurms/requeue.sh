# Sourced by long, resumable download jobs (11_exposures, 12_cams). Runs the command in the background; when Slurm
# sends USR1 (15 min before the time limit: #SBATCH --signal=B:USR1@900) the task REQUEUES itself with the same job
# id, so jobs that depend on it keep waiting instead of failing on a TIMEOUT. Finished months are kept (manifests),
# so each run continues where the previous one stopped. If the site refuses the requeue, the task simply stops at the
# time limit as before (resubmit that index by hand). Needs #SBATCH --requeue and --open-mode=append (one log).
run_with_requeue() {
  local task="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}${SLURM_ARRAY_TASK_ID:+_${SLURM_ARRAY_TASK_ID}}"
  local pid rc
  _hm_requeue() {
    echo "[INFO] $(date '+%F %T') time limit in 15 min: requeueing ${task} (finished months are kept)"
    if ! scontrol requeue "${task}"; then
      echo "[WARN] requeue refused: when ${task} stops at the time limit, resubmit it (finished months are skipped)"
    fi
  }
  trap _hm_requeue USR1
  echo "[INFO] $(date '+%F %T') run ${SLURM_RESTART_COUNT:-0} of ${task}: $*"
  "$@" &
  pid=$!
  while :; do
    set +e
    wait "${pid}"
    rc=$?
    set -e
    if (( rc > 128 )) && kill -0 "${pid}" 2>/dev/null; then
      continue                      # woken up by the signal: the command is still running
    fi
    break
  done
  trap - USR1
  return "${rc}"
}
