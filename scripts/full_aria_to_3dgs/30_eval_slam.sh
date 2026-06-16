#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/pipeline_config.sh"

usage() {
  echo "Usage: $0 SEQ [--run-name NAME]"
  exit 1
}

[[ $# -ge 1 ]] || usage

SEQ_ARG=""
RUN_NAME_OVERRIDE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-name)
      shift
      [[ $# -gt 0 ]] || usage
      RUN_NAME_OVERRIDE="$1"
      ;;
    -h|--help) usage ;;
    *)
      if [[ -z "${SEQ_ARG}" ]]; then
        SEQ_ARG="$1"
      else
        usage
      fi
      ;;
  esac
  shift
done

set_seq_paths "${SEQ_ARG}"
RUN_NAME="${RUN_NAME_OVERRIDE:-${DEFAULT_RUN_NAME}}"
LOG_FILE="${FULL_LOG_DIR}/30_eval_slam_${RUN_NAME}.log"
exec > >(tee "${LOG_FILE}") 2>&1

[[ -f "${OPENMAVIS_ROOT}/f_${RUN_NAME}.txt" ]] || {
  echo "[ERROR] missing trajectory: ${OPENMAVIS_ROOT}/f_${RUN_NAME}.txt"
  exit 1
}

require_cmd conda
conda_env_exists "${ARIA_ENV}" || { echo "[ERROR] missing conda env: ${ARIA_ENV}"; exit 1; }
conda_env_exists "${EVO_ENV}" || { echo "[ERROR] missing conda env: ${EVO_ENV}"; exit 1; }

MPS_CSV="$(find_single_pathmatch "${RAW_DIR}" "*/slam/closed_loop_trajectory.csv")"
CALIB_JSONL="$(find_single_pathmatch "${RAW_DIR}" "*/slam/online_calibration.jsonl")"
ORB_TRAJ="${OPENMAVIS_ROOT}/f_${RUN_NAME}.txt"
KF_TRAJ="${OPENMAVIS_ROOT}/kf_${RUN_NAME}.txt"

mkdir -p "${EVAL_DIR}/input"
cp -f "${ORB_TRAJ}" "${EVAL_DIR}/input/"
[[ -f "${KF_TRAJ}" ]] && cp -f "${KF_TRAJ}" "${EVAL_DIR}/input/"
[[ -f "${FULL_LOG_DIR}/20_run_slam_${RUN_NAME}.log" ]] && cp -f "${FULL_LOG_DIR}/20_run_slam_${RUN_NAME}.log" "${EVAL_DIR}/input/slam.log"

echo "[INFO] tools/aria_evo_prepare.py in this repo expects online_calibration.jsonl via --calib"
conda run -n "${ARIA_ENV}" python "${OPENMAVIS_ROOT}/tools/aria_evo_prepare.py" \
  --orb "${ORB_TRAJ}" \
  --mps "${MPS_CSV}" \
  --calib "${CALIB_JSONL}" \
  --imu-label imu-right \
  --out "${EVAL_DIR}"

require_file "${EVAL_DIR}/orb.tum"
require_file "${EVAL_DIR}/mps_imu.tum"

conda run -n "${EVO_ENV}" python "${OPENMAVIS_ROOT}/tools/aria_evo_single_report.py" \
  --dir "${EVAL_DIR}" \
  --title "${SEQ}_stereo-fisheye624-inertial" \
  --pdf-name "aria_${SEQ}_stereo_aria_fisheye_report.pdf" \
  --clean-old

echo
echo "Evaluation outputs:"
find "${EVAL_DIR}" -maxdepth 1 -type f \( -name "*.tum" -o -name "*.txt" -o -name "*.csv" -o -name "*.pdf" -o -name "*.png" \) | sort
echo "Log saved to ${LOG_FILE}"
