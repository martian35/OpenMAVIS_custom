#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

usage() {
  echo "Usage: $0 SEQ [--no-viewer]"
  exit 1
}

[[ $# -ge 1 ]] || usage

SEQ=""
VIEWER_FLAG=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-viewer) VIEWER_FLAG=0 ;;
    -h|--help) usage ;;
    *)
      if [[ -z "${SEQ}" ]]; then
        SEQ="$1"
      else
        usage
      fi
      ;;
  esac
  shift
done

RUN_NAME="aria_${SEQ}_stereo_aria_fisheye_inertial"
DATASET_DIR="${REPO_ROOT}/datasets/aria_${SEQ}_stereo_aria_fisheye"
EVAL_DIR="${REPO_ROOT}/evaluation/aria_${SEQ}_stereo_aria_fisheye"
INPUT_DIR="${EVAL_DIR}/input"
LOG_DIR="${REPO_ROOT}/logs/aria_original_style/${SEQ}"
mkdir -p "${LOG_DIR}" "${INPUT_DIR}"
LOG_FILE="${LOG_DIR}/slam.log"

require_path() {
  [[ -e "$1" ]] || { echo "[ERROR] Missing required path: $1"; exit 1; }
}

require_path "${REPO_ROOT}/Examples/Stereo-Inertial/stereo_inertial_euroc"
require_path "${REPO_ROOT}/Vocabulary/ORBvoc.txt"
require_path "${DATASET_DIR}/Aria.yaml"
require_path "${DATASET_DIR}/timestamps.txt"
require_path "${DATASET_DIR}/mav0/cam0/data"
require_path "${DATASET_DIR}/mav0/cam1/data"
require_path "${DATASET_DIR}/mav0/imu0/data.csv"

cd "${REPO_ROOT}"
./Examples/Stereo-Inertial/stereo_inertial_euroc \
  Vocabulary/ORBvoc.txt \
  "${DATASET_DIR}/Aria.yaml" \
  "${DATASET_DIR}" \
  "${DATASET_DIR}/timestamps.txt" \
  "${RUN_NAME}" \
  "${VIEWER_FLAG}" \
  2>&1 | tee "${LOG_FILE}"

TRAJ_F="${REPO_ROOT}/f_${RUN_NAME}.txt"
TRAJ_KF="${REPO_ROOT}/kf_${RUN_NAME}.txt"
[[ -f "${TRAJ_F}" ]] && cp -f "${TRAJ_F}" "${INPUT_DIR}/"
[[ -f "${TRAJ_KF}" ]] && cp -f "${TRAJ_KF}" "${INPUT_DIR}/"
cp -f "${LOG_FILE}" "${INPUT_DIR}/slam.log"

SUMMARY="${EVAL_DIR}/run_summary.txt"
{
  echo "sequence: ${SEQ}"
  echo "run_name: ${RUN_NAME}"
  echo "viewer_flag: ${VIEWER_FLAG}"
  echo "trajectory_file_exists: $([[ -f "${TRAJ_F}" ]] && echo yes || echo no)"
  echo "keyframe_trajectory_file_exists: $([[ -f "${TRAJ_KF}" ]] && echo yes || echo no)"
  echo "trajectory_file_path: ${TRAJ_F}"
  echo "keyframe_file_path: ${TRAJ_KF}"
  echo
  echo "New Map created count: $(grep -c 'New Map created' "${LOG_FILE}" || true)"
  echo "New Map created with 0 points count: $(grep -c 'New Map created with 0 points' "${LOG_FILE}" || true)"
  echo "Less than 15 count: $(grep -c 'Less than 15' "${LOG_FILE}" || true)"
  echo "Fail to track local map count: $(grep -c 'Fail to track local map' "${LOG_FILE}" || true)"
  echo "Active map reset count: $(grep -c 'Active map reset' "${LOG_FILE}" || true)"
  echo "not IMU meas count: $(grep -c 'not IMU meas' "${LOG_FILE}" || true)"
} > "${SUMMARY}"

echo "Run summary saved to ${SUMMARY}"
