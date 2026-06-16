#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ARIA_ROOT="${ARIA_ROOT:-/home/donghwi/Desktop/aria_data}"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 SEQ [--no-backup]"
  exit 1
fi

SEQ=""
NO_BACKUP=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-backup) NO_BACKUP=1 ;;
    -h|--help) echo "Usage: $0 SEQ [--no-backup]"; exit 0 ;;
    *)
      if [[ -z "${SEQ}" ]]; then
        SEQ="$1"
      else
        echo "Unexpected argument: $1"
        exit 1
      fi
      ;;
  esac
  shift
done

OUT="${REPO_ROOT}/datasets/aria_${SEQ}_stereo_aria_fisheye"
LOG_DIR="${REPO_ROOT}/logs/aria_pipeline/${SEQ}"
RESULT_DIR="${REPO_ROOT}/results/aria_pipeline/${SEQ}/openmavis"
mkdir -p "${LOG_DIR}" "${RESULT_DIR}"
RUN_LOG="${LOG_DIR}/run_openmavis.log"

require_file() {
  if [[ ! -e "$1" ]]; then
    echo "[ERROR] Missing required path: $1"
    exit 1
  fi
}

require_file "${REPO_ROOT}/Examples/Stereo-Inertial/stereo_inertial_euroc"
require_file "${REPO_ROOT}/Vocabulary/ORBvoc.txt"
require_file "${OUT}/Aria.yaml"
require_file "${OUT}/timestamps.txt"
require_file "${OUT}/mav0/cam0/data"
require_file "${OUT}/mav0/cam1/data"
require_file "${OUT}/mav0/imu0/data.csv"

TRAJ_F="${REPO_ROOT}/f_aria_${SEQ}.txt"
TRAJ_KF="${REPO_ROOT}/kf_aria_${SEQ}.txt"

if [[ ${NO_BACKUP} -eq 0 && ( -f "${TRAJ_F}" || -f "${TRAJ_KF}" ) ]]; then
  ts="$(date +%Y%m%d_%H%M%S)"
  backup_dir="${RESULT_DIR}/backup_${ts}"
  mkdir -p "${backup_dir}"
  [[ -f "${TRAJ_F}" ]] && cp -f "${TRAJ_F}" "${backup_dir}/"
  [[ -f "${TRAJ_KF}" ]] && cp -f "${TRAJ_KF}" "${backup_dir}/"
fi

cd "${REPO_ROOT}"
./Examples/Stereo-Inertial/stereo_inertial_euroc \
  Vocabulary/ORBvoc.txt \
  "${OUT}/Aria.yaml" \
  "${OUT}" \
  "${OUT}/timestamps.txt" \
  "aria_${SEQ}" \
  2>&1 | tee "${RUN_LOG}"

[[ -f "${TRAJ_F}" ]] && cp -f "${TRAJ_F}" "${RESULT_DIR}/"
[[ -f "${TRAJ_KF}" ]] && cp -f "${TRAJ_KF}" "${RESULT_DIR}/"
cp -f "${RUN_LOG}" "${RESULT_DIR}/"

SUMMARY="${RESULT_DIR}/run_summary.txt"
{
  echo "Sequence: ${SEQ}"
  echo "Dataset: ${OUT}"
  echo "Trajectory file: ${TRAJ_F}"
  echo "Keyframe file: ${TRAJ_KF}"
  echo
  grep -nE "Camera.type|Fisheye624|Saving trajectory|Saving keyframe trajectory" "${RUN_LOG}" || true
  echo
  echo "New Map created: $(grep -c 'New Map created' "${RUN_LOG}" || true)"
  echo "New Map created with 0 points: $(grep -c 'New Map created with 0 points' "${RUN_LOG}" || true)"
  echo "Less than 15 matches: $(grep -c 'Less than 15' "${RUN_LOG}" || true)"
  echo "Fail to track local map: $(grep -c 'Fail to track local map' "${RUN_LOG}" || true)"
  echo "Active map reset: $(grep -c 'Active map reset' "${RUN_LOG}" || true)"
  echo "not IMU meas: $(grep -c 'not IMU meas' "${RUN_LOG}" || true)"
} > "${SUMMARY}"

echo "Run summary saved to ${SUMMARY}"
