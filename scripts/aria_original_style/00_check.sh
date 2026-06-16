#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ARIA_ROOT="${ARIA_ROOT:-/home/donghwi/Desktop/aria_data}"
ARIA_ENV="${OPENMAVIS_ARIA_ENV:-openmavis-aria}"
EVO_ENV="${OPENMAVIS_EVO_ENV:-openmavis-evo}"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 SEQ"
  exit 1
fi

SEQ="$1"
RAW_DIR="${ARIA_ROOT}/${SEQ}"
DATASET_DIR="${REPO_ROOT}/datasets/aria_${SEQ}_stereo_aria_fisheye"
EVAL_DIR="${REPO_ROOT}/evaluation/aria_${SEQ}_stereo_aria_fisheye"
LOG_DIR="${REPO_ROOT}/logs/aria_original_style/${SEQ}"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/check.log"
exec > >(tee "${LOG_FILE}") 2>&1

find_single_file() {
  local root="$1"
  local name_pattern="$2"
  mapfile -t matches < <(find "$root" -maxdepth 4 -type f -name "$name_pattern" | sort)
  if [[ ${#matches[@]} -eq 0 ]]; then
    echo ""
    return
  fi
  if [[ ${#matches[@]} -gt 1 ]]; then
    echo "[ERROR] Multiple matches for ${name_pattern} under ${root}:"
    printf '  %s\n' "${matches[@]}"
    exit 1
  fi
  echo "${matches[0]}"
}

find_single_pathmatch() {
  local root="$1"
  local path_pattern="$2"
  mapfile -t matches < <(find "$root" -path "$path_pattern" -type f | sort)
  if [[ ${#matches[@]} -eq 0 ]]; then
    echo ""
    return
  fi
  if [[ ${#matches[@]} -gt 1 ]]; then
    echo "[ERROR] Multiple matches for ${path_pattern} under ${root}:"
    printf '  %s\n' "${matches[@]}"
    exit 1
  fi
  echo "${matches[0]}"
}

count_pngs() {
  local dir="$1"
  [[ -d "$dir" ]] && find "$dir" -maxdepth 1 -name "*.png" | wc -l || echo 0
}

line_count() {
  local file="$1"
  [[ -f "$file" ]] && wc -l < "$file" || echo 0
}

VRS="$(find_single_file "${RAW_DIR}" "*.vrs")"
MPS_CSV="$(find_single_pathmatch "${RAW_DIR}" "*/slam/closed_loop_trajectory.csv")"
CALIB_JSONL="$(find_single_pathmatch "${RAW_DIR}" "*/slam/online_calibration.jsonl")"

echo "Repository  : ${REPO_ROOT}"
echo "Sequence    : ${SEQ}"
echo "RAW_DIR     : ${RAW_DIR}"
echo "DATASET_DIR : ${DATASET_DIR}"
echo "EVAL_DIR    : ${EVAL_DIR}"
echo
echo "Repo files"
echo "  Vocabulary/ORBvoc.txt                       : $([[ -f "${REPO_ROOT}/Vocabulary/ORBvoc.txt" ]] && echo yes || echo no)"
echo "  Examples/Stereo-Inertial/stereo_inertial_euroc : $([[ -x "${REPO_ROOT}/Examples/Stereo-Inertial/stereo_inertial_euroc" ]] && echo yes || echo no)"
echo "  tools/aria_to_orbslam3_euroc.py            : $([[ -f "${REPO_ROOT}/tools/aria_to_orbslam3_euroc.py" ]] && echo yes || echo no)"
echo "  tools/aria_evo_prepare.py                  : $([[ -f "${REPO_ROOT}/tools/aria_evo_prepare.py" ]] && echo yes || echo no)"
echo "  tools/aria_evo_single_report.py            : $([[ -f "${REPO_ROOT}/tools/aria_evo_single_report.py" ]] && echo yes || echo no)"
echo
echo "Raw inputs"
echo "  VRS                : ${VRS:-MISSING}"
echo "  closed_loop CSV    : ${MPS_CSV:-MISSING}"
echo "  online calib JSONL : ${CALIB_JSONL:-MISSING}"
echo
echo "Converted dataset"
echo "  DATASET_DIR        : $([[ -d "${DATASET_DIR}" ]] && echo yes || echo no)"
echo "  Aria.yaml          : $([[ -f "${DATASET_DIR}/Aria.yaml" ]] && echo yes || echo no)"
echo "  timestamps.txt     : $([[ -f "${DATASET_DIR}/timestamps.txt" ]] && echo yes || echo no)"
echo "  cam0 data          : $([[ -d "${DATASET_DIR}/mav0/cam0/data" ]] && echo yes || echo no)"
echo "  cam1 data          : $([[ -d "${DATASET_DIR}/mav0/cam1/data" ]] && echo yes || echo no)"
echo "  imu0/data.csv      : $([[ -f "${DATASET_DIR}/mav0/imu0/data.csv" ]] && echo yes || echo no)"
echo "  cam0 count         : $(count_pngs "${DATASET_DIR}/mav0/cam0/data")"
echo "  cam1 count         : $(count_pngs "${DATASET_DIR}/mav0/cam1/data")"
echo "  timestamps         : $(line_count "${DATASET_DIR}/timestamps.txt")"
echo "  imu lines          : $(line_count "${DATASET_DIR}/mav0/imu0/data.csv")"
echo
echo "Existing trajectories"
echo "  f_aria_${SEQ}_stereo_aria_fisheye_inertial.txt  : $([[ -f "${REPO_ROOT}/f_aria_${SEQ}_stereo_aria_fisheye_inertial.txt" ]] && echo yes || echo no)"
echo "  kf_aria_${SEQ}_stereo_aria_fisheye_inertial.txt : $([[ -f "${REPO_ROOT}/kf_aria_${SEQ}_stereo_aria_fisheye_inertial.txt" ]] && echo yes || echo no)"
echo
echo "Conda envs"
echo "  ${ARIA_ENV} : $(conda env list | awk '{print $1}' | grep -qx "${ARIA_ENV}" && echo yes || echo no)"
echo "  ${EVO_ENV}  : $(conda env list | awk '{print $1}' | grep -qx "${EVO_ENV}" && echo yes || echo no)"
echo
echo "evo availability"
echo "  evo_ape   : $(command -v evo_ape || echo missing)"
echo "  evo_rpe   : $(command -v evo_rpe || echo missing)"
echo "  evo_traj  : $(command -v evo_traj || echo missing)"
echo
echo "Done. Log saved to ${LOG_FILE}"
