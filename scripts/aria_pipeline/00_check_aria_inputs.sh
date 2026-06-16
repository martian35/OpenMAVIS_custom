#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ARIA_ROOT="${ARIA_ROOT:-/home/donghwi/Desktop/aria_data}"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 SEQ"
  exit 1
fi

SEQ="$1"
RAW_DIR="${ARIA_ROOT}/${SEQ}"
OUT="${REPO_ROOT}/datasets/aria_${SEQ}_stereo_aria_fisheye"
LOG_DIR="${REPO_ROOT}/logs/aria_pipeline/${SEQ}"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/check.log"

exec > >(tee "${LOG_FILE}") 2>&1

find_single_vrs() {
  mapfile -t matches < <(find "$1" -maxdepth 2 -type f -name "*.vrs" | sort)
  if [[ ${#matches[@]} -eq 0 ]]; then
    echo ""
    return
  fi
  if [[ ${#matches[@]} -gt 1 ]]; then
    echo "[ERROR] Multiple VRS files found:"
    printf '  %s\n' "${matches[@]}"
    exit 1
  fi
  echo "${matches[0]}"
}

find_single_file() {
  local root="$1"
  local pattern="$2"
  mapfile -t matches < <(find "$root" -path "$pattern" -type f | sort)
  if [[ ${#matches[@]} -eq 0 ]]; then
    echo ""
    return
  fi
  if [[ ${#matches[@]} -gt 1 ]]; then
    echo "[ERROR] Multiple matches found for pattern ${pattern}:"
    printf '  %s\n' "${matches[@]}"
    exit 1
  fi
  echo "${matches[0]}"
}

count_pngs() {
  local dir="$1"
  if [[ -d "$dir" ]]; then
    find "$dir" -maxdepth 1 -name "*.png" | wc -l
  else
    echo 0
  fi
}

line_count() {
  local file="$1"
  if [[ -f "$file" ]]; then
    wc -l < "$file"
  else
    echo 0
  fi
}

echo "Repository : ${REPO_ROOT}"
echo "ARIA_ROOT  : ${ARIA_ROOT}"
echo "Sequence   : ${SEQ}"
echo "RAW_DIR    : ${RAW_DIR}"
echo

if [[ ! -d "${RAW_DIR}" ]]; then
  echo "[ERROR] Raw dataset directory not found: ${RAW_DIR}"
  exit 1
fi

VRS="$(find_single_vrs "${RAW_DIR}")"
GT_CSV="$(find_single_file "${RAW_DIR}" "*/slam/closed_loop_trajectory.csv")"
ONLINE_CALIB="$(find_single_file "${RAW_DIR}" "*/slam/online_calibration.jsonl")"

echo "Input files"
echo "  VRS             : ${VRS:-MISSING}"
echo "  GT CSV          : ${GT_CSV:-MISSING}"
echo "  online calib    : ${ONLINE_CALIB:-MISSING}"
echo

if [[ -d "${OUT}" ]]; then
  echo "Converted output"
  echo "  OUT             : ${OUT}"
  echo "  Aria.yaml       : $([[ -f "${OUT}/Aria.yaml" ]] && echo yes || echo no)"
  echo "  timestamps.txt  : $([[ -f "${OUT}/timestamps.txt" ]] && echo yes || echo no)"
  echo "  cam0 data dir   : $([[ -d "${OUT}/mav0/cam0/data" ]] && echo yes || echo no)"
  echo "  cam1 data dir   : $([[ -d "${OUT}/mav0/cam1/data" ]] && echo yes || echo no)"
  echo "  imu0/data.csv   : $([[ -f "${OUT}/mav0/imu0/data.csv" ]] && echo yes || echo no)"
  echo "  cam0 count      : $(count_pngs "${OUT}/mav0/cam0/data")"
  echo "  cam1 count      : $(count_pngs "${OUT}/mav0/cam1/data")"
  echo "  timestamps      : $(line_count "${OUT}/timestamps.txt")"
  echo "  imu lines       : $(line_count "${OUT}/mav0/imu0/data.csv")"
else
  echo "Converted output"
  echo "  OUT             : missing (${OUT})"
fi
echo

echo "Existing OpenMAVIS outputs"
echo "  f_aria_${SEQ}.txt  : $([[ -f "${REPO_ROOT}/f_aria_${SEQ}.txt" ]] && echo yes || echo no)"
echo "  kf_aria_${SEQ}.txt : $([[ -f "${REPO_ROOT}/kf_aria_${SEQ}.txt" ]] && echo yes || echo no)"
echo

echo "Executable and tools"
echo "  converter       : $([[ -f "${REPO_ROOT}/tools/aria_to_orbslam3_euroc.py" ]] && echo yes || echo no)"
echo "  slam exe        : $([[ -x "${REPO_ROOT}/Examples/Stereo-Inertial/stereo_inertial_euroc" ]] && echo yes || echo no)"
echo "  vocabulary      : $([[ -f "${REPO_ROOT}/Vocabulary/ORBvoc.txt" ]] && echo yes || echo no)"
echo

echo "evo commands"
echo "  evo_ape         : $(command -v evo_ape || echo missing)"
echo "  evo_rpe         : $(command -v evo_rpe || echo missing)"
echo "  evo_traj        : $(command -v evo_traj || echo missing)"
echo

echo "Done. Log saved to ${LOG_FILE}"
