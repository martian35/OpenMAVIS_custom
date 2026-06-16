#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/pipeline_config.sh"

ROOT="${ARIA_RAW_ROOT}"

require_dir "${ROOT}"

printf '%-24s %-4s %-4s %-5s %-7s %-7s %-7s %-10s %-9s %-11s\n' \
  "SEQ" "VRS" "MPS" "CALIB" "DATASET" "F_TRAJ" "KF_TRAJ" "ORB_EXPORT" "GS_DATA" "GS_OUTPUT"
printf '%-24s %-4s %-4s %-5s %-7s %-7s %-7s %-10s %-9s %-11s\n' \
  "---" "---" "---" "-----" "-------" "------" "-------" "----------" "---------" "-----------"

for raw in "${ROOT}"/*; do
  [[ -d "${raw}" ]] || continue
  seq="$(basename "${raw}")"
  set_seq_paths "${seq}" "30000_keyframe"

  vrs="no"
  mps="no"
  calib="no"
  dataset="no"
  ftraj="no"
  kftraj="no"
  orbexp="no"
  gsdata="no"
  gsout="no"

  find_single_vrs "${RAW_DIR}" >/dev/null 2>&1 && vrs="yes"
  find_single_pathmatch "${RAW_DIR}" "*/slam/closed_loop_trajectory.csv" >/dev/null 2>&1 && mps="yes"
  find_single_pathmatch "${RAW_DIR}" "*/slam/online_calibration.jsonl" >/dev/null 2>&1 && calib="yes"
  [[ -f "${DATASET_DIR}/Aria.yaml" ]] && dataset="yes"
  [[ -f "${OPENMAVIS_ROOT}/f_${DEFAULT_RUN_NAME}.txt" ]] && ftraj="yes"
  [[ -f "${OPENMAVIS_ROOT}/kf_${DEFAULT_RUN_NAME}.txt" ]] && kftraj="yes"
  [[ -f "${ORB_EXPORT_DIR}/keyframes.jsonl" && -f "${ORB_EXPORT_DIR}/map_points.jsonl" && -f "${ORB_EXPORT_DIR}/observations.jsonl" ]] && orbexp="yes"
  [[ -f "${GS_DATA_DIR}/sparse/0/cameras.txt" && -f "${GS_DATA_DIR}/sparse/0/images.txt" && -f "${GS_DATA_DIR}/sparse/0/points3D.txt" ]] && gsdata="yes"
  [[ -d "${GS_OUTPUT_DIR}" ]] && gsout="yes"

  printf '%-24s %-4s %-4s %-5s %-7s %-7s %-7s %-10s %-9s %-11s\n' \
    "${seq}" "${vrs}" "${mps}" "${calib}" "${dataset}" "${ftraj}" "${kftraj}" "${orbexp}" "${gsdata}" "${gsout}"
done
