#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/pipeline_config.sh"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 SEQ"
  exit 1
fi

set_seq_paths "$1"

LOG_FILE="${FULL_LOG_DIR}/00_check_inputs.log"
exec > >(tee "${LOG_FILE}") 2>&1

require_cmd conda

VRS_PATH=""
MPS_CSV=""
CALIB_JSONL=""
NVIDIA_OK=1
NVIDIA_MSG=""

if [[ -d "${RAW_DIR}" ]]; then
  VRS_PATH="$(find_single_vrs "${RAW_DIR}" 2>/dev/null || true)"
  MPS_CSV="$(find_single_pathmatch "${RAW_DIR}" "*/slam/closed_loop_trajectory.csv" 2>/dev/null || true)"
  CALIB_JSONL="$(find_single_pathmatch "${RAW_DIR}" "*/slam/online_calibration.jsonl" 2>/dev/null || true)"
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  if ! NVIDIA_MSG="$(nvidia-smi 2>&1)"; then
    NVIDIA_OK=0
  fi
else
  NVIDIA_OK=0
  NVIDIA_MSG="nvidia-smi not found"
fi

ARIA_ENV_STATUS="FAIL"
EVO_ENV_STATUS="FAIL"
GS_ENV_STATUS="FAIL"
conda_env_exists "${ARIA_ENV}" && ARIA_ENV_STATUS="OK"
conda_env_exists "${EVO_ENV}" && EVO_ENV_STATUS="OK"
conda_env_exists "${GS_ENV}" && GS_ENV_STATUS="OK"

echo "Raw Aria -> OpenMAVIS -> evo -> ORB export -> RGB 3DGS -> Gaussian Splatting"
echo "sequence: ${SEQ}"
echo
printf '%-28s %-8s %s\n' "Check" "Status" "Detail"
printf '%-28s %-8s %s\n' "-----" "------" "------"

status_row "RAW_DIR" "$([[ -d "${RAW_DIR}" ]] && echo OK || echo FAIL)" "${RAW_DIR}"
status_row "VRS file" "$([[ -n "${VRS_PATH}" ]] && echo OK || echo FAIL)" "${VRS_PATH:-not found}"
status_row "MPS closed_loop" "$([[ -n "${MPS_CSV}" ]] && echo OK || echo FAIL)" "${MPS_CSV:-not found}"
status_row "online_calibration" "$([[ -n "${CALIB_JSONL}" ]] && echo OK || echo WARN)" "${CALIB_JSONL:-not found}"
status_row "stereo_inertial_euroc" "$([[ -f "${OPENMAVIS_ROOT}/Examples/Stereo-Inertial/stereo_inertial_euroc" ]] && echo OK || echo FAIL)" "${OPENMAVIS_ROOT}/Examples/Stereo-Inertial/stereo_inertial_euroc"
status_row "ORB vocabulary" "$([[ -f "${OPENMAVIS_ROOT}/Vocabulary/ORBvoc.txt" ]] && echo OK || echo FAIL)" "${OPENMAVIS_ROOT}/Vocabulary/ORBvoc.txt"
status_row "aria_to_orbslam3" "$([[ -f "${OPENMAVIS_ROOT}/tools/aria_to_orbslam3_euroc.py" ]] && echo OK || echo FAIL)" "${OPENMAVIS_ROOT}/tools/aria_to_orbslam3_euroc.py"
status_row "aria_evo_prepare" "$([[ -f "${OPENMAVIS_ROOT}/tools/aria_evo_prepare.py" ]] && echo OK || echo FAIL)" "${OPENMAVIS_ROOT}/tools/aria_evo_prepare.py"
status_row "aria_evo_single_report" "$([[ -f "${OPENMAVIS_ROOT}/tools/aria_evo_single_report.py" ]] && echo OK || echo FAIL)" "${OPENMAVIS_ROOT}/tools/aria_evo_single_report.py"
status_row "export_openmavis_rgb_3dgs" "$([[ -f "${OPENMAVIS_ROOT}/tools/export_openmavis_rgb_3dgs_dataset.py" ]] && echo OK || echo FAIL)" "${OPENMAVIS_ROOT}/tools/export_openmavis_rgb_3dgs_dataset.py"
status_row "gaussian train.py" "$([[ -f "${GAUSSIAN_ROOT}/train.py" ]] && echo OK || echo FAIL)" "${GAUSSIAN_ROOT}/train.py"
status_row "env ${ARIA_ENV}" "${ARIA_ENV_STATUS}" ""
status_row "env ${EVO_ENV}" "${EVO_ENV_STATUS}" ""
status_row "env ${GS_ENV}" "${GS_ENV_STATUS}" ""
status_row "CUDA_HOME_DEFAULT" "$([[ -d "${CUDA_HOME_DEFAULT}" ]] && echo OK || echo FAIL)" "${CUDA_HOME_DEFAULT}"
status_row "nvidia-smi" "$([[ "${NVIDIA_OK}" -eq 1 ]] && echo OK || echo WARN)" "${NVIDIA_MSG%%$'\n'*}"

echo
echo "Derived paths:"
echo "  DATASET_DIR    = ${DATASET_DIR}"
echo "  DEFAULT_RUN    = ${DEFAULT_RUN_NAME}"
echo "  EVAL_DIR       = ${EVAL_DIR}"
echo "  ORB_EXPORT_DIR = ${ORB_EXPORT_DIR}"
echo "  GS_DATA_DIR    = ${GS_DATA_DIR}"
echo
echo "Log saved to ${LOG_FILE}"
