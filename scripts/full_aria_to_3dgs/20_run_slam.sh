#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/pipeline_config.sh"

usage() {
  echo "Usage: $0 SEQ [--viewer] [--no-viewer] [--run-name NAME]"
  exit 1
}

[[ $# -ge 1 ]] || usage

SEQ_ARG=""
RUN_NAME_OVERRIDE=""
VIEWER_FLAG=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --viewer) VIEWER_FLAG=1 ;;
    --no-viewer) VIEWER_FLAG=0 ;;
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
LOG_FILE="${FULL_LOG_DIR}/20_run_slam_${RUN_NAME}.log"
exec > >(tee "${LOG_FILE}") 2>&1

require_file "${OPENMAVIS_ROOT}/Examples/Stereo-Inertial/stereo_inertial_euroc"
require_file "${OPENMAVIS_ROOT}/Vocabulary/ORBvoc.txt"
require_file "${DATASET_DIR}/Aria.yaml"
require_file "${DATASET_DIR}/timestamps.txt"
require_dir "${DATASET_DIR}/mav0/cam0/data"
require_dir "${DATASET_DIR}/mav0/cam1/data"
require_file "${DATASET_DIR}/mav0/imu0/data.csv"

TRAJ_F="${OPENMAVIS_ROOT}/f_${RUN_NAME}.txt"
TRAJ_KF="${OPENMAVIS_ROOT}/kf_${RUN_NAME}.txt"

if [[ -e "${TRAJ_F}" || -e "${TRAJ_KF}" ]]; then
  echo "[ERROR] trajectory output already exists for run name ${RUN_NAME}"
  echo "        ${TRAJ_F}"
  echo "        ${TRAJ_KF}"
  echo "Use --run-name NAME to protect existing results."
  exit 1
fi

if [[ -e "${ORB_EXPORT_DIR}" ]]; then
  echo "[ERROR] ORB export directory already exists: ${ORB_EXPORT_DIR}"
  echo "Use a different sequence/run context or move existing export first."
  exit 1
fi

mkdir -p "${ORB_EXPORT_DIR}"

cd "${OPENMAVIS_ROOT}"
OPENMAVIS_EXPORT_3DGS_DIR="${ORB_EXPORT_DIR}" \
./Examples/Stereo-Inertial/stereo_inertial_euroc \
  Vocabulary/ORBvoc.txt \
  "${DATASET_DIR}/Aria.yaml" \
  "${DATASET_DIR}" \
  "${DATASET_DIR}/timestamps.txt" \
  "${RUN_NAME}" \
  "${VIEWER_FLAG}" \
  2>&1 | tee -a "${LOG_FILE}"

[[ -f "${TRAJ_F}" ]] || { echo "[ERROR] Missing trajectory: ${TRAJ_F}"; exit 1; }
[[ -f "${TRAJ_KF}" ]] || { echo "[ERROR] Missing keyframe trajectory: ${TRAJ_KF}"; exit 1; }

echo
echo "Run outputs:"
echo "  trajectory     : ${TRAJ_F}"
echo "  keyframes       : ${TRAJ_KF}"
echo "  traj line count : $(wc -l < "${TRAJ_F}")"
echo "  kf line count   : $(wc -l < "${TRAJ_KF}")"
echo "  ORB export dir  : ${ORB_EXPORT_DIR}"

if grep -q "Segmentation fault\\|core dumped" "${LOG_FILE}"; then
  echo "[WARN] crash signature found in log"
fi

if grep -q "Pangolin X11: Failed to create an OpenGL context" "${LOG_FILE}"; then
  echo "[WARN] Pangolin/OpenGL context creation failed."
  echo "       This is an NVIDIA/OpenGL/viewer environment issue, not a SLAM algorithm issue."
  echo "       Retry with --no-viewer or verify nvidia-smi and Xorg/Wayland status."
fi

echo "Log saved to ${LOG_FILE}"
