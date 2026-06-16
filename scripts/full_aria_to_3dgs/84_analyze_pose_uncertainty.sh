#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/pipeline_config.sh"

usage() {
  local code="${1:-1}"
  echo "Usage: $0 SEQ [--variant NAME] [--export-dir PATH] [--dataset-dir PATH] [--raw-dir PATH] [--output-dir PATH]"
  exit "${code}"
}

[[ $# -ge 1 ]] || usage 1

SEQ_ARG=""
VARIANT=""
EXPORT_DIR_OVERRIDE=""
DATASET_DIR_OVERRIDE=""
RAW_DIR_OVERRIDE=""
OUTPUT_DIR_OVERRIDE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --variant)
      shift; [[ $# -gt 0 ]] || usage 1; VARIANT="$1" ;;
    --export-dir)
      shift; [[ $# -gt 0 ]] || usage 1; EXPORT_DIR_OVERRIDE="$1" ;;
    --dataset-dir)
      shift; [[ $# -gt 0 ]] || usage 1; DATASET_DIR_OVERRIDE="$1" ;;
    --raw-dir)
      shift; [[ $# -gt 0 ]] || usage 1; RAW_DIR_OVERRIDE="$1" ;;
    --output-dir)
      shift; [[ $# -gt 0 ]] || usage 1; OUTPUT_DIR_OVERRIDE="$1" ;;
    -h|--help)
      usage 0 ;;
    *)
      if [[ -z "${SEQ_ARG}" ]]; then
        SEQ_ARG="$1"
      else
        usage 1
      fi ;;
  esac
  shift
done

set_seq_paths "${SEQ_ARG}"
EXPORT_DIR="${EXPORT_DIR_OVERRIDE:-${ORB_EXPORT_DIR}}"
if [[ -n "${DATASET_DIR_OVERRIDE}" ]]; then
  DATASET_DIR_USE="${DATASET_DIR_OVERRIDE}"
elif [[ -n "${VARIANT}" ]]; then
  DATASET_DIR_USE="${BRIDGE_ROOT}/3dgs_data/${SEQ}_${VARIANT}"
else
  DATASET_DIR_USE="${GS_DATA_DIR}"
fi
RAW_DIR_USE="${RAW_DIR_OVERRIDE:-${RAW_DIR}}"
OUTPUT_DIR_USE="${OUTPUT_DIR_OVERRIDE:-${DATASET_DIR_USE}/pose_uncertainty}"

LOG_FILE="${EXPERIMENT_LOG_DIR}/analyze_pose_uncertainty_${VARIANT:-default}.log"
exec > >(tee "${LOG_FILE}") 2>&1

require_file "${OPENMAVIS_ROOT}/tools/analyze_frame_pose_uncertainty.py"
require_dir "${EXPORT_DIR}"
require_dir "${DATASET_DIR_USE}"
require_dir "${RAW_DIR_USE}"

CMD=(conda run -n "${ARIA_ENV}" python "${OPENMAVIS_ROOT}/tools/analyze_frame_pose_uncertainty.py" --export-dir "${EXPORT_DIR}" --dataset-dir "${DATASET_DIR_USE}" --raw-dir "${RAW_DIR_USE}" --output-dir "${OUTPUT_DIR_USE}")
printf '[RUN] '
printf '%q ' "${CMD[@]}"
printf '\n'
"${CMD[@]}"

echo "Log saved to ${LOG_FILE}"
