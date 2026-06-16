#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/pipeline_config.sh"

usage() {
  local code="${1:-1}"
  echo "Usage: $0 SEQ [--variant NAME] [--model-dir PATH] [--source-dir PATH] [--output-dir PATH] [--opacity-threshold V] [--large-scale-threshold V] [--skip-nearest-initial-distance]"
  exit "${code}"
}

[[ $# -ge 1 ]] || usage 1

SEQ_ARG=""
VARIANT=""
MODEL_DIR=""
SOURCE_DIR_OVERRIDE=""
OUTPUT_DIR_OVERRIDE=""
OPACITY_THRESHOLD="0.05"
LARGE_SCALE_THRESHOLD="0.1"
SKIP_NEAREST=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --variant)
      shift; [[ $# -gt 0 ]] || usage 1; VARIANT="$1" ;;
    --model-dir)
      shift; [[ $# -gt 0 ]] || usage 1; MODEL_DIR="$1" ;;
    --source-dir)
      shift; [[ $# -gt 0 ]] || usage 1; SOURCE_DIR_OVERRIDE="$1" ;;
    --output-dir)
      shift; [[ $# -gt 0 ]] || usage 1; OUTPUT_DIR_OVERRIDE="$1" ;;
    --opacity-threshold)
      shift; [[ $# -gt 0 ]] || usage 1; OPACITY_THRESHOLD="$1" ;;
    --large-scale-threshold)
      shift; [[ $# -gt 0 ]] || usage 1; LARGE_SCALE_THRESHOLD="$1" ;;
    --skip-nearest-initial-distance)
      SKIP_NEAREST=1 ;;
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
if [[ -n "${VARIANT}" ]]; then
  SOURCE_DIR="${BRIDGE_ROOT}/3dgs_data/${SEQ}_${VARIANT}"
  DEFAULT_MODEL_DIR="${GS_EXPERIMENT_OUTPUT_ROOT}/${SEQ}_${VARIANT}"
else
  SOURCE_DIR="${GS_DATA_DIR}"
  DEFAULT_MODEL_DIR="${GS_OUTPUT_DIR:-${BRIDGE_ROOT}/3dgs_output/${SEQ}_smoke}"
fi
MODEL_DIR="${MODEL_DIR:-${DEFAULT_MODEL_DIR}}"
SOURCE_DIR="${SOURCE_DIR_OVERRIDE:-${SOURCE_DIR}}"
OUTPUT_DIR="${OUTPUT_DIR_OVERRIDE:-${MODEL_DIR}}"

LOG_FILE="${EXPERIMENT_LOG_DIR}/analyze_3dgs_floaters_${VARIANT:-default}.log"
exec > >(tee "${LOG_FILE}") 2>&1

require_file "${OPENMAVIS_ROOT}/tools/analyze_3dgs_floater_report.py"
require_dir "${SOURCE_DIR}"
require_dir "${MODEL_DIR}"

CMD=(python3 "${OPENMAVIS_ROOT}/tools/analyze_3dgs_floater_report.py" --model-dir "${MODEL_DIR}" --source-dir "${SOURCE_DIR}" --output-dir "${OUTPUT_DIR}" --opacity-threshold "${OPACITY_THRESHOLD}" --large-scale-threshold "${LARGE_SCALE_THRESHOLD}")
if [[ "${SKIP_NEAREST}" -eq 1 ]]; then
  CMD+=(--skip-nearest-initial-distance)
fi
printf '[RUN] '
printf '%q ' "${CMD[@]}"
printf '\n'
"${CMD[@]}"

echo "Log saved to ${LOG_FILE}"
