#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/pipeline_config.sh"

usage() {
  local code="${1:-1}"
  echo "Usage: $0 SEQ --mode MODE [--variant NAME] [--model-dir PATH] [--source-dir PATH] [--output-dir PATH] [--iteration N] [--opacity-threshold V] [--scale-threshold V] [--orb-distance-threshold V] [--dry-run]"
  echo "Modes: opacity_only | opacity_and_scale | opacity_and_orb_distance | opacity_scale_orb_distance"
  exit "${code}"
}

[[ $# -ge 1 ]] || usage 1

SEQ_ARG=""
VARIANT=""
MODEL_DIR=""
SOURCE_DIR_OVERRIDE=""
OUTPUT_DIR=""
MODE=""
ITERATION=""
OPACITY_THRESHOLD="0.05"
SCALE_THRESHOLD="0.1"
ORB_DISTANCE_THRESHOLD="0.2"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --variant)
      shift; [[ $# -gt 0 ]] || usage 1; VARIANT="$1" ;;
    --model-dir)
      shift; [[ $# -gt 0 ]] || usage 1; MODEL_DIR="$1" ;;
    --source-dir)
      shift; [[ $# -gt 0 ]] || usage 1; SOURCE_DIR_OVERRIDE="$1" ;;
    --output-dir)
      shift; [[ $# -gt 0 ]] || usage 1; OUTPUT_DIR="$1" ;;
    --mode)
      shift; [[ $# -gt 0 ]] || usage 1; MODE="$1" ;;
    --iteration)
      shift; [[ $# -gt 0 ]] || usage 1; ITERATION="$1" ;;
    --opacity-threshold)
      shift; [[ $# -gt 0 ]] || usage 1; OPACITY_THRESHOLD="$1" ;;
    --scale-threshold)
      shift; [[ $# -gt 0 ]] || usage 1; SCALE_THRESHOLD="$1" ;;
    --orb-distance-threshold)
      shift; [[ $# -gt 0 ]] || usage 1; ORB_DISTANCE_THRESHOLD="$1" ;;
    --dry-run)
      DRY_RUN=1 ;;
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

[[ -n "${SEQ_ARG}" ]] || usage 1
[[ -n "${MODE}" ]] || usage 1
case "${MODE}" in
  opacity_only|opacity_and_scale|opacity_and_orb_distance|opacity_scale_orb_distance) ;;
  *) echo "[ERROR] invalid --mode: ${MODE}"; exit 1 ;;
esac

set_seq_paths "${SEQ_ARG}"
SOURCE_DIR="${SOURCE_DIR_OVERRIDE:-${BRIDGE_ROOT}/3dgs_data/${SEQ}${VARIANT:+_${VARIANT}}}"
DEFAULT_MODEL_DIR="${GS_EXPERIMENT_OUTPUT_ROOT}/${SEQ}${VARIANT:+_${VARIANT}}"
MODEL_DIR="${MODEL_DIR:-${DEFAULT_MODEL_DIR}}"
OUTPUT_DIR="${OUTPUT_DIR:-${GS_EXPERIMENT_OUTPUT_ROOT}/${SEQ}${VARIANT:+_${VARIANT}}_pruned_${MODE}}"

LOG_FILE="${EXPERIMENT_LOG_DIR}/prune_3dgs_floaters_${VARIANT:-default}_${MODE}.log"
exec > >(tee "${LOG_FILE}") 2>&1

require_file "${OPENMAVIS_ROOT}/tools/prune_3dgs_floaters.py"
require_dir "${MODEL_DIR}"
require_dir "${SOURCE_DIR}"

CMD=(conda run -n "${ARIA_ENV}" python "${OPENMAVIS_ROOT}/tools/prune_3dgs_floaters.py" --model-dir "${MODEL_DIR}" --source-dir "${SOURCE_DIR}" --output-dir "${OUTPUT_DIR}" --mode "${MODE}" --opacity-threshold "${OPACITY_THRESHOLD}" --scale-threshold "${SCALE_THRESHOLD}" --orb-distance-threshold "${ORB_DISTANCE_THRESHOLD}")
if [[ -n "${ITERATION}" ]]; then
  CMD+=(--iteration "${ITERATION}")
fi
if [[ "${DRY_RUN}" -eq 1 ]]; then
  CMD+=(--dry-run)
fi

printf '[RUN] '
printf '%q ' "${CMD[@]}"
printf '\n'
"${CMD[@]}"

echo "Log saved to ${LOG_FILE}"
