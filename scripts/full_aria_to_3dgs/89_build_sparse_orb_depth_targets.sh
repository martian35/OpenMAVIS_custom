#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/pipeline_config.sh"

usage() {
  local code="${1:-1}"
  echo "Usage: $0 --seq SEQ [--alias NAME] [--dataset-alias NAME] [--output-name NAME] [--dry-run] [--execute] [--overwrite] [--min-depth V] [--max-depth V] [--min-valid-points N]"
  exit "${code}"
}

SEQ=""
ALIAS=""
DATASET_ALIAS=""
OUTPUT_NAME=""
DRY_RUN=1
EXECUTE=0
OVERWRITE=0
MIN_DEPTH="0.0"
MAX_DEPTH="1000000000.0"
MIN_VALID_POINTS="20"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --seq) shift; [[ $# -gt 0 ]] || usage 1; SEQ="$1" ;;
    --alias) shift; [[ $# -gt 0 ]] || usage 1; ALIAS="$1" ;;
    --dataset-alias) shift; [[ $# -gt 0 ]] || usage 1; DATASET_ALIAS="$1" ;;
    --output-name) shift; [[ $# -gt 0 ]] || usage 1; OUTPUT_NAME="$1" ;;
    --dry-run) DRY_RUN=1; EXECUTE=0 ;;
    --execute) EXECUTE=1; DRY_RUN=0 ;;
    --overwrite) OVERWRITE=1 ;;
    --min-depth) shift; [[ $# -gt 0 ]] || usage 1; MIN_DEPTH="$1" ;;
    --max-depth) shift; [[ $# -gt 0 ]] || usage 1; MAX_DEPTH="$1" ;;
    --min-valid-points) shift; [[ $# -gt 0 ]] || usage 1; MIN_VALID_POINTS="$1" ;;
    -h|--help) usage 0 ;;
    *) usage 1 ;;
  esac
  shift
done

[[ -n "${SEQ}" ]] || usage 1
set_seq_paths "${SEQ}"
ALIAS="${ALIAS:-${SEQ%%_*}}"
DATASET_ALIAS="${DATASET_ALIAS:-${ALIAS}_s5}"
OUTPUT_NAME="${OUTPUT_NAME:-${DATASET_ALIAS}_orb_depth}"

DATASET_DIR_USE="${GS_CLEAN_DATA_ROOT}/${DATASET_ALIAS}"
ORB_EXPORT_DIR_USE="${BRIDGE_ROOT}/runs/${SEQ}/orb_export"
DEPTH_TARGET_ROOT="${BRIDGE_ROOT}/3dgs_depth_targets"
OUTPUT_DIR_USE="${DEPTH_TARGET_ROOT}/${OUTPUT_NAME}"
LOG_DIR="${ABLATION_LOG_ROOT}/${ALIAS}"
mkdir -p "${LOG_DIR}" "${DEPTH_TARGET_ROOT}"
LOG_FILE="${LOG_DIR}/sparse_orb_depth_${OUTPUT_NAME}.log"
exec > >(tee "${LOG_FILE}") 2>&1

require_dir "${DATASET_DIR_USE}"
require_dir "${ORB_EXPORT_DIR_USE}"
require_file "${DATASET_DIR_USE}/sparse/0/cameras.txt"
require_file "${DATASET_DIR_USE}/sparse/0/images.txt"
require_file "${DATASET_DIR_USE}/sparse/0/points3D.txt"
require_file "${DATASET_DIR_USE}/rgb_match_summary.csv"

conda_env_exists "${ARIA_ENV}" || { echo "[ERROR] missing conda env: ${ARIA_ENV}"; exit 1; }

CMD=(
  conda run -n "${ARIA_ENV}" python "${OPENMAVIS_ROOT}/tools/build_sparse_orb_depth_targets.py"
  --source-dir "${DATASET_DIR_USE}"
  --orb-export-dir "${ORB_EXPORT_DIR_USE}"
  --output-dir "${OUTPUT_DIR_USE}"
  --min-depth "${MIN_DEPTH}"
  --max-depth "${MAX_DEPTH}"
  --min-valid-points "${MIN_VALID_POINTS}"
)

echo "[PLAN] sparse ORB depth target generation"
echo "  seq        : ${SEQ}"
echo "  alias      : ${ALIAS}"
echo "  dataset    : ${DATASET_DIR_USE}"
echo "  orb export : ${ORB_EXPORT_DIR_USE}"
echo "  output     : ${OUTPUT_DIR_USE}"
printf '  command    : '
printf '%q ' "${CMD[@]}"
printf '\n'

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "Dry-run only. No files generated."
  exit 0
fi

if [[ -e "${OUTPUT_DIR_USE}" ]]; then
  if [[ "${OVERWRITE}" -eq 1 ]]; then
    ensure_safe_delete_path "${OUTPUT_DIR_USE}" "${DEPTH_TARGET_ROOT}"
    echo "[WARN] removing existing output: ${OUTPUT_DIR_USE}"
    rm -rf "${OUTPUT_DIR_USE}"
  else
    echo "[ERROR] output already exists: ${OUTPUT_DIR_USE}"
    echo "        rerun with --overwrite to regenerate it"
    exit 1
  fi
fi

"${CMD[@]}" </dev/null
echo "Log saved to ${LOG_FILE}"
