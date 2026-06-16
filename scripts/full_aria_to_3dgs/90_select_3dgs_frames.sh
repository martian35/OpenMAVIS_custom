#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/pipeline_config.sh"

usage() {
  local code="${1:-1}"
  cat <<EOF
Usage: $0 --seq SEQ [--alias 0416] [--dataset-alias 0416_full] [--output-alias 0416_sel800]
          [--target-count 800] [--min-spacing 1] [--dry-run|--execute] [--overwrite] [--copy-images]
EOF
  exit "${code}"
}

SEQ_ARG=""
ALIAS="0416"
DATASET_ALIAS="0416_full"
OUTPUT_ALIAS="0416_sel800"
TARGET_COUNT="800"
MIN_SPACING="1"
DRY_RUN=1
OVERWRITE=0
COPY_IMAGES=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --seq) shift; [[ $# -gt 0 ]] || usage 1; SEQ_ARG="$1" ;;
    --alias) shift; [[ $# -gt 0 ]] || usage 1; ALIAS="$1" ;;
    --dataset-alias) shift; [[ $# -gt 0 ]] || usage 1; DATASET_ALIAS="$1" ;;
    --output-alias) shift; [[ $# -gt 0 ]] || usage 1; OUTPUT_ALIAS="$1" ;;
    --target-count) shift; [[ $# -gt 0 ]] || usage 1; TARGET_COUNT="$1" ;;
    --min-spacing) shift; [[ $# -gt 0 ]] || usage 1; MIN_SPACING="$1" ;;
    --dry-run) DRY_RUN=1 ;;
    --execute) DRY_RUN=0 ;;
    --overwrite) OVERWRITE=1 ;;
    --copy-images) COPY_IMAGES=1 ;;
    -h|--help) usage 0 ;;
    *) usage 1 ;;
  esac
  shift
done

[[ -n "${SEQ_ARG}" ]] || usage 1
set_seq_paths "${SEQ_ARG}"

INPUT_DATASET="${GS_CLEAN_DATA_ROOT}/${DATASET_ALIAS}"
OUTPUT_DATASET="${GS_CLEAN_DATA_ROOT}/${OUTPUT_ALIAS}"
POSE_UNCERTAINTY_CSV="${INPUT_DATASET}/pose_uncertainty/frame_pose_uncertainty.csv"
SPARSE_DEPTH_SUMMARY_CSV="${BRIDGE_ROOT}/3dgs_depth_targets/${DATASET_ALIAS}_orb_depth/sparse_depth_summary.csv"
LOG_DIR="${ABLATION_LOG_ROOT}/${ALIAS}"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/select_frames_${OUTPUT_ALIAS}.log"
exec > >(tee "${LOG_FILE}") 2>&1

require_file "${OPENMAVIS_ROOT}/tools/select_3dgs_frames.py"
require_dir "${INPUT_DATASET}"
require_file "${INPUT_DATASET}/rgb_match_summary.csv"
require_file "${INPUT_DATASET}/sparse/0/images.txt"
require_file "${INPUT_DATASET}/sparse/0/cameras.txt"
require_file "${INPUT_DATASET}/sparse/0/points3D.txt"
require_file "${INPUT_DATASET}/export_summary.txt"

if [[ ! -f "${POSE_UNCERTAINTY_CSV}" ]]; then
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[INFO] pose uncertainty report missing: ${POSE_UNCERTAINTY_CSV}"
    echo "[INFO] suggested command:"
    echo "./scripts/full_aria_to_3dgs/84_analyze_pose_uncertainty.sh ${SEQ} --dataset-dir ${INPUT_DATASET}"
  else
    echo "[INFO] generating pose uncertainty report for input dataset"
    ./scripts/full_aria_to_3dgs/84_analyze_pose_uncertainty.sh "${SEQ}" --dataset-dir "${INPUT_DATASET}"
  fi
fi

CMD=(python3 "${OPENMAVIS_ROOT}/tools/select_3dgs_frames.py" --input-dataset "${INPUT_DATASET}" --output-dataset "${OUTPUT_DATASET}" --target-count "${TARGET_COUNT}" --min-spacing "${MIN_SPACING}")
[[ -f "${POSE_UNCERTAINTY_CSV}" ]] && CMD+=(--pose-uncertainty-csv "${POSE_UNCERTAINTY_CSV}")
[[ -f "${SPARSE_DEPTH_SUMMARY_CSV}" ]] && CMD+=(--sparse-depth-summary-csv "${SPARSE_DEPTH_SUMMARY_CSV}")
[[ "${COPY_IMAGES}" -eq 1 ]] && CMD+=(--copy-images)
[[ "${OVERWRITE}" -eq 1 ]] && CMD+=(--overwrite)

printf '[RUN] '
printf '%q ' "${CMD[@]}"
printf '
'

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "[DRY-RUN] no files written"
  echo "[NEXT] sparse ORB depth target build command:"
  echo "./scripts/full_aria_to_3dgs/89_build_sparse_orb_depth_targets.sh --seq ${SEQ} --alias ${ALIAS} --dataset-alias ${OUTPUT_ALIAS} --output-name ${OUTPUT_ALIAS}_orb_depth --execute --overwrite"
  exit 0
fi

if [[ -e "${OUTPUT_DATASET}" && "${OVERWRITE}" -ne 1 ]]; then
  echo "[ERROR] output dataset already exists: ${OUTPUT_DATASET}"
  exit 1
fi

if [[ -e "${OUTPUT_DATASET}" && "${OVERWRITE}" -eq 1 ]]; then
  ensure_safe_delete_path "${OUTPUT_DATASET}" "${GS_CLEAN_DATA_ROOT}"
fi

"${CMD[@]}"

./scripts/full_aria_to_3dgs/check_3dgs_pipeline_consistency.sh "${SEQ}" --dataset-path "${OUTPUT_DATASET}"

echo "[NEXT] sparse ORB depth target build command:"
echo "./scripts/full_aria_to_3dgs/89_build_sparse_orb_depth_targets.sh --seq ${SEQ} --alias ${ALIAS} --dataset-alias ${OUTPUT_ALIAS} --output-name ${OUTPUT_ALIAS}_orb_depth --execute --overwrite"
