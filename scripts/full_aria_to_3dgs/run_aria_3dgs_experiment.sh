#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/pipeline_config.sh"

usage() {
  local code="${1:-1}"
  echo "Usage: $0 SEQ [--train_image_mode keyframe|all] [--train_image_stride N] [--pose_match_tolerance_ms MS] [--variant NAME] [--iterations N] [--run-name NAME] [--dry-run|--execute] [--overwrite]"
  exit "${code}"
}

[[ $# -ge 1 ]] || usage 1

SEQ_ARG=""
TRAIN_IMAGE_MODE="keyframe"
TRAIN_IMAGE_STRIDE="1"
POSE_MATCH_TOLERANCE_MS="20.0"
VARIANT=""
ITERATIONS="3000"
RUN_NAME_OVERRIDE=""
DRY_RUN=1
EXECUTE=0
OVERWRITE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --train_image_mode|--train-image-mode)
      shift; [[ $# -gt 0 ]] || usage 1; TRAIN_IMAGE_MODE="$1" ;;
    --train_image_stride|--train-image-stride)
      shift; [[ $# -gt 0 ]] || usage 1; TRAIN_IMAGE_STRIDE="$1" ;;
    --pose_match_tolerance_ms|--pose-match-tolerance-ms)
      shift; [[ $# -gt 0 ]] || usage 1; POSE_MATCH_TOLERANCE_MS="$1" ;;
    --variant)
      shift; [[ $# -gt 0 ]] || usage 1; VARIANT="$1" ;;
    --iterations)
      shift; [[ $# -gt 0 ]] || usage 1; ITERATIONS="$1" ;;
    --run-name)
      shift; [[ $# -gt 0 ]] || usage 1; RUN_NAME_OVERRIDE="$1" ;;
    --dry-run)
      DRY_RUN=1; EXECUTE=0 ;;
    --execute)
      DRY_RUN=0; EXECUTE=1 ;;
    --overwrite)
      OVERWRITE=1 ;;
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

case "${TRAIN_IMAGE_MODE}" in
  keyframe|all) ;;
  *) echo "[ERROR] --train_image_mode must be keyframe or all"; exit 1 ;;
esac
if ! [[ "${TRAIN_IMAGE_STRIDE}" =~ ^[0-9]+$ ]] || [[ "${TRAIN_IMAGE_STRIDE}" -lt 1 ]]; then
  echo "[ERROR] --train_image_stride must be a positive integer"
  exit 1
fi
if ! [[ "${ITERATIONS}" =~ ^[0-9]+$ ]] || [[ "${ITERATIONS}" -lt 1 ]]; then
  echo "[ERROR] --iterations must be a positive integer"
  exit 1
fi
if ! [[ "${POSE_MATCH_TOLERANCE_MS}" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
  echo "[ERROR] --pose_match_tolerance_ms must be a non-negative float"
  exit 1
fi

set_seq_paths "${SEQ_ARG}"
RUN_NAME="${RUN_NAME_OVERRIDE:-${DEFAULT_RUN_NAME}_rawworldfix}"
if [[ -z "${VARIANT}" ]]; then
  if [[ "${TRAIN_IMAGE_MODE}" == "keyframe" ]]; then
    VARIANT="keyframe_rawworldfix"
  elif [[ "${TRAIN_IMAGE_STRIDE}" == "1" && "${POSE_MATCH_TOLERANCE_MS}" == "20.0" ]]; then
    VARIANT="all_tol20_rawworldfix"
  else
    tol_tag="${POSE_MATCH_TOLERANCE_MS%.*}"
    VARIANT="all_stride${TRAIN_IMAGE_STRIDE}_tol${tol_tag}_rawworldfix"
  fi
fi

GS_DATA_VARIANT_PATH="${BRIDGE_ROOT}/3dgs_data/${SEQ}_${VARIANT}"
GS_OUTPUT_VARIANT_PATH="${GS_EXPERIMENT_OUTPUT_ROOT}/${SEQ}_${VARIANT}"
VARIANT_LOG_DIR="${EXPERIMENT_LOG_DIR}/${VARIANT}"
mkdir -p "${VARIANT_LOG_DIR}" "${MANIFEST_ROOT}" "${GS_EXPERIMENT_OUTPUT_ROOT}"
LOG_FILE="${VARIANT_LOG_DIR}/experiment.log"
MANIFEST_PATH="${MANIFEST_ROOT}/${SEQ}_${VARIANT}.json"
PLANNED_STEPS_FILE="${VARIANT_LOG_DIR}/planned_steps.txt"
exec > >(tee "${LOG_FILE}") 2>&1

orb_export_ready=1
for path in \
  "${ORB_EXPORT_DIR}/keyframes.jsonl" \
  "${ORB_EXPORT_DIR}/map_points.jsonl" \
  "${ORB_EXPORT_DIR}/observations.jsonl" \
  "${ORB_EXPORT_DIR}/full_frames_raw_world.jsonl"
do
  [[ -f "${path}" ]] || orb_export_ready=0
done

SLAM_CMD=("${SCRIPT_DIR}/20_run_slam.sh" "${SEQ}" "--no-viewer" "--run-name" "${RUN_NAME}")
EXPORT_CHECK_CMD=("${SCRIPT_DIR}/40_export_orb_for_3dgs.sh" "${SEQ}" "--run-name" "${RUN_NAME}")
DATASET_CMD=("${SCRIPT_DIR}/50_build_rgb_3dgs_dataset.sh" "${SEQ}" "--train_image_mode" "${TRAIN_IMAGE_MODE}" "--train_image_stride" "${TRAIN_IMAGE_STRIDE}" "--pose_match_tolerance_ms" "${POSE_MATCH_TOLERANCE_MS}" "--variant" "${VARIANT}")
CONSISTENCY_CMD=("${SCRIPT_DIR}/check_3dgs_pipeline_consistency.sh" "${SEQ}" "--variant" "${VARIANT}")
TRAIN_CMD=("${SCRIPT_DIR}/60_train_3dgs.sh" "${SEQ}" "${ITERATIONS}" "${VARIANT}" "--source-path" "${GS_DATA_VARIANT_PATH}" "--output-path" "${GS_OUTPUT_VARIANT_PATH}")
[[ "${OVERWRITE}" -eq 1 ]] && DATASET_CMD+=("--overwrite") && TRAIN_CMD+=("--overwrite")

commands=()
if [[ "${orb_export_ready}" -eq 0 ]]; then
  commands+=("SLAM_EXPORT")
fi
commands+=("EXPORT_CHECK" "DATASET_EXPORT" "CONSISTENCY_CHECK" "TRAIN_3DGS")
printf '%s\n' "${commands[@]}" > "${PLANNED_STEPS_FILE}"

python3 - <<PY
from pathlib import Path
import json
steps = [line.strip() for line in Path(${PLANNED_STEPS_FILE@Q}).read_text(encoding='utf-8').splitlines() if line.strip()]
manifest = {
  'sequence': ${SEQ@Q},
  'variant': ${VARIANT@Q},
  'train_image_mode': ${TRAIN_IMAGE_MODE@Q},
  'train_image_stride': int(${TRAIN_IMAGE_STRIDE@Q}),
  'pose_match_tolerance_ms': float(${POSE_MATCH_TOLERANCE_MS@Q}),
  'iterations': int(${ITERATIONS@Q}),
  'run_name': ${RUN_NAME@Q},
  'dry_run': bool(${DRY_RUN}),
  'execute': bool(${EXECUTE}),
  'overwrite': bool(${OVERWRITE}),
  'paths': {
    'orb_export_dir': ${ORB_EXPORT_DIR@Q},
    'gs_data': ${GS_DATA_VARIANT_PATH@Q},
    'gs_output': ${GS_OUTPUT_VARIANT_PATH@Q},
    'log_dir': ${VARIANT_LOG_DIR@Q},
    'log_file': ${LOG_FILE@Q},
  },
  'orb_export_ready_before_run': bool(${orb_export_ready}),
  'planned_steps': steps,
}
Path(${MANIFEST_PATH@Q}).write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
PY

print_cmd() {
  printf '  '
  printf '%q ' "$@"
  printf '\n'
}

run_cmd() {
  local label="$1"
  shift
  echo "[RUN] ${label}"
  print_cmd "$@"
  "$@"
}

echo "== Aria 3DGS Experiment =="
echo "sequence              : ${SEQ}"
echo "variant               : ${VARIANT}"
echo "train_image_mode      : ${TRAIN_IMAGE_MODE}"
echo "train_image_stride    : ${TRAIN_IMAGE_STRIDE}"
echo "pose tolerance ms     : ${POSE_MATCH_TOLERANCE_MS}"
echo "iterations            : ${ITERATIONS}"
echo "run_name              : ${RUN_NAME}"
echo "orb_export_ready      : ${orb_export_ready}"
echo "dry_run               : ${DRY_RUN}"
echo "execute               : ${EXECUTE}"
echo "manifest              : ${MANIFEST_PATH}"
echo "log_file              : ${LOG_FILE}"
echo

if [[ "${EXECUTE}" -eq 0 ]]; then
  echo "[DRY-RUN] Planned commands:"
  if [[ "${orb_export_ready}" -eq 0 ]]; then
    print_cmd "${SLAM_CMD[@]}"
  else
    echo "  [skip] SLAM/export regeneration not needed; ORB export already contains raw-world full-frame poses."
  fi
  print_cmd "${EXPORT_CHECK_CMD[@]}"
  print_cmd "${DATASET_CMD[@]}"
  print_cmd "${CONSISTENCY_CMD[@]}"
  print_cmd "${TRAIN_CMD[@]}"
  exit 0
fi

if [[ "${orb_export_ready}" -eq 0 ]]; then
  if [[ -e "${ORB_EXPORT_DIR}" && "${OVERWRITE}" -eq 1 ]]; then
    backup_path="${ORB_EXPORT_DIR}_backup_$(date +%Y%m%d_%H%M%S)"
    echo "[WARN] moving incomplete ORB export to ${backup_path}"
    mv "${ORB_EXPORT_DIR}" "${backup_path}"
  elif [[ -e "${ORB_EXPORT_DIR}" ]]; then
    echo "[ERROR] ORB export exists but is incomplete: ${ORB_EXPORT_DIR}"
    echo "        rerun with --overwrite to back it up and regenerate it"
    exit 1
  fi
  run_cmd SLAM_EXPORT "${SLAM_CMD[@]}"
else
  echo "[INFO] Reusing existing ORB export with raw-world full-frame poses."
fi
run_cmd EXPORT_CHECK "${EXPORT_CHECK_CMD[@]}"
run_cmd DATASET_EXPORT "${DATASET_CMD[@]}"
run_cmd CONSISTENCY_CHECK "${CONSISTENCY_CMD[@]}"
run_cmd TRAIN_3DGS "${TRAIN_CMD[@]}"

echo "Experiment finished. Manifest: ${MANIFEST_PATH}"
