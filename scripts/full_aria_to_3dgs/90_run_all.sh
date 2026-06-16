#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/pipeline_config.sh"

usage() {
  local code="${1:-1}"
  echo "Usage: $0 SEQ [--skip-convert] [--skip-eval] [--skip-orb-export] [--skip-gs-data] [--skip-3dgs-train] [--viewer|--no-viewer] [--iterations N] [--suffix NAME] [--overwrite-convert] [--overwrite-3dgs] [--train_image_mode keyframe|all] [--train_image_stride N] [--pose_match_tolerance_ms MS] [--gs-data-variant NAME]"
  exit "${code}"
}

[[ $# -ge 1 ]] || usage 1

SEQ_ARG=""
SKIP_CONVERT=0
SKIP_EVAL=0
SKIP_ORB_EXPORT=0
SKIP_GS_DATA=0
SKIP_3DGS_TRAIN=0
VIEWER_FLAG="--no-viewer"
ITERATIONS="3000"
SUFFIX="smoke"
OVERWRITE_CONVERT=0
OVERWRITE_3DGS=0
TRAIN_IMAGE_MODE="keyframe"
TRAIN_IMAGE_STRIDE="1"
POSE_MATCH_TOLERANCE_MS="20.0"
GS_DATA_VARIANT=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-convert) SKIP_CONVERT=1 ;;
    --skip-eval) SKIP_EVAL=1 ;;
    --skip-orb-export) SKIP_ORB_EXPORT=1 ;;
    --skip-gs-data) SKIP_GS_DATA=1 ;;
    --skip-3dgs-train) SKIP_3DGS_TRAIN=1 ;;
    --viewer) VIEWER_FLAG="--viewer" ;;
    --no-viewer) VIEWER_FLAG="--no-viewer" ;;
    --iterations)
      shift
      [[ $# -gt 0 ]] || usage 1
      ITERATIONS="$1"
      ;;
    --suffix)
      shift
      [[ $# -gt 0 ]] || usage 1
      SUFFIX="$1"
      ;;
    --overwrite-convert) OVERWRITE_CONVERT=1 ;;
    --overwrite-3dgs) OVERWRITE_3DGS=1 ;;
    --train_image_mode|--train-image-mode)
      shift
      [[ $# -gt 0 ]] || usage 1
      TRAIN_IMAGE_MODE="$1"
      ;;
    --train_image_stride|--train-image-stride)
      shift
      [[ $# -gt 0 ]] || usage 1
      TRAIN_IMAGE_STRIDE="$1"
      ;;
    --pose_match_tolerance_ms|--pose-match-tolerance-ms)
      shift
      [[ $# -gt 0 ]] || usage 1
      POSE_MATCH_TOLERANCE_MS="$1"
      ;;
    --gs-data-variant)
      shift
      [[ $# -gt 0 ]] || usage 1
      GS_DATA_VARIANT="$1"
      ;;
    -h|--help) usage 0 ;;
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

set_seq_paths "${SEQ_ARG}" "${SUFFIX}"
RUN_ALL_LOG="${FULL_LOG_DIR}/run_all_$(date +%Y%m%d_%H%M%S).log"

log() {
  printf '%s %s\n' "[$(date '+%F %T')]" "$*" | tee -a "${RUN_ALL_LOG}"
}

run_step() {
  local label="$1"
  shift
  log "START ${label}"
  "$@"
  log "DONE  ${label}"
}

case "${TRAIN_IMAGE_MODE}" in
  keyframe|all) ;;
  *) echo "[ERROR] --train_image_mode must be keyframe or all"; exit 1 ;;
esac
if ! [[ "${TRAIN_IMAGE_STRIDE}" =~ ^[0-9]+$ ]] || [[ "${TRAIN_IMAGE_STRIDE}" -lt 1 ]]; then
  echo "[ERROR] --train_image_stride must be a positive integer"
  exit 1
fi
if ! [[ "${POSE_MATCH_TOLERANCE_MS}" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
  echo "[ERROR] --pose_match_tolerance_ms must be a non-negative float"
  exit 1
fi

log "sequence=${SEQ} viewer=${VIEWER_FLAG} iterations=${ITERATIONS} suffix=${SUFFIX} train_image_mode=${TRAIN_IMAGE_MODE} train_image_stride=${TRAIN_IMAGE_STRIDE} pose_match_tolerance_ms=${POSE_MATCH_TOLERANCE_MS} gs_data_variant=${GS_DATA_VARIANT:-default}"

run_step "00_check_inputs" "${SCRIPT_DIR}/00_check_inputs.sh" "${SEQ}"

if [[ "${SKIP_CONVERT}" -eq 0 ]]; then
  if [[ "${OVERWRITE_CONVERT}" -eq 1 ]]; then
    run_step "10_convert_aria" "${SCRIPT_DIR}/10_convert_aria.sh" "${SEQ}" --overwrite
  else
    run_step "10_convert_aria" "${SCRIPT_DIR}/10_convert_aria.sh" "${SEQ}" --skip-existing
  fi
else
  log "SKIP 10_convert_aria"
fi

run_step "20_run_slam" "${SCRIPT_DIR}/20_run_slam.sh" "${SEQ}" "${VIEWER_FLAG}"

if [[ "${SKIP_EVAL}" -eq 0 ]]; then
  run_step "30_eval_slam" "${SCRIPT_DIR}/30_eval_slam.sh" "${SEQ}"
else
  log "SKIP 30_eval_slam"
fi

if [[ "${SKIP_ORB_EXPORT}" -eq 0 ]]; then
  run_step "40_export_orb_for_3dgs" "${SCRIPT_DIR}/40_export_orb_for_3dgs.sh" "${SEQ}"
else
  log "SKIP 40_export_orb_for_3dgs"
fi

if [[ "${SKIP_GS_DATA}" -eq 0 ]]; then
  GS_DATA_ARGS=("${SEQ}" --train_image_mode "${TRAIN_IMAGE_MODE}" --train_image_stride "${TRAIN_IMAGE_STRIDE}" --pose_match_tolerance_ms "${POSE_MATCH_TOLERANCE_MS}")
  if [[ -n "${GS_DATA_VARIANT}" ]]; then
    GS_DATA_ARGS+=(--variant "${GS_DATA_VARIANT}")
  fi
  run_step "50_build_rgb_3dgs_dataset" "${SCRIPT_DIR}/50_build_rgb_3dgs_dataset.sh" "${GS_DATA_ARGS[@]}"
else
  log "SKIP 50_build_rgb_3dgs_dataset"
fi

if [[ "${SKIP_3DGS_TRAIN}" -eq 0 ]]; then
  TRAIN_ARGS=("${SEQ}" "${ITERATIONS}" "${SUFFIX}")
  if [[ -n "${GS_DATA_VARIANT}" ]]; then
    TRAIN_ARGS+=(--source-path "${BRIDGE_ROOT}/3dgs_data/${SEQ}_${GS_DATA_VARIANT}")
  fi
  if [[ "${OVERWRITE_3DGS}" -eq 1 ]]; then
    TRAIN_ARGS+=(--overwrite)
  fi
  run_step "60_train_3dgs" "${SCRIPT_DIR}/60_train_3dgs.sh" "${TRAIN_ARGS[@]}"
else
  log "SKIP 60_train_3dgs"
fi

log "Pipeline finished. Summary log: ${RUN_ALL_LOG}"
