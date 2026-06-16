#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/pipeline_config.sh"

usage() {
  echo "Usage: $0 SEQ [--viewer|--no-viewer] [--skip-existing] [--overwrite-convert] [--run-name NAME] [--force-gs-data]"
  exit 1
}

[[ $# -ge 1 ]] || usage

SEQ_ARG=""
VIEWER_FLAG="--no-viewer"
SKIP_EXISTING=0
OVERWRITE_CONVERT=0
RUN_NAME_OVERRIDE=""
FORCE_GS_DATA=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --viewer)
      VIEWER_FLAG="--viewer"
      ;;
    --no-viewer)
      VIEWER_FLAG="--no-viewer"
      ;;
    --skip-existing)
      SKIP_EXISTING=1
      ;;
    --overwrite-convert)
      OVERWRITE_CONVERT=1
      ;;
    --run-name)
      shift
      [[ $# -gt 0 ]] || usage
      RUN_NAME_OVERRIDE="$1"
      ;;
    --force-gs-data)
      FORCE_GS_DATA=1
      ;;
    -h|--help)
      usage
      ;;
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

[[ -n "${SEQ_ARG}" ]] || usage

set_seq_paths "${SEQ_ARG}"
RUN_NAME="${RUN_NAME_OVERRIDE:-${DEFAULT_RUN_NAME}}"
LOG_FILE="${FULL_LOG_DIR}/92_run_keyframe_until_gs_dataset_${RUN_NAME}.log"
exec > >(tee "${LOG_FILE}") 2>&1

echo "[STEP] 00_check_inputs"
"${SCRIPT_DIR}/00_check_inputs.sh" "${SEQ}"

echo "[STEP] 10_convert_aria"
convert_args=("${SEQ}")
[[ "${SKIP_EXISTING}" -eq 1 ]] && convert_args+=(--skip-existing)
[[ "${OVERWRITE_CONVERT}" -eq 1 ]] && convert_args+=(--overwrite)
"${SCRIPT_DIR}/10_convert_aria.sh" "${convert_args[@]}"

echo "[STEP] 20_run_slam"
TRAJ_F="${OPENMAVIS_ROOT}/f_${RUN_NAME}.txt"
TRAJ_KF="${OPENMAVIS_ROOT}/kf_${RUN_NAME}.txt"
if [[ "${SKIP_EXISTING}" -eq 1 && -f "${TRAJ_F}" && -f "${TRAJ_KF}" && -d "${ORB_EXPORT_DIR}" ]]; then
  echo "[INFO] existing SLAM trajectory and ORB export found; skipping 20_run_slam"
else
  "${SCRIPT_DIR}/20_run_slam.sh" "${SEQ}" "${VIEWER_FLAG}" --run-name "${RUN_NAME}"
fi

echo "[STEP] 40_export_orb_for_3dgs"
if [[ "${SKIP_EXISTING}" -eq 1 && -f "${ORB_EXPORT_DIR}/keyframes.jsonl" && -f "${ORB_EXPORT_DIR}/map_points.jsonl" && -f "${ORB_EXPORT_DIR}/observations.jsonl" ]]; then
  echo "[INFO] existing ORB export found; skipping regeneration and only verifying"
fi
"${SCRIPT_DIR}/40_export_orb_for_3dgs.sh" "${SEQ}" --run-name "${RUN_NAME}"

if [[ -e "${GS_DATA_DIR}" ]]; then
  if [[ "${FORCE_GS_DATA}" -eq 1 ]]; then
    ensure_safe_delete_path "${GS_DATA_DIR}" "${BRIDGE_ROOT}/3dgs_data"
    echo "[WARN] removing existing GS dataset: ${GS_DATA_DIR}"
    rm -rf "${GS_DATA_DIR}"
  elif [[ "${SKIP_EXISTING}" -eq 1 ]]; then
    echo "[INFO] existing GS dataset found; skipping rebuild"
    echo "[STEP] 53_analyze_3dgs_visibility --keyframe-only"
    "${SCRIPT_DIR}/53_analyze_3dgs_visibility.sh" "${SEQ}" --keyframe-only
    echo
    echo "Done. Keyframe GS dataset is ready:"
    echo "  GS_DATA_DIR = ${GS_DATA_DIR}"
    echo
    echo "Next commands:"
    echo "  ./scripts/full_aria_to_3dgs/60_train_3dgs.sh ${SEQ} 3000 smoke_keyframe --source-path ${GS_DATA_DIR}"
    echo "  ./scripts/full_aria_to_3dgs/60_train_3dgs.sh ${SEQ} 30000 30000_keyframe --source-path ${GS_DATA_DIR}"
    echo "Log saved to ${LOG_FILE}"
    exit 0
  else
    echo "[ERROR] GS dataset already exists: ${GS_DATA_DIR}"
    echo "        rerun with --force-gs-data if you really want to rebuild it"
    exit 1
  fi
fi

echo "[STEP] 50_build_rgb_3dgs_dataset"
"${SCRIPT_DIR}/50_build_rgb_3dgs_dataset.sh" "${SEQ}"

echo "[STEP] 53_analyze_3dgs_visibility --keyframe-only"
"${SCRIPT_DIR}/53_analyze_3dgs_visibility.sh" "${SEQ}" --keyframe-only

echo
echo "Done. Keyframe GS dataset is ready:"
echo "  GS_DATA_DIR = ${GS_DATA_DIR}"
echo
echo "Next commands:"
echo "  ./scripts/full_aria_to_3dgs/60_train_3dgs.sh ${SEQ} 3000 smoke_keyframe --source-path ${GS_DATA_DIR}"
echo "  ./scripts/full_aria_to_3dgs/60_train_3dgs.sh ${SEQ} 30000 30000_keyframe --source-path ${GS_DATA_DIR}"
echo "Log saved to ${LOG_FILE}"
