#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/pipeline_config.sh"

usage() {
  echo "Usage: $0 SEQ [--compare-mps-full] [--keyframe-only]"
  exit 1
}

[[ $# -ge 1 ]] || usage

SEQ_ARG="$1"
shift

COMPARE_MPS_FULL=0
KEYFRAME_ONLY=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --compare-mps-full)
      COMPARE_MPS_FULL=1
      ;;
    --keyframe-only)
      KEYFRAME_ONLY=1
      ;;
    -h|--help)
      usage
      ;;
    *)
      echo "[ERROR] unknown option: $1"
      usage
      ;;
  esac
  shift
done

set_seq_paths "${SEQ_ARG}"
ANALYSIS_DIR="${BRIDGE_ROOT}/analysis/${SEQ}_visibility"
LOG_FILE="${FULL_LOG_DIR}/53_analyze_3dgs_visibility.log"
mkdir -p "${ANALYSIS_DIR}"
exec > >(tee "${LOG_FILE}") 2>&1

require_file "${OPENMAVIS_ROOT}/tools/analyze_3dgs_dataset_visibility.py"
require_dir "${GS_DATA_DIR}"
require_file "${GS_DATA_DIR}/sparse/0/cameras.txt"
require_file "${GS_DATA_DIR}/sparse/0/images.txt"
require_file "${GS_DATA_DIR}/sparse/0/points3D.txt"
require_dir "${ORB_EXPORT_DIR}"
require_file "${ORB_EXPORT_DIR}/keyframes.jsonl"
require_cmd conda
conda_env_exists "${ARIA_ENV}" || { echo "[ERROR] missing conda env: ${ARIA_ENV}"; exit 1; }

ARGS=(
  --seq "${SEQ}"
  --keyframe-dataset "${GS_DATA_DIR}"
  --analysis-dir "${ANALYSIS_DIR}"
  --orb-export-dir "${ORB_EXPORT_DIR}"
  --training-output-root "${BRIDGE_ROOT}/3dgs_output"
)

if [[ "${COMPARE_MPS_FULL}" -eq 1 ]]; then
  MPS_DATASET="${BRIDGE_ROOT}/3dgs_data/${SEQ}_mps_full_100"
  require_dir "${MPS_DATASET}"
  require_file "${MPS_DATASET}/sparse/0/cameras.txt"
  require_file "${MPS_DATASET}/sparse/0/images.txt"
  require_file "${MPS_DATASET}/sparse/0/points3D.txt"
  ARGS+=(--compare-mps-full --mps-dataset "${MPS_DATASET}")
fi

conda run -n "${ARIA_ENV}" python "${OPENMAVIS_ROOT}/tools/analyze_3dgs_dataset_visibility.py" "${ARGS[@]}"

echo
echo "Generated files:"
find "${ANALYSIS_DIR}" -maxdepth 2 -type f | sort
echo "Log saved to ${LOG_FILE}"
