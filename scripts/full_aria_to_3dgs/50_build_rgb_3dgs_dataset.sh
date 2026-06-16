#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/pipeline_config.sh"

usage() {
  local code="${1:-1}"
  echo "Usage: $0 SEQ [--train_image_mode keyframe|all] [--train_image_stride N] [--pose_match_tolerance_ms MS] [--variant NAME] [--run-name NAME] [--overwrite]"
  echo "       aliases: --train-image-mode, --train-image-stride"
  exit "${code}"
}

[[ $# -ge 1 ]] || usage 1

SEQ_ARG=""
TRAIN_IMAGE_MODE="keyframe"
TRAIN_IMAGE_STRIDE="1"
POSE_MATCH_TOLERANCE_MS="20.0"
VARIANT=""
RUN_NAME=""
OVERWRITE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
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
    --variant)
      shift
      [[ $# -gt 0 ]] || usage 1
      VARIANT="$1"
      ;;
    --run-name)
      shift
      [[ $# -gt 0 ]] || usage 1
      RUN_NAME="$1"
      ;;
    --overwrite)
      OVERWRITE=1
      ;;
    -h|--help)
      usage 0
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

set_seq_paths "${SEQ_ARG}"
RUN_NAME="${RUN_NAME:-${DEFAULT_RUN_NAME}}"
FULL_FRAMES_JSONL="${ORB_EXPORT_DIR}/full_frames_raw_world.jsonl"
if [[ -n "${VARIANT}" ]]; then
  GS_DATA_OUT="${BRIDGE_ROOT}/3dgs_data/${SEQ}_${VARIANT}"
else
  GS_DATA_OUT="${GS_DATA_DIR}"
fi

LOG_FILE="${FULL_LOG_DIR}/50_build_rgb_3dgs_dataset_${TRAIN_IMAGE_MODE}.log"
exec > >(tee "${LOG_FILE}") 2>&1

for path in \
  "${ORB_EXPORT_DIR}/keyframes.jsonl" \
  "${ORB_EXPORT_DIR}/map_points.jsonl" \
  "${ORB_EXPORT_DIR}/observations.jsonl" \
  "${DATASET_DIR}/Aria.yaml"
do
  require_file "${path}"
done
require_dir "${RAW_DIR}"

if [[ "${TRAIN_IMAGE_MODE}" == "all" ]]; then
  require_file "${FULL_FRAMES_JSONL}"
fi

if [[ -e "${GS_DATA_OUT}" ]]; then
  if [[ "${OVERWRITE}" -eq 1 ]]; then
    ensure_safe_delete_path "${GS_DATA_OUT}" "${BRIDGE_ROOT}/3dgs_data"
    echo "[WARN] removing existing 3DGS dataset output: ${GS_DATA_OUT}"
    rm -rf "${GS_DATA_OUT}"
  else
    echo "[ERROR] 3DGS dataset output already exists: ${GS_DATA_OUT}"
    echo "        use --variant NAME for a separate output, or --overwrite to rebuild it."
    exit 1
  fi
fi

conda_env_exists "${ARIA_ENV}" || { echo "[ERROR] missing conda env: ${ARIA_ENV}"; exit 1; }

EXPORT_ARGS=(
  --export-dir "${ORB_EXPORT_DIR}"
  --dataset "${DATASET_DIR}"
  --raw-dir "${RAW_DIR}"
  --out "${GS_DATA_OUT}"
  --camera rgb
  --train_image_mode "${TRAIN_IMAGE_MODE}"
  --train_image_stride "${TRAIN_IMAGE_STRIDE}"
  --pose_match_tolerance_ms "${POSE_MATCH_TOLERANCE_MS}"
)

if [[ -f "${FULL_FRAMES_JSONL}" ]]; then
  EXPORT_ARGS+=(--full-frames-jsonl "${FULL_FRAMES_JSONL}")
fi

conda run -n "${ARIA_ENV}" python "${OPENMAVIS_ROOT}/tools/export_openmavis_rgb_3dgs_dataset.py" "${EXPORT_ARGS[@]}"

require_dir "${GS_DATA_OUT}/images"
require_file "${GS_DATA_OUT}/sparse/0/cameras.txt"
require_file "${GS_DATA_OUT}/sparse/0/images.txt"
require_file "${GS_DATA_OUT}/sparse/0/points3D.txt"
require_file "${GS_DATA_OUT}/export_summary.txt"
require_file "${GS_DATA_OUT}/rgb_match_summary.csv"

python3 - <<PY_SUMMARY
from pathlib import Path
import csv

root = Path(${GS_DATA_OUT@Q})
images = sorted((root / "images").glob("*.png"))
points = 0
with (root / "sparse/0/points3D.txt").open("r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line and not line.startswith("#"):
            points += 1

mean_dt = float("nan")
max_dt = float("nan")
rows = []
with (root / "rgb_match_summary.csv").open("r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    rows = list(reader)
if rows:
    dts = [float(r["dt_ms"]) for r in rows]
    mean_dt = sum(dts) / len(dts)
    max_dt = max(dts)

summary = (root / "export_summary.txt").read_text(encoding="utf-8")
print(f"train image mode       : ${TRAIN_IMAGE_MODE}")
print(f"train image stride     : ${TRAIN_IMAGE_STRIDE}")
print(f"pose tolerance ms      : ${POSE_MATCH_TOLERANCE_MS}")
print(f"RGB image count        : {len(images)}")
print(f"points3D count         : {points}")
print(f"pose timestamp mean dt : {mean_dt:.6f} ms")
print(f"pose timestamp max dt  : {max_dt:.6f} ms")
print("cameras.txt exists     : yes")
print("images.txt exists      : yes")
print("points3D.txt exists    : yes")
print("export_summary snippet:")
for line in summary.splitlines()[:16]:
    print(f"  {line}")
PY_SUMMARY

echo "Log saved to ${LOG_FILE}"
echo "3DGS dataset written to ${GS_DATA_OUT}"
