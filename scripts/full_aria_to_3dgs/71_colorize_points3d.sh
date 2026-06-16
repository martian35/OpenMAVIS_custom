#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/pipeline_config.sh"

usage() {
  echo "Usage: $0 SEQ [--prune-invisible] [--color-aggregation median|mean] [--copy-images|--symlink-images] [--max-images N] [--sample-every N]"
  exit 1
}

[[ $# -ge 1 ]] || usage

SEQ_ARG=""
PRUNE_INVISIBLE=0
COLOR_AGGREGATION="median"
IMAGE_MODE="symlink"
MAX_IMAGES=0
SAMPLE_EVERY=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prune-invisible) PRUNE_INVISIBLE=1 ;;
    --color-aggregation)
      shift
      [[ $# -gt 0 ]] || usage
      COLOR_AGGREGATION="$1"
      ;;
    --copy-images) IMAGE_MODE="copy" ;;
    --symlink-images) IMAGE_MODE="symlink" ;;
    --max-images)
      shift
      [[ $# -gt 0 ]] || usage
      MAX_IMAGES="$1"
      ;;
    --sample-every)
      shift
      [[ $# -gt 0 ]] || usage
      SAMPLE_EVERY="$1"
      ;;
    -h|--help) usage ;;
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

set_seq_paths "${SEQ_ARG}"
LOG_FILE="${FULL_LOG_DIR}/71_colorize_points3d.log"
exec > >(tee "${LOG_FILE}") 2>&1

INPUT_GS_DATA="${GS_DATA_DIR}"
if [[ "${PRUNE_INVISIBLE}" -eq 1 ]]; then
  OUTPUT_GS_DATA="${BRIDGE_ROOT}/3dgs_data/${SEQ}_colored_pruned"
elif [[ "${COLOR_AGGREGATION}" == "mean" ]]; then
  OUTPUT_GS_DATA="${BRIDGE_ROOT}/3dgs_data/${SEQ}_colored_mean"
else
  OUTPUT_GS_DATA="${BRIDGE_ROOT}/3dgs_data/${SEQ}_colored"
fi

require_file "${INPUT_GS_DATA}/export_summary.txt"
require_file "${INPUT_GS_DATA}/sparse/0/cameras.txt"
require_file "${INPUT_GS_DATA}/sparse/0/images.txt"
require_file "${INPUT_GS_DATA}/sparse/0/points3D.txt"
require_dir "${INPUT_GS_DATA}/images"

if [[ -e "${OUTPUT_GS_DATA}" ]]; then
  echo "[ERROR] output already exists: ${OUTPUT_GS_DATA}"
  exit 1
fi

args=(
  --input "${INPUT_GS_DATA}"
  --output "${OUTPUT_GS_DATA}"
  --color-aggregation "${COLOR_AGGREGATION}"
  --sample-every "${SAMPLE_EVERY}"
)

if [[ "${PRUNE_INVISIBLE}" -eq 1 ]]; then
  args+=(--prune-invisible)
fi
if [[ "${IMAGE_MODE}" == "copy" ]]; then
  args+=(--copy-images)
else
  args+=(--symlink-images)
fi
if [[ "${MAX_IMAGES}" -gt 0 ]]; then
  args+=(--max-images "${MAX_IMAGES}")
fi

if conda_env_exists "${ARIA_ENV}"; then
  conda run -n "${ARIA_ENV}" python "${OPENMAVIS_ROOT}/tools/colorize_3dgs_points_from_rgb.py" "${args[@]}"
else
  python3 "${OPENMAVIS_ROOT}/tools/colorize_3dgs_points_from_rgb.py" "${args[@]}"
fi

echo
echo "==== colorize_summary.txt ===="
cat "${OUTPUT_GS_DATA}/colorize_summary.txt"
echo
echo "==== head points3D.txt ===="
head -n 10 "${OUTPUT_GS_DATA}/sparse/0/points3D.txt"
echo
echo "==== changed RGB sample ===="
python3 - <<PY
from pathlib import Path
p = Path(${OUTPUT_GS_DATA@Q}) / "sparse/0/points3D.txt"
shown = 0
for line in p.read_text().splitlines():
    s = line.strip()
    if not s or s.startswith('#'):
        continue
    parts = s.split()
    rgb = tuple(map(int, parts[4:7]))
    if rgb != (128, 128, 128):
        print(parts[0], rgb)
        shown += 1
    if shown >= 10:
        break
print(f"shown={shown}")
PY
echo
echo "Generated files:"
find "${OUTPUT_GS_DATA}" -maxdepth 3 -type f | sort
echo "Log saved to ${LOG_FILE}"
