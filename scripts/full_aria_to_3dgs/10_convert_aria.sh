#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/pipeline_config.sh"

usage() {
  echo "Usage: $0 SEQ [--overwrite] [--skip-existing]"
  exit 1
}

[[ $# -ge 1 ]] || usage

SEQ_ARG=""
OVERWRITE=0
SKIP_EXISTING=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --overwrite) OVERWRITE=1 ;;
    --skip-existing) SKIP_EXISTING=1 ;;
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
LOG_FILE="${FULL_LOG_DIR}/10_convert_aria.log"
exec > >(tee "${LOG_FILE}") 2>&1

args=("${SEQ}" )
[[ "${SKIP_EXISTING}" -eq 1 ]] && args+=(--skip-existing)
[[ "${OVERWRITE}" -eq 1 ]] && args+=(--overwrite)

"${OPENMAVIS_ROOT}/scripts/aria_original_style/10_convert.sh" "${args[@]}"

require_file "${DATASET_DIR}/Aria.yaml"
require_file "${DATASET_DIR}/timestamps.txt"
require_dir "${DATASET_DIR}/mav0/cam0/data"
require_dir "${DATASET_DIR}/mav0/cam1/data"
require_file "${DATASET_DIR}/mav0/imu0/data.csv"

cam0_count="$(find "${DATASET_DIR}/mav0/cam0/data" -maxdepth 1 -name "*.png" | wc -l)"
cam1_count="$(find "${DATASET_DIR}/mav0/cam1/data" -maxdepth 1 -name "*.png" | wc -l)"
ts_count="$(wc -l < "${DATASET_DIR}/timestamps.txt")"
imu_count="$(wc -l < "${DATASET_DIR}/mav0/imu0/data.csv")"

conda run -n "${ARIA_ENV}" python - <<PY
from pathlib import Path
root = Path(${DATASET_DIR@Q})
ts = [x.strip() for x in (root / "timestamps.txt").read_text().splitlines() if x.strip()]
cam0 = root / "mav0/cam0/data"
cam1 = root / "mav0/cam1/data"
miss0 = [t for t in ts if not (cam0 / f"{t}.png").exists()]
miss1 = [t for t in ts if not (cam1 / f"{t}.png").exists()]
print(f"cam0 count          : {sum(1 for _ in cam0.glob('*.png'))}")
print(f"cam1 count          : {sum(1 for _ in cam1.glob('*.png'))}")
print(f"timestamps count    : {len(ts)}")
print(f"imu line count      : {sum(1 for _ in (root / 'mav0/imu0/data.csv').open())}")
print(f"cam0 mismatch count : {len(miss0)}")
print(f"cam1 mismatch count : {len(miss1)}")
PY

echo
echo "Verified dataset:"
echo "  Aria.yaml      : ${DATASET_DIR}/Aria.yaml"
echo "  timestamps.txt : ${DATASET_DIR}/timestamps.txt"
echo "  cam0 count     : ${cam0_count}"
echo "  cam1 count     : ${cam1_count}"
echo "  timestamps     : ${ts_count}"
echo "  imu lines      : ${imu_count}"
echo "Log saved to ${LOG_FILE}"
