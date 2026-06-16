#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ARIA_ROOT="${ARIA_ROOT:-/home/donghwi/Desktop/aria_data}"
ARIA_ENV="${OPENMAVIS_ARIA_ENV:-openmavis-aria}"

usage() {
  echo "Usage: $0 SEQ [--skip-existing] [--overwrite]"
  exit 1
}

[[ $# -ge 1 ]] || usage

SEQ=""
SKIP_EXISTING=0
OVERWRITE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-existing) SKIP_EXISTING=1 ;;
    --overwrite) OVERWRITE=1 ;;
    -h|--help) usage ;;
    *)
      if [[ -z "${SEQ}" ]]; then
        SEQ="$1"
      else
        usage
      fi
      ;;
  esac
  shift
done

RAW_DIR="${ARIA_ROOT}/${SEQ}"
DATASET_DIR="${REPO_ROOT}/datasets/aria_${SEQ}_stereo_aria_fisheye"
LOG_DIR="${REPO_ROOT}/logs/aria_original_style/${SEQ}"
mkdir -p "${LOG_DIR}" "${REPO_ROOT}/datasets"
LOG_FILE="${LOG_DIR}/convert.log"
exec > >(tee "${LOG_FILE}") 2>&1

find_single_vrs() {
  mapfile -t matches < <(find "$1" -maxdepth 2 -type f -name "*.vrs" | sort)
  if [[ ${#matches[@]} -eq 0 ]]; then
    echo "[ERROR] No VRS file found under $1"
    exit 1
  fi
  if [[ ${#matches[@]} -gt 1 ]]; then
    echo "[ERROR] Multiple VRS files found under $1:"
    printf '  %s\n' "${matches[@]}"
    exit 1
  fi
  echo "${matches[0]}"
}

VRS="$(find_single_vrs "${RAW_DIR}")"

if [[ -e "${DATASET_DIR}" ]]; then
  if [[ ${SKIP_EXISTING} -eq 1 ]]; then
    echo "[INFO] Dataset already exists, skipping conversion: ${DATASET_DIR}"
    exit 0
  fi
  if [[ ${OVERWRITE} -eq 1 ]]; then
    echo "[WARN] Removing existing dataset: ${DATASET_DIR}"
    rm -rf "${DATASET_DIR}"
  else
    echo "[ERROR] Dataset already exists: ${DATASET_DIR}"
    echo "Use --skip-existing or --overwrite."
    exit 1
  fi
fi

if ! conda env list | awk '{print $1}' | grep -qx "${ARIA_ENV}"; then
  echo "[ERROR] Conda env '${ARIA_ENV}' not found."
  exit 1
fi

conda run -n "${ARIA_ENV}" python "${REPO_ROOT}/tools/aria_to_orbslam3_euroc.py" \
  --mode stereo-aria-fisheye \
  --input "${VRS}" \
  --output "${DATASET_DIR}" \
  --left camera-slam-left \
  --right camera-slam-right \
  --imu imu-right \
  --viewer 0

test -f "${DATASET_DIR}/Aria.yaml"
test -f "${DATASET_DIR}/timestamps.txt"
test -d "${DATASET_DIR}/mav0/cam0/data"
test -d "${DATASET_DIR}/mav0/cam1/data"
test -f "${DATASET_DIR}/mav0/imu0/data.csv"
grep -q 'Camera.type: "Fisheye624"' "${DATASET_DIR}/Aria.yaml"

cam0_count=$(find "${DATASET_DIR}/mav0/cam0/data" -maxdepth 1 -name "*.png" | wc -l)
ts_count=$(wc -l < "${DATASET_DIR}/timestamps.txt")
echo "cam0 image count : ${cam0_count}"
echo "timestamps count : ${ts_count}"

conda run -n "${ARIA_ENV}" python - <<PY
from pathlib import Path
root = Path("${DATASET_DIR}")
ts = [x.strip() for x in (root / "timestamps.txt").read_text().splitlines() if x.strip()]
cam0 = root / "mav0/cam0/data"
miss = [t for t in ts if not (cam0 / f"{t}.png").exists()]
print("timestamp/png mismatch count:", len(miss))
print("first mismatches:", miss[:5])
PY

echo "Done. Log saved to ${LOG_FILE}"
