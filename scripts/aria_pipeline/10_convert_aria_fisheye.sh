#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ARIA_ROOT="${ARIA_ROOT:-/home/donghwi/Desktop/aria_data}"
ENV_NAME="${OPENMAVIS_ARIA_ENV:-openmavis-aria}"

usage() {
  echo "Usage: $0 SEQ [--skip-existing] [--overwrite]"
  exit 1
}

if [[ $# -lt 1 ]]; then
  usage
fi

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

if [[ -z "${SEQ}" ]]; then
  usage
fi

RAW_DIR="${ARIA_ROOT}/${SEQ}"
OUT="${REPO_ROOT}/datasets/aria_${SEQ}_stereo_aria_fisheye"
LOG_DIR="${REPO_ROOT}/logs/aria_pipeline/${SEQ}"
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
    echo "[ERROR] Multiple VRS files found:"
    printf '  %s\n' "${matches[@]}"
    exit 1
  fi
  echo "${matches[0]}"
}

require_conda_env() {
  if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    echo "[ERROR] Conda environment '${ENV_NAME}' not found."
    echo "Create it first, for example:"
    echo "  conda create -y -n ${ENV_NAME} python=3.10"
    echo "  conda run -n ${ENV_NAME} python -m pip install --upgrade pip"
    echo "  conda run -n ${ENV_NAME} python -m pip install \"projectaria-tools[all]\" opencv-python numpy scipy tqdm pyyaml"
    exit 1
  fi
}

VRS="$(find_single_vrs "${RAW_DIR}")"

echo "Repository : ${REPO_ROOT}"
echo "Sequence   : ${SEQ}"
echo "RAW_DIR    : ${RAW_DIR}"
echo "VRS        : ${VRS}"
echo "OUT        : ${OUT}"
echo "ENV        : ${ENV_NAME}"
echo

require_conda_env

if [[ -e "${OUT}" ]]; then
  if [[ ${SKIP_EXISTING} -eq 1 ]]; then
    echo "[INFO] Output already exists, skipping conversion: ${OUT}"
    exit 0
  fi
  if [[ ${OVERWRITE} -eq 1 ]]; then
    echo "[WARN] Removing existing output: ${OUT}"
    rm -rf "${OUT}"
  else
    echo "[ERROR] Output already exists: ${OUT}"
    echo "Use --skip-existing to keep it, or --overwrite to recreate it."
    exit 1
  fi
fi

conda run -n "${ENV_NAME}" python "${REPO_ROOT}/tools/aria_to_orbslam3_euroc.py" \
  --mode stereo-aria-fisheye \
  --input "${VRS}" \
  --output "${OUT}" \
  --left camera-slam-left \
  --right camera-slam-right \
  --imu imu-right \
  --viewer 0

echo
echo "Post-conversion validation"
test -f "${OUT}/Aria.yaml"
test -f "${OUT}/timestamps.txt"
test -d "${OUT}/mav0/cam0/data"
test -d "${OUT}/mav0/cam1/data"
test -f "${OUT}/mav0/imu0/data.csv"

if ! grep -q 'Camera.type: "Fisheye624"' "${OUT}/Aria.yaml"; then
  echo "[ERROR] Generated Aria.yaml does not select Fisheye624."
  exit 1
fi

cam0_count=$(find "${OUT}/mav0/cam0/data" -maxdepth 1 -name "*.png" | wc -l)
cam1_count=$(find "${OUT}/mav0/cam1/data" -maxdepth 1 -name "*.png" | wc -l)
ts_count=$(wc -l < "${OUT}/timestamps.txt")
imu_count=$(wc -l < "${OUT}/mav0/imu0/data.csv")

echo "  cam0 images  : ${cam0_count}"
echo "  cam1 images  : ${cam1_count}"
echo "  timestamps   : ${ts_count}"
echo "  imu lines    : ${imu_count}"

conda run -n "${ENV_NAME}" python - <<PY
from pathlib import Path
out = Path("${OUT}")
ts = [x.strip() for x in (out / "timestamps.txt").read_text().splitlines() if x.strip()]
cam0 = out / "mav0/cam0/data"
cam1 = out / "mav0/cam1/data"
miss0 = [t for t in ts if not (cam0 / f"{t}.png").exists()]
miss1 = [t for t in ts if not (cam1 / f"{t}.png").exists()]
print("  cam0 missing :", len(miss0), miss0[:5])
print("  cam1 missing :", len(miss1), miss1[:5])
PY

echo
echo "Done. Log saved to ${LOG_FILE}"
