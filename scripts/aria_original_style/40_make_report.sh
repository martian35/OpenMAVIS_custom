#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 SEQ"
  exit 1
fi

SEQ="$1"
EVAL_DIR="${REPO_ROOT}/evaluation/aria_${SEQ}_stereo_aria_fisheye"
LOG_DIR="${REPO_ROOT}/logs/aria_original_style/${SEQ}"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/report.log"
exec > >(tee "${LOG_FILE}") 2>&1

for path in "${EVAL_DIR}/orb.tum" "${EVAL_DIR}/mps_imu.tum"; do
  [[ -f "${path}" ]] || { echo "[ERROR] Missing required file: ${path}"; exit 1; }
done

if ! command -v evo_ape >/dev/null 2>&1; then
  echo "[ERROR] evo_ape not found in PATH."
  echo "Run this script with the evo environment, for example:"
  echo "  conda run -n openmavis-evo ./scripts/aria_original_style/40_make_report.sh ${SEQ}"
  exit 1
fi

python "${REPO_ROOT}/tools/aria_evo_single_report.py" \
  --dir "${EVAL_DIR}" \
  --title "${SEQ}_stereo-fisheye624-inertial" \
  --pdf-name "aria_${SEQ}_stereo_aria_fisheye_report.pdf" \
  --clean-old

echo
echo "Generated files:"
find "${EVAL_DIR}" -maxdepth 1 -type f \( -name "*.png" -o -name "*.pdf" -o -name "*.txt" -o -name "*.csv" \) | sort
echo
echo "Done. Log saved to ${LOG_FILE}"
