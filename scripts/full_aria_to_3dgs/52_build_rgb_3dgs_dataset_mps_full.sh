#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/pipeline_config.sh"

usage() {
  echo "Usage: $0 SEQ [--frame-stride N] [--max-frames N] [--max-pose-dt-ms MS] [--seed-source NAME] [--variant NAME] [--force]"
  exit 1
}

[[ $# -ge 1 ]] || usage

SEQ_ARG="$1"
shift

FRAME_STRIDE=10
MAX_FRAMES=100
MAX_POSE_DT_MS=5.0
MAX_ALIGN_DT_MS=5.0
SEED_SOURCE="orb_points_aligned_to_mps"
VARIANT="mps_full_100"
FORCE=0
START_RATIO="0.0"
END_RATIO="1.0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --frame-stride)
      shift
      [[ $# -gt 0 ]] || usage
      FRAME_STRIDE="$1"
      ;;
    --max-frames)
      shift
      [[ $# -gt 0 ]] || usage
      MAX_FRAMES="$1"
      ;;
    --max-pose-dt-ms)
      shift
      [[ $# -gt 0 ]] || usage
      MAX_POSE_DT_MS="$1"
      ;;
    --max-align-dt-ms)
      shift
      [[ $# -gt 0 ]] || usage
      MAX_ALIGN_DT_MS="$1"
      ;;
    --start-ratio)
      shift
      [[ $# -gt 0 ]] || usage
      START_RATIO="$1"
      ;;
    --end-ratio)
      shift
      [[ $# -gt 0 ]] || usage
      END_RATIO="$1"
      ;;
    --seed-source)
      shift
      [[ $# -gt 0 ]] || usage
      SEED_SOURCE="$1"
      ;;
    --variant)
      shift
      [[ $# -gt 0 ]] || usage
      VARIANT="$1"
      ;;
    --force)
      FORCE=1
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
LOG_FILE="${FULL_LOG_DIR}/52_build_rgb_3dgs_dataset_mps_full_${VARIANT}.log"
exec > >(tee "${LOG_FILE}") 2>&1

require_dir "${RAW_DIR}"
require_dir "${ORB_EXPORT_DIR}"
require_file "${ORB_EXPORT_DIR}/keyframes.jsonl"
require_file "${ORB_EXPORT_DIR}/map_points.jsonl"
require_file "${DATASET_DIR}/Aria.yaml"
require_file "${OPENMAVIS_ROOT}/tools/export_mps_full_rgb_3dgs_dataset.py"
require_cmd conda
conda_env_exists "${ARIA_ENV}" || { echo "[ERROR] missing conda env: ${ARIA_ENV}"; exit 1; }

VRS_PATH="$(find_single_vrs "${RAW_DIR}")"
MPS_CSV="$(find_single_pathmatch "${RAW_DIR}" "*/slam/closed_loop_trajectory.csv")"
ONLINE_CALIB="$(find_single_pathmatch "${RAW_DIR}" "*/slam/online_calibration.jsonl")"
ORB_TRAJ="${OPENMAVIS_ROOT}/f_${DEFAULT_RUN_NAME}.txt"
if [[ ! -f "${ORB_TRAJ}" ]]; then
  echo "[WARN] missing full ORB trajectory: ${ORB_TRAJ}"
  echo "       exporter will fall back to keyframes.jsonl for alignment if needed."
fi

OUT_DIR="${BRIDGE_ROOT}/3dgs_data/${SEQ}_${VARIANT}"
if [[ -e "${OUT_DIR}" ]]; then
  if [[ "${FORCE}" -eq 1 ]]; then
    ensure_safe_delete_path "${OUT_DIR}" "${BRIDGE_ROOT}/3dgs_data"
    echo "[WARN] removing existing output: ${OUT_DIR}"
    rm -rf "${OUT_DIR}"
  else
    echo "[ERROR] output already exists: ${OUT_DIR}"
    echo "        rerun with --force to rebuild it"
    exit 1
  fi
fi

echo "[INFO] sequence           : ${SEQ}"
echo "[INFO] variant            : ${VARIANT}"
echo "[INFO] vrs                : ${VRS_PATH}"
echo "[INFO] mps closed loop    : ${MPS_CSV}"
echo "[INFO] online calib       : ${ONLINE_CALIB}"
echo "[INFO] orb export dir     : ${ORB_EXPORT_DIR}"
echo "[INFO] orb traj           : ${ORB_TRAJ}"
echo "[INFO] output dir         : ${OUT_DIR}"
echo "[INFO] frame stride       : ${FRAME_STRIDE}"
echo "[INFO] max frames         : ${MAX_FRAMES}"
echo "[INFO] max pose dt ms     : ${MAX_POSE_DT_MS}"
echo "[INFO] max align dt ms    : ${MAX_ALIGN_DT_MS}"
echo "[INFO] seed source        : ${SEED_SOURCE}"

conda run -n "${ARIA_ENV}" python "${OPENMAVIS_ROOT}/tools/export_mps_full_rgb_3dgs_dataset.py" \
  --export-dir "${ORB_EXPORT_DIR}" \
  --raw-dir "${RAW_DIR}" \
  --out "${OUT_DIR}" \
  --orb-traj "${ORB_TRAJ}" \
  --mps-closed-loop "${MPS_CSV}" \
  --online-calibration "${ONLINE_CALIB}" \
  --pose-source mps_full \
  --frame-source mps_rgb \
  --seed-source "${SEED_SOURCE}" \
  --variant "${VARIANT}" \
  --frame-stride "${FRAME_STRIDE}" \
  --max-frames "${MAX_FRAMES}" \
  --start-ratio "${START_RATIO}" \
  --end-ratio "${END_RATIO}" \
  --max-pose-dt-ms "${MAX_POSE_DT_MS}" \
  --max-align-dt-ms "${MAX_ALIGN_DT_MS}"

require_dir "${OUT_DIR}/images"
require_file "${OUT_DIR}/sparse/0/cameras.txt"
require_file "${OUT_DIR}/sparse/0/images.txt"
require_file "${OUT_DIR}/sparse/0/points3D.txt"
require_file "${OUT_DIR}/export_summary.txt"
require_file "${OUT_DIR}/mps_full_summary.txt"
require_file "${OUT_DIR}/mps_orb_alignment_summary.txt"
require_file "${OUT_DIR}/rgb_match_summary.csv"

python3 - <<PY
from pathlib import Path
import csv
import math

root = Path(${OUT_DIR@Q})
images = sorted((root / "images").glob("*.png"))
points = 0
with (root / "sparse/0/points3D.txt").open("r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line and not line.startswith("#"):
            points += 1

rows = []
with (root / "rgb_match_summary.csv").open("r", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
dts = [float(r["dt_ms"]) for r in rows] if rows else []

print(f"RGB image count         : {len(images)}")
print(f"points3D count          : {points}")
print(f"rgb timestamp mean dt   : {(sum(dts)/len(dts)) if dts else float('nan'):.6f} ms")
print(f"rgb timestamp max dt    : {(max(dts)) if dts else float('nan'):.6f} ms")
print("cameras.txt exists      : yes")
print("images.txt exists       : yes")
print("points3D.txt exists     : yes")
print("summary snippet:")
for line in (root / "mps_full_summary.txt").read_text(encoding="utf-8").splitlines()[:12]:
    print(f"  {line}")
PY

echo "Log saved to ${LOG_FILE}"
