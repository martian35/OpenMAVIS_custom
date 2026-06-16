#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ARIA_ROOT="${ARIA_ROOT:-/home/donghwi/Desktop/aria_data}"
ARIA_ENV="${OPENMAVIS_ARIA_ENV:-openmavis-aria}"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 SEQ"
  exit 1
fi

SEQ="$1"
RAW_DIR="${ARIA_ROOT}/${SEQ}"
DATASET_DIR="${REPO_ROOT}/datasets/aria_${SEQ}_stereo_aria_fisheye"
EVAL_DIR="${REPO_ROOT}/evaluation/aria_${SEQ}_stereo_aria_fisheye"
LOG_DIR="${REPO_ROOT}/logs/aria_original_style/${SEQ}"
mkdir -p "${LOG_DIR}" "${EVAL_DIR}"
LOG_FILE="${LOG_DIR}/prepare_evo.log"
exec > >(tee "${LOG_FILE}") 2>&1

find_single_pathmatch() {
  local root="$1"
  local path_pattern="$2"
  mapfile -t matches < <(find "$root" -path "$path_pattern" -type f | sort)
  if [[ ${#matches[@]} -eq 0 ]]; then
    echo "[ERROR] No match for ${path_pattern} under ${root}"
    exit 1
  fi
  if [[ ${#matches[@]} -gt 1 ]]; then
    echo "[ERROR] Multiple matches for ${path_pattern} under ${root}:"
    printf '  %s\n' "${matches[@]}"
    exit 1
  fi
  echo "${matches[0]}"
}

if ! conda env list | awk '{print $1}' | grep -qx "${ARIA_ENV}"; then
  echo "[ERROR] Conda env '${ARIA_ENV}' not found."
  exit 1
fi

RUN_NAME="aria_${SEQ}_stereo_aria_fisheye_inertial"
ORB_TRAJ="${REPO_ROOT}/f_${RUN_NAME}.txt"
MPS_CSV="$(find_single_pathmatch "${RAW_DIR}" "*/slam/closed_loop_trajectory.csv")"
CALIB_JSONL="$(find_single_pathmatch "${RAW_DIR}" "*/slam/online_calibration.jsonl")"

[[ -f "${ORB_TRAJ}" ]] || { echo "[ERROR] Missing ORB trajectory: ${ORB_TRAJ}"; exit 1; }
[[ -f "${DATASET_DIR}/Aria.yaml" ]] || { echo "[ERROR] Missing Aria.yaml: ${DATASET_DIR}/Aria.yaml"; exit 1; }

echo "Using current repo tool signature:"
echo "  --calib expects online_calibration.jsonl in this repo version."
echo "  Passing: ${CALIB_JSONL}"

conda run -n "${ARIA_ENV}" python "${REPO_ROOT}/tools/aria_evo_prepare.py" \
  --orb "${ORB_TRAJ}" \
  --mps "${MPS_CSV}" \
  --calib "${CALIB_JSONL}" \
  --imu-label imu-right \
  --out "${EVAL_DIR}"

[[ -f "${EVAL_DIR}/orb.tum" ]] || { echo "[ERROR] Missing ${EVAL_DIR}/orb.tum"; exit 1; }
[[ -f "${EVAL_DIR}/mps_imu.tum" ]] || { echo "[ERROR] Missing ${EVAL_DIR}/mps_imu.tum"; exit 1; }

python3 - "${EVAL_DIR}" <<'PY'
from pathlib import Path
import bisect
import statistics
import sys

e = Path(sys.argv[1])

def read_ts(path: Path):
    out = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        out.append(float(line.split()[0]))
    return out

orb = read_ts(e / "orb.tum")
gt = read_ts(e / "mps_imu.tum")
overlap = max(0.0, min(max(orb), max(gt)) - max(min(orb), min(gt)))

gt_sorted = sorted(gt)
diffs = []
for t in orb:
    i = bisect.bisect_left(gt_sorted, t)
    cand = []
    if i < len(gt_sorted):
        cand.append(abs(gt_sorted[i] - t))
    if i > 0:
        cand.append(abs(gt_sorted[i - 1] - t))
    if cand:
        diffs.append(min(cand))

(e / "prepare_summary.txt").write_text(
    "\n".join([
        f"orb_range: {orb[0]:.9f} .. {orb[-1]:.9f}",
        f"mps_imu_range: {gt[0]:.9f} .. {gt[-1]:.9f}",
        f"timestamp_overlap_duration_sec: {overlap:.9f}",
        f"nearest_timestamp_median_diff_sec: {statistics.median(diffs):.9f}" if diffs else "nearest_timestamp_median_diff_sec: n/a",
        f"matches_under_0.01s: {sum(d <= 0.01 for d in diffs)}" if diffs else "matches_under_0.01s: 0",
    ]) + "\n"
)
print(f"Wrote {e / 'prepare_summary.txt'}")
PY

echo "Done. Log saved to ${LOG_FILE}"
