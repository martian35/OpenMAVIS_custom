#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ARIA_ROOT="${ARIA_ROOT:-/home/donghwi/Desktop/aria_data}"
ENV_NAME="${OPENMAVIS_ARIA_ENV:-openmavis-aria}"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 SEQ"
  exit 1
fi

SEQ="$1"
RAW_DIR="${ARIA_ROOT}/${SEQ}"
LOG_DIR="${REPO_ROOT}/logs/aria_pipeline/${SEQ}"
RESULT_DIR="${REPO_ROOT}/results/aria_pipeline/${SEQ}"
OPENMAVIS_DIR="${RESULT_DIR}/openmavis"
EVO_DIR="${RESULT_DIR}/evo"
mkdir -p "${LOG_DIR}" "${EVO_DIR}"
LOG_FILE="${LOG_DIR}/prepare_evo.log"

exec > >(tee "${LOG_FILE}") 2>&1

find_single_file() {
  local root="$1"
  local pattern="$2"
  mapfile -t matches < <(find "$root" -path "$pattern" -type f | sort)
  if [[ ${#matches[@]} -eq 0 ]]; then
    echo "[ERROR] No match for pattern ${pattern} under ${root}"
    exit 1
  fi
  if [[ ${#matches[@]} -gt 1 ]]; then
    echo "[ERROR] Multiple matches for pattern ${pattern} under ${root}:"
    printf '  %s\n' "${matches[@]}"
    exit 1
  fi
  echo "${matches[0]}"
}

require_file() {
  if [[ ! -e "$1" ]]; then
    echo "[ERROR] Missing required path: $1"
    exit 1
  fi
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

normalize_kf_tum() {
  local src="$1"
  local dst="$2"
  python3 - "$src" "$dst" <<'PY'
from pathlib import Path
import sys

src = Path(sys.argv[1])
dst = Path(sys.argv[2])

ts = []
rows = []
with src.open() as f:
    for raw in f:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 8:
            raise SystemExit(f"Unexpected trajectory format in {src}: {line}")
        rows.append(parts)
        ts.append(float(parts[0]))

if not rows:
    raise SystemExit(f"No trajectory rows found in {src}")

scale = 1.0
if max(ts) > 1e12:
    scale = 1e-9

dst.write_text(
    "# timestamp tx ty tz qx qy qz qw\n"
    + "\n".join(" ".join([f"{float(parts[0]) * scale:.9f}"] + parts[1:]) for parts in rows)
    + "\n"
)
PY
}

ORB_TRAJ="${OPENMAVIS_DIR}/f_aria_${SEQ}.txt"
KF_TRAJ="${OPENMAVIS_DIR}/kf_aria_${SEQ}.txt"
[[ -f "${ORB_TRAJ}" ]] || ORB_TRAJ="${REPO_ROOT}/f_aria_${SEQ}.txt"
[[ -f "${KF_TRAJ}" ]] || KF_TRAJ="${REPO_ROOT}/kf_aria_${SEQ}.txt"

require_file "${ORB_TRAJ}"
require_conda_env

MPS_CSV="$(find_single_file "${RAW_DIR}" "*/slam/closed_loop_trajectory.csv")"
CALIB_JSONL="$(find_single_file "${RAW_DIR}" "*/slam/online_calibration.jsonl")"

echo "Sequence        : ${SEQ}"
echo "RAW_DIR         : ${RAW_DIR}"
echo "ORB_TRAJ        : ${ORB_TRAJ}"
echo "KF_TRAJ         : ${KF_TRAJ:-missing}"
echo "MPS_CSV         : ${MPS_CSV}"
echo "CALIB_JSONL     : ${CALIB_JSONL}"
echo "EVO_DIR         : ${EVO_DIR}"
echo "Tool            : tools/aria_evo_prepare.py"
echo

conda run -n "${ENV_NAME}" python "${REPO_ROOT}/tools/aria_evo_prepare.py" \
  --orb "${ORB_TRAJ}" \
  --mps "${MPS_CSV}" \
  --calib "${CALIB_JSONL}" \
  --imu-label imu-right \
  --out "${EVO_DIR}"

require_file "${EVO_DIR}/orb.tum"
require_file "${EVO_DIR}/mps_imu.tum"
cp -f "${EVO_DIR}/orb.tum" "${EVO_DIR}/estimated_f.tum"
cp -f "${EVO_DIR}/mps_imu.tum" "${EVO_DIR}/groundtruth_mps.tum"

if [[ -f "${KF_TRAJ}" ]]; then
  echo "[INFO] Normalizing keyframe trajectory into estimated_kf.tum"
  normalize_kf_tum "${KF_TRAJ}" "${EVO_DIR}/estimated_kf.tum"
else
  echo "[WARN] No keyframe trajectory found. KF evaluation will be skipped."
fi

python3 - "${SEQ}" "${ORB_TRAJ}" "${KF_TRAJ}" "${MPS_CSV}" "${CALIB_JSONL}" "${EVO_DIR}" <<'PY'
from pathlib import Path
import bisect
import statistics
import sys

seq = sys.argv[1]
orb_input = Path(sys.argv[2])
kf_input = Path(sys.argv[3])
mps_input = Path(sys.argv[4])
calib_input = Path(sys.argv[5])
evo_dir = Path(sys.argv[6])

def read_ts(path: Path):
    ts = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        ts.append(float(line.split()[0]))
    return ts

def nearest_diffs(reference, query):
    if not reference or not query:
        return []
    ref = sorted(reference)
    diffs = []
    for t in query:
        i = bisect.bisect_left(ref, t)
        cand = []
        if i < len(ref):
            cand.append(abs(ref[i] - t))
        if i > 0:
            cand.append(abs(ref[i - 1] - t))
        if cand:
            diffs.append(min(cand))
    return diffs

orb_ts = read_ts(evo_dir / "orb.tum")
gt_ts = read_ts(evo_dir / "mps_imu.tum")
est_f_ts = read_ts(evo_dir / "estimated_f.tum")
est_kf_path = evo_dir / "estimated_kf.tum"
est_kf_ts = read_ts(est_kf_path) if est_kf_path.exists() else []

overlap_start = max(min(est_f_ts), min(gt_ts))
overlap_end = min(max(est_f_ts), max(gt_ts))
diffs_f = nearest_diffs(gt_ts, est_f_ts)
diffs_kf = nearest_diffs(gt_ts, est_kf_ts)

summary_lines = [
    f"selected_tool: tools/aria_evo_prepare.py",
    f"orb_input_path: {orb_input}",
    f"mps_input_path: {mps_input}",
    f"calib_input_path: {calib_input}",
    f"imu_label: imu-right",
    f"orb_tum_range: {min(orb_ts):.9f} .. {max(orb_ts):.9f}",
    f"mps_imu_tum_range: {min(gt_ts):.9f} .. {max(gt_ts):.9f}",
    f"estimated_f_range: {min(est_f_ts):.9f} .. {max(est_f_ts):.9f}",
]
if est_kf_ts:
    summary_lines.append(f"estimated_kf_range: {min(est_kf_ts):.9f} .. {max(est_kf_ts):.9f}")
else:
    summary_lines.append("estimated_kf_range: missing")
summary_lines.extend([
    f"timestamp_overlap_range: {overlap_start:.9f} .. {overlap_end:.9f}",
    f"timestamp_overlap_duration_sec: {max(0.0, overlap_end - overlap_start):.9f}",
    f"estimated_f_vs_gt_nearest_median_diff_sec: {statistics.median(diffs_f):.9f}" if diffs_f else "estimated_f_vs_gt_nearest_median_diff_sec: n/a",
    f"estimated_f_matches_under_0.01s: {sum(d <= 0.01 for d in diffs_f)}" if diffs_f else "estimated_f_matches_under_0.01s: 0",
    f"estimated_kf_vs_gt_nearest_median_diff_sec: {statistics.median(diffs_kf):.9f}" if diffs_kf else "estimated_kf_vs_gt_nearest_median_diff_sec: n/a",
    f"estimated_kf_matches_under_0.01s: {sum(d <= 0.01 for d in diffs_kf)}" if diffs_kf else "estimated_kf_matches_under_0.01s: 0",
])
(evo_dir / "conversion_summary.txt").write_text("\n".join(summary_lines) + "\n")
PY

echo "Done. Log saved to ${LOG_FILE}"
