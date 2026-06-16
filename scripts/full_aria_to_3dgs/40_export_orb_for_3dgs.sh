#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/pipeline_config.sh"

usage() {
  echo "Usage: $0 SEQ [--run-name NAME]"
  exit 1
}

[[ $# -ge 1 ]] || usage

SEQ_ARG=""
RUN_NAME_OVERRIDE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-name)
      shift
      [[ $# -gt 0 ]] || usage
      RUN_NAME_OVERRIDE="$1"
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
RUN_NAME="${RUN_NAME_OVERRIDE:-${DEFAULT_RUN_NAME}}"
LOG_FILE="${FULL_LOG_DIR}/40_export_orb_for_3dgs_${RUN_NAME}.log"
exec > >(tee "${LOG_FILE}") 2>&1

for path in \
  "${ORB_EXPORT_DIR}/keyframes.jsonl" \
  "${ORB_EXPORT_DIR}/map_points.jsonl" \
  "${ORB_EXPORT_DIR}/observations.jsonl" \
  "${ORB_EXPORT_DIR}/full_frames_raw_world.jsonl"
do
  require_file "${path}"
done

SUMMARY_FILE="${ORB_EXPORT_DIR}/export_summary.txt"

if [[ ! -f "${SUMMARY_FILE}" ]]; then
  python3 - <<PY
from pathlib import Path
import json

root = Path(${ORB_EXPORT_DIR@Q})

def load_jsonl(path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

kfs = load_jsonl(root / "keyframes.jsonl")
mps = load_jsonl(root / "map_points.jsonl")
obs = load_jsonl(root / "observations.jsonl")
full_frames = load_jsonl(root / "full_frames_raw_world.jsonl")
valid_full_frames = [row for row in full_frames if row.get("valid", False)]

(root / "export_summary.txt").write_text(
    "\\n".join([
        f"number of keyframes exported: {len(kfs)}",
        f"number of map points exported: {len(mps)}",
        f"number of observations exported: {len(obs)}",
        f"number of full frames exported: {len(valid_full_frames)}",
        "skipped bad keyframes: unknown",
        "skipped bad map points: bad points excluded at export time",
        "whether uv was exported: yes",
        "Tcw convention note: Tcw is world-to-camera pose from KeyFrame::GetPose()",
        "full frame convention note: full_frames_raw_world.jsonl uses the same raw ORB map world frame and does not apply SaveTrajectoryTUM() Two normalization",
        "files written: keyframes.jsonl, map_points.jsonl, observations.jsonl, full_frames_raw_world.jsonl",
    ]) + "\\n"
)
PY
fi

echo "ORB export files:"
ls -lah "${ORB_EXPORT_DIR}"
echo
cat "${SUMMARY_FILE}"
echo "Log saved to ${LOG_FILE}"
