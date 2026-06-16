#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
  local code="${1:-1}"
  echo "Usage: $0 SEQ [--iterations N] [--dry-run|--execute] [--overwrite]"
  exit "${code}"
}

[[ $# -ge 1 ]] || usage 1

SEQ=""
ITERATIONS="3000"
DRY_RUN=1
EXECUTE=0
OVERWRITE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --iterations)
      shift; [[ $# -gt 0 ]] || usage 1; ITERATIONS="$1" ;;
    --dry-run)
      DRY_RUN=1; EXECUTE=0 ;;
    --execute)
      DRY_RUN=0; EXECUTE=1 ;;
    --overwrite)
      OVERWRITE=1 ;;
    -h|--help)
      usage 0 ;;
    *)
      if [[ -z "${SEQ}" ]]; then
        SEQ="$1"
      else
        usage 1
      fi ;;
  esac
  shift
done

COMMON_ARGS=("${SEQ}" "--iterations" "${ITERATIONS}")
[[ "${OVERWRITE}" -eq 1 ]] && COMMON_ARGS+=("--overwrite")
if [[ "${EXECUTE}" -eq 1 ]]; then
  COMMON_ARGS+=("--execute")
else
  COMMON_ARGS+=("--dry-run")
fi

run_one() {
  local mode="$1"
  local stride="$2"
  local tol="$3"
  local variant="$4"
  echo "== ${variant} =="
  "${SCRIPT_DIR}/run_aria_3dgs_experiment.sh" \
    "${COMMON_ARGS[@]}" \
    --train_image_mode "${mode}" \
    --train_image_stride "${stride}" \
    --pose_match_tolerance_ms "${tol}" \
    --variant "${variant}"
  echo
}

run_one keyframe 1 20 keyframe_rawworldfix
run_one all 5 20 all_stride5_tol20_rawworldfix
run_one all 1 20 all_tol20_rawworldfix
