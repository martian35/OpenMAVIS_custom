#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
  echo "Usage: $0 SEQ [--skip-convert] [--skip-run] [--skip-prepare] [--skip-report] [--overwrite-convert] [--no-viewer]"
  exit 1
}

[[ $# -ge 1 ]] || usage

SEQ=""
SKIP_CONVERT=0
SKIP_RUN=0
SKIP_PREPARE=0
SKIP_REPORT=0
OVERWRITE_CONVERT=0
NO_VIEWER=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-convert) SKIP_CONVERT=1 ;;
    --skip-run) SKIP_RUN=1 ;;
    --skip-prepare) SKIP_PREPARE=1 ;;
    --skip-report) SKIP_REPORT=1 ;;
    --overwrite-convert) OVERWRITE_CONVERT=1 ;;
    --no-viewer) NO_VIEWER=1 ;;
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

"${SCRIPT_DIR}/00_check.sh" "${SEQ}"

if [[ ${SKIP_CONVERT} -eq 0 ]]; then
  if [[ ${OVERWRITE_CONVERT} -eq 1 ]]; then
    "${SCRIPT_DIR}/10_convert.sh" "${SEQ}" --overwrite
  else
    "${SCRIPT_DIR}/10_convert.sh" "${SEQ}" --skip-existing
  fi
fi

if [[ ${SKIP_RUN} -eq 0 ]]; then
  if [[ ${NO_VIEWER} -eq 1 ]]; then
    "${SCRIPT_DIR}/20_run_slam.sh" "${SEQ}" --no-viewer
  else
    "${SCRIPT_DIR}/20_run_slam.sh" "${SEQ}"
  fi
fi

if [[ ${SKIP_PREPARE} -eq 0 ]]; then
  "${SCRIPT_DIR}/30_prepare_evo.sh" "${SEQ}"
fi

if [[ ${SKIP_REPORT} -eq 0 ]]; then
  "${SCRIPT_DIR}/40_make_report.sh" "${SEQ}"
fi
