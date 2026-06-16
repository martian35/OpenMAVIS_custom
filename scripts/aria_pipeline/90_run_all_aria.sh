#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 SEQ [--skip-convert] [--skip-run] [--skip-prepare-evo] [--skip-eval] [--skip-report] [--overwrite-convert]"
  exit 1
fi

SEQ=""
SKIP_CONVERT=0
SKIP_RUN=0
SKIP_PREP=0
SKIP_EVAL=0
SKIP_REPORT=0
OVERWRITE_CONVERT=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-convert) SKIP_CONVERT=1 ;;
    --skip-run) SKIP_RUN=1 ;;
    --skip-prepare-evo) SKIP_PREP=1 ;;
    --skip-eval) SKIP_EVAL=1 ;;
    --skip-report) SKIP_REPORT=1 ;;
    --overwrite-convert) OVERWRITE_CONVERT=1 ;;
    -h|--help)
      echo "Usage: $0 SEQ [--skip-convert] [--skip-run] [--skip-prepare-evo] [--skip-eval] [--skip-report] [--overwrite-convert]"
      exit 0
      ;;
    *)
      if [[ -z "${SEQ}" ]]; then
        SEQ="$1"
      else
        echo "Unexpected argument: $1"
        exit 1
      fi
      ;;
  esac
  shift
done

"${SCRIPT_DIR}/00_check_aria_inputs.sh" "${SEQ}"

if [[ ${SKIP_CONVERT} -eq 0 ]]; then
  if [[ ${OVERWRITE_CONVERT} -eq 1 ]]; then
    "${SCRIPT_DIR}/10_convert_aria_fisheye.sh" "${SEQ}" --overwrite
  else
    "${SCRIPT_DIR}/10_convert_aria_fisheye.sh" "${SEQ}" --skip-existing
  fi
fi

if [[ ${SKIP_RUN} -eq 0 ]]; then
  "${SCRIPT_DIR}/20_run_openmavis_aria.sh" "${SEQ}"
fi

if [[ ${SKIP_PREP} -eq 0 ]]; then
  "${SCRIPT_DIR}/30_prepare_evo_aria.sh" "${SEQ}"
fi

if [[ ${SKIP_EVAL} -eq 0 ]]; then
  "${SCRIPT_DIR}/40_eval_aria_evo.sh" "${SEQ}"
fi

if [[ ${SKIP_REPORT} -eq 0 ]]; then
  "${SCRIPT_DIR}/50_make_evo_report.sh" "${SEQ}"
fi
