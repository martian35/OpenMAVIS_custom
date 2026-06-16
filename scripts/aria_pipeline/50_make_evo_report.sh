#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 SEQ"
  exit 1
fi

SEQ="$1"
LOG_DIR="${REPO_ROOT}/logs/aria_pipeline/${SEQ}"
RESULT_DIR="${REPO_ROOT}/results/aria_pipeline/${SEQ}"
mkdir -p "${LOG_DIR}" "${RESULT_DIR}/report"
LOG_FILE="${LOG_DIR}/make_report.log"
exec > >(tee "${LOG_FILE}") 2>&1

python3 "${SCRIPT_DIR}/make_evo_report.py" \
  --seq "${SEQ}" \
  --repo-root "${REPO_ROOT}" \
  --result-dir "${RESULT_DIR}"

echo "Done. Log saved to ${LOG_FILE}"
