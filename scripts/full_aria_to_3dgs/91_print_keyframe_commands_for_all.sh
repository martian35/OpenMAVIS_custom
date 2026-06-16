#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/pipeline_config.sh"

require_dir "${ARIA_RAW_ROOT}"

for raw in "${ARIA_RAW_ROOT}"/*; do
  [[ -d "${raw}" ]] || continue
  seq="$(basename "${raw}")"
  if ! find_single_vrs "${raw}" >/dev/null 2>&1; then
    continue
  fi
  echo "################################################################################"
  echo "# ${seq}"
  echo "################################################################################"
  "${SCRIPT_DIR}/90_print_keyframe_commands_for_sequence.sh" "${seq}"
  echo
done
