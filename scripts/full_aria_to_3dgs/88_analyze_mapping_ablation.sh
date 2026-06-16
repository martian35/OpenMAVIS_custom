#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/pipeline_config.sh"

usage() {
  local code="${1:-1}"
  echo "Usage: $0 --seq SEQ [--alias NAME] [--config PATH] [--only EXP1,EXP2] [--include-full] [--dry-run] [--execute]"
  exit "${code}"
}

SEQ=""
ALIAS=""
CONFIG=""
ONLY=""
INCLUDE_FULL=0
DRY_RUN=1
EXECUTE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --seq) shift; [[ $# -gt 0 ]] || usage 1; SEQ="$1" ;;
    --alias) shift; [[ $# -gt 0 ]] || usage 1; ALIAS="$1" ;;
    --config) shift; [[ $# -gt 0 ]] || usage 1; CONFIG="$1" ;;
    --only) shift; [[ $# -gt 0 ]] || usage 1; ONLY="$1" ;;
    --include-full) INCLUDE_FULL=1 ;;
    --dry-run) DRY_RUN=1; EXECUTE=0 ;;
    --execute) EXECUTE=1; DRY_RUN=0 ;;
    -h|--help) usage 0 ;;
    *) usage 1 ;;
  esac
  shift
done

[[ -n "${SEQ}" ]] || usage 1
set_seq_paths "${SEQ}"
ALIAS="${ALIAS:-${SEQ%%_*}}"
CONFIG="${CONFIG:-${SCRIPT_DIR}/ablation_configs/${ALIAS}_mapping_ablation.tsv}"
require_file "${CONFIG}"
mkdir -p "${ABLATION_REPORT_ROOT}/${ALIAS}"

if [[ -n "${ONLY}" ]]; then
  IFS=',' read -r -a ONLY_LIST <<< "${ONLY}"
else
  ONLY_LIST=()
fi

want_exp() {
  local exp="$1"
  if [[ ${#ONLY_LIST[@]} -gt 0 ]]; then
    local item
    for item in "${ONLY_LIST[@]}"; do
      [[ "${item}" == "${exp}" ]] && return 0
    done
    return 1
  fi
  if [[ "${exp}" == "base_full" && "${INCLUDE_FULL}" -ne 1 ]]; then
    return 1
  fi
  return 0
}

EXP_ROWS=()
while IFS=$'\t' read -r exp_name dataset_alias iterations extra_train_args description; do
  [[ -n "${exp_name}" ]] || continue
  [[ "${exp_name}" == "exp_name" ]] && continue
  [[ "${exp_name:0:1}" == "#" ]] && continue
  want_exp "${exp_name}" || continue
  EXP_ROWS+=("${exp_name}"$'\t'"${dataset_alias}"$'\t'"${iterations}"$'\t'"${extra_train_args}"$'\t'"${description}")
done < "${CONFIG}"

TOTAL_EXPS=${#EXP_ROWS[@]}
(( TOTAL_EXPS > 0 )) || { echo "[ERROR] no experiments selected from ${CONFIG}"; exit 1; }

summarize_report() {
  local report_json="$1"
  python3 - <<PY
import json
from pathlib import Path
p = Path(${report_json@Q})
obj = json.loads(p.read_text())
count = obj.get('gaussian_count', 'NA')
low = obj.get('low_opacity_count', 'NA')
large = obj.get('large_scale_count', 'NA')
nearest = obj.get('nearest_initial_point_distance', {})
median = nearest.get('stats', {}).get('median', 'NA') if isinstance(nearest, dict) else 'NA'
print(f"gaussians={count} low_opacity={low} large_scale={large} nearest_orb_median={median}")
PY
}

for idx in "${!EXP_ROWS[@]}"; do
  IFS=$'\t' read -r exp_name dataset_alias iterations extra_train_args description <<< "${EXP_ROWS[idx]}"
  dataset_path="${GS_CLEAN_DATA_ROOT}/${dataset_alias}"
  model_path="${GS_RUN_ROOT}/${ALIAS}_${exp_name}"
  report_dir="${ABLATION_REPORT_ROOT}/${ALIAS}/${exp_name}"
  cmd=("${OPENMAVIS_ROOT}/scripts/full_aria_to_3dgs/80_analyze_3dgs_floaters.sh" "${SEQ}" --model-dir "${model_path}" --source-dir "${dataset_path}" --output-dir "${report_dir}")
  printf '[ANALYZE %s/%s %s] ' "$((idx + 1))" "${TOTAL_EXPS}" "${exp_name}"
  printf '%q ' "${cmd[@]}"
  printf '\n'
  if [[ "${EXECUTE}" -eq 1 ]]; then
    require_dir "${model_path}"
    require_dir "${dataset_path}"
    "${cmd[@]}" </dev/null
    report_json="${report_dir}/floater_report.json"
    if [[ -f "${report_json}" ]]; then
      printf '  summary: '
      summarize_report "${report_json}"
    fi
  fi
done
