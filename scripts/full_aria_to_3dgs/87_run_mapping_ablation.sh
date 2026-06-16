#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/pipeline_config.sh"

usage() {
  local code="${1:-1}"
  echo "Usage: $0 --seq SEQ [--alias NAME] [--config PATH] [--iterations N] [--only EXP1,EXP2] [--include-full] [--dry-run] [--execute] [--overwrite]"
  exit "${code}"
}

SEQ=""
ALIAS=""
CONFIG=""
ITER_OVERRIDE=""
ONLY=""
DRY_RUN=1
EXECUTE=0
OVERWRITE=0
INCLUDE_FULL=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --seq) shift; [[ $# -gt 0 ]] || usage 1; SEQ="$1" ;;
    --alias) shift; [[ $# -gt 0 ]] || usage 1; ALIAS="$1" ;;
    --config) shift; [[ $# -gt 0 ]] || usage 1; CONFIG="$1" ;;
    --iterations) shift; [[ $# -gt 0 ]] || usage 1; ITER_OVERRIDE="$1" ;;
    --only) shift; [[ $# -gt 0 ]] || usage 1; ONLY="$1" ;;
    --include-full) INCLUDE_FULL=1 ;;
    --dry-run) DRY_RUN=1; EXECUTE=0 ;;
    --execute) EXECUTE=1; DRY_RUN=0 ;;
    --overwrite) OVERWRITE=1 ;;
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
mkdir -p "${ABLATION_LOG_ROOT}/${ALIAS}" "${ABLATION_MANIFEST_ROOT}" "${GS_RUN_ROOT}"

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

run_exp() {
  local exp_idx="$1"
  local total_exps="$2"
  local exp_name="$3"
  local dataset_alias="$4"
  local iterations="$5"
  local extra_args="$6"
  local description="$7"

  [[ "${extra_args}" == "-" ]] && extra_args=""
  local dataset_path="${GS_CLEAN_DATA_ROOT}/${dataset_alias}"
  local out_path="${GS_RUN_ROOT}/${ALIAS}_${exp_name}"
  local log_path="${ABLATION_LOG_ROOT}/${ALIAS}/${exp_name}.log"
  local manifest_path="${ABLATION_MANIFEST_ROOT}/${ALIAS}_${exp_name}.json"
  local final_iters="${ITER_OVERRIDE:-${iterations}}"
  local dataset_status="missing"
  if [[ -d "${dataset_path}" ]]; then
    dataset_status="present"
  fi

  local -a cmd=("${OPENMAVIS_ROOT}/scripts/full_aria_to_3dgs/60_train_3dgs.sh" "${SEQ}" "${final_iters}" "${exp_name}" --source-path "${dataset_path}" --output-path "${out_path}")
  [[ "${OVERWRITE}" -eq 1 ]] && cmd+=(--overwrite)
  if [[ -n "${extra_args}" ]]; then
    read -r -a extra_arr <<< "${extra_args}"
    cmd+=(-- "${extra_arr[@]}")
  fi

  python3 - <<PY
import json
from pathlib import Path
manifest = {
  "seq": ${SEQ@Q},
  "alias": ${ALIAS@Q},
  "exp_name": ${exp_name@Q},
  "dataset_alias": ${dataset_alias@Q},
  "dataset_path": ${dataset_path@Q},
  "output_path": ${out_path@Q},
  "iterations": int(${final_iters@Q}),
  "extra_train_args": ${extra_args@Q},
  "description": ${description@Q},
  "dry_run": ${DRY_RUN},
}
Path(${manifest_path@Q}).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
PY

  printf '[EXP %s/%s %s] ' "${exp_idx}" "${total_exps}" "${exp_name}"
  printf '%q ' "${cmd[@]}"
  printf '\n'
  echo "  dataset : ${dataset_path} (${dataset_status})"
  echo "  output  : ${out_path}"
  echo "  log     : ${log_path}"
  echo "  manifest: ${manifest_path}"

  if [[ "${EXECUTE}" -eq 1 ]]; then
    require_dir "${dataset_path}"
    if [[ -e "${out_path}" && "${OVERWRITE}" -ne 1 ]]; then
      echo "[ERROR] output exists: ${out_path} (rerun with --overwrite)"
      exit 1
    fi
    "${cmd[@]}" </dev/null 2>&1 | tee "${log_path}"
  fi
}

for idx in "${!EXP_ROWS[@]}"; do
  IFS=$'\t' read -r exp_name dataset_alias iterations extra_train_args description <<< "${EXP_ROWS[idx]}"
  run_exp "$((idx + 1))" "${TOTAL_EXPS}" "${exp_name}" "${dataset_alias}" "${iterations}" "${extra_train_args}" "${description}"
done
