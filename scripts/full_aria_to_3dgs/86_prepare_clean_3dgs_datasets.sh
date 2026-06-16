#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/pipeline_config.sh"

usage() {
  local code="${1:-1}"
  echo "Usage: $0 SEQ [--alias NAME] [--source-variant-s5 NAME] [--source-variant-full NAME] [--source-variant-key NAME] [--dry-run] [--overwrite]"
  exit "${code}"
}

[[ $# -ge 1 ]] || usage 1
SEQ_ARG=""
ALIAS=""
SOURCE_VARIANT_S5="all_stride5_tol20_rawworldfix_test"
SOURCE_VARIANT_FULL="all_tol20_rawworldfix_test"
SOURCE_VARIANT_KEY="keyframe_rawworldfix_test"
DRY_RUN=0
OVERWRITE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --alias) shift; [[ $# -gt 0 ]] || usage 1; ALIAS="$1" ;;
    --source-variant-s5) shift; [[ $# -gt 0 ]] || usage 1; SOURCE_VARIANT_S5="$1" ;;
    --source-variant-full) shift; [[ $# -gt 0 ]] || usage 1; SOURCE_VARIANT_FULL="$1" ;;
    --source-variant-key) shift; [[ $# -gt 0 ]] || usage 1; SOURCE_VARIANT_KEY="$1" ;;
    --dry-run) DRY_RUN=1 ;;
    --overwrite) OVERWRITE=1 ;;
    -h|--help) usage 0 ;;
    *) if [[ -z "${SEQ_ARG}" ]]; then SEQ_ARG="$1"; else usage 1; fi ;;
  esac
  shift
done

set_seq_paths "${SEQ_ARG}"
ALIAS="${ALIAS:-${SEQ%%_*}}"
mkdir -p "${GS_CLEAN_DATA_ROOT}" "${ABLATION_LOG_ROOT}/${ALIAS}"
LOG_FILE="${ABLATION_LOG_ROOT}/${ALIAS}/prepare_clean_datasets.log"
exec > >(tee "${LOG_FILE}") 2>&1

S5_SRC="${BRIDGE_ROOT}/3dgs_data/${SEQ}_${SOURCE_VARIANT_S5}"
FULL_SRC="${BRIDGE_ROOT}/3dgs_data/${SEQ}_${SOURCE_VARIANT_FULL}"
KEY_SRC="${BRIDGE_ROOT}/3dgs_data/${SEQ}_${SOURCE_VARIANT_KEY}"

S5_DST="${GS_CLEAN_DATA_ROOT}/${ALIAS}_s5"
FULL_DST="${GS_CLEAN_DATA_ROOT}/${ALIAS}_full"
KEY_DST="${GS_CLEAN_DATA_ROOT}/${ALIAS}_key"

create_link() {
  local src="$1"
  local dst="$2"
  if [[ ! -e "${src}" ]]; then
    echo "[WARN] source missing: ${src}"
    return 1
  fi
  if [[ -L "${dst}" || -e "${dst}" ]]; then
    if [[ "${OVERWRITE}" -eq 1 ]]; then
      ensure_safe_delete_path "${dst}" "${GS_CLEAN_DATA_ROOT}"
      echo "[WARN] removing existing alias: ${dst}"
      rm -rf "${dst}"
    else
      echo "[INFO] alias exists, keeping: ${dst}"
      return 0
    fi
  fi
  echo "[LINK] ${dst} -> ${src}"
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    ln -s "${src}" "${dst}"
  fi
}

ensure_full_dataset() {
  if [[ -e "${FULL_SRC}" ]]; then
    echo "[OK] full dataset exists: ${FULL_SRC}"
    return 0
  fi
  echo "[WARN] missing full rawworldfix dataset: ${FULL_SRC}"
  echo "       will build via 50_build_rgb_3dgs_dataset.sh in all-mode"
  local cmd=("${OPENMAVIS_ROOT}/scripts/full_aria_to_3dgs/50_build_rgb_3dgs_dataset.sh" "${SEQ}" --train_image_mode all --pose_match_tolerance_ms 20 --variant "${SOURCE_VARIANT_FULL}")
  printf '[PLAN] '; printf '%q ' "${cmd[@]}"; printf '\n'
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    "${cmd[@]}"
  fi
}

ensure_full_dataset
create_link "${S5_SRC}" "${S5_DST}" || true
create_link "${FULL_SRC}" "${FULL_DST}" || true
create_link "${KEY_SRC}" "${KEY_DST}" || true

echo
echo "Consistency verification:"
for item in "${S5_DST}" "${FULL_DST}" "${KEY_DST}"; do
  if [[ -e "${item}" ]]; then
    cmd=("${OPENMAVIS_ROOT}/scripts/full_aria_to_3dgs/check_3dgs_pipeline_consistency.sh" "${SEQ}" --dataset-path "${item}")
    printf '[CHECK] '; printf '%q ' "${cmd[@]}"; printf '\n'
    if [[ "${DRY_RUN}" -eq 0 ]]; then
      "${cmd[@]}"
    fi
  fi
done

echo "Log saved to ${LOG_FILE}"
