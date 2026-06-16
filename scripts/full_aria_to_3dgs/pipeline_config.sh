#!/usr/bin/env bash
set -euo pipefail

OPENMAVIS_ROOT="${OPENMAVIS_ROOT:-/home/donghwi/Desktop/OpenMAVIS_custom}"
GAUSSIAN_ROOT="${GAUSSIAN_ROOT:-/home/donghwi/Desktop/gaussian-splatting}"
ARIA_RAW_ROOT="${ARIA_RAW_ROOT:-/home/donghwi/Desktop/aria_data}"
BRIDGE_ROOT="${BRIDGE_ROOT:-/home/donghwi/Desktop/orb_gs_bridge}"

ARIA_ENV="${ARIA_ENV:-openmavis-aria}"
EVO_ENV="${EVO_ENV:-openmavis-evo}"
GS_ENV="${GS_ENV:-gaussian_splatting_cuda}"

CUDA_HOME_DEFAULT="${CUDA_HOME_DEFAULT:-/usr/local/cuda-12.8}"
TORCH_CUDA_ARCH_LIST_DEFAULT="${TORCH_CUDA_ARCH_LIST_DEFAULT:-8.6}"

FULL_PIPELINE_LOG_ROOT="${OPENMAVIS_ROOT}/logs/full_aria_to_3dgs"
EXPERIMENT_LOG_ROOT="${OPENMAVIS_ROOT}/logs/3dgs_experiments"
MANIFEST_ROOT="${OPENMAVIS_ROOT}/manifests"
GS_EXPERIMENT_OUTPUT_ROOT="${BRIDGE_ROOT}/3dgs_outputs"
GS_CLEAN_DATA_ROOT="${BRIDGE_ROOT}/3dgs_data_clean"
GS_RUN_ROOT="${BRIDGE_ROOT}/3dgs_runs"
ABLATION_LOG_ROOT="${OPENMAVIS_ROOT}/logs/3dgs_ablation"
ABLATION_REPORT_ROOT="${OPENMAVIS_ROOT}/reports/3dgs_ablation"
ABLATION_MANIFEST_ROOT="${OPENMAVIS_ROOT}/manifests/3dgs_ablation"

require_cmd() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "[ERROR] command not found: $1"
    exit 1
  }
}

require_file() {
  [[ -f "$1" ]] || {
    echo "[ERROR] missing file: $1"
    exit 1
  }
}

require_dir() {
  [[ -d "$1" ]] || {
    echo "[ERROR] missing directory: $1"
    exit 1
  }
}

conda_env_exists() {
  conda env list | awk '{print $1}' | grep -qx "$1"
}

find_single_vrs() {
  local root="$1"
  mapfile -t matches < <(find "$root" -maxdepth 2 -type f -name "*.vrs" | sort)
  if [[ ${#matches[@]} -eq 0 ]]; then
    echo "[ERROR] No VRS file found under $root" >&2
    return 1
  fi
  if [[ ${#matches[@]} -gt 1 ]]; then
    echo "[ERROR] Multiple VRS files found under $root:" >&2
    printf '  %s\n' "${matches[@]}" >&2
    return 1
  fi
  echo "${matches[0]}"
}

find_single_pathmatch() {
  local root="$1"
  local path_pattern="$2"
  mapfile -t matches < <(find "$root" -path "$path_pattern" -type f | sort)
  if [[ ${#matches[@]} -eq 0 ]]; then
    echo "[ERROR] No match for ${path_pattern} under ${root}" >&2
    return 1
  fi
  if [[ ${#matches[@]} -gt 1 ]]; then
    echo "[ERROR] Multiple matches for ${path_pattern} under ${root}:" >&2
    printf '  %s\n' "${matches[@]}" >&2
    return 1
  fi
  echo "${matches[0]}"
}

set_seq_paths() {
  local seq="$1"
  local suffix="${2:-}"

  SEQ="$seq"
  RAW_DIR="${ARIA_RAW_ROOT}/${SEQ}"
  DATASET_DIR="${OPENMAVIS_ROOT}/datasets/aria_${SEQ}_stereo_aria_fisheye"
  DEFAULT_RUN_NAME="aria_${SEQ}_stereo_aria_fisheye_inertial"
  EVAL_DIR="${OPENMAVIS_ROOT}/evaluation/aria_${SEQ}_stereo_aria_fisheye"
  ORB_EXPORT_DIR="${BRIDGE_ROOT}/runs/${SEQ}/orb_export"
  GS_DATA_DIR="${BRIDGE_ROOT}/3dgs_data/${SEQ}"
  REPROJ_DIR="${BRIDGE_ROOT}/runs/${SEQ}/reprojection"
  FULL_LOG_DIR="${FULL_PIPELINE_LOG_ROOT}/${SEQ}"
  EXPERIMENT_LOG_DIR="${EXPERIMENT_LOG_ROOT}/${SEQ}"
  mkdir -p "${FULL_LOG_DIR}" "${EXPERIMENT_LOG_DIR}"

  if [[ -n "${suffix}" ]]; then
    GS_OUTPUT_DIR="${BRIDGE_ROOT}/3dgs_output/${SEQ}_${suffix}"
  else
    GS_OUTPUT_DIR=""
  fi
}

ensure_safe_delete_path() {
  local target="$1"
  local parent="$2"
  case "$target" in
    "${parent}"/*) ;;
    *)
      echo "[ERROR] refusing to delete outside ${parent}: ${target}"
      exit 1
      ;;
  esac
}

status_row() {
  local name="$1"
  local status="$2"
  local detail="${3:-}"
  printf '%-28s %-8s %s\n' "$name" "$status" "$detail"
}
