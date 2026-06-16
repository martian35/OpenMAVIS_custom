#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/pipeline_config.sh"

usage() {
  echo "Usage: $0 SEQ [ITERATIONS] [SUFFIX] [--overwrite] [--source-path PATH] [--output-path PATH] [-- EXTRA_TRAIN_ARGS...]"
  exit 1
}

[[ $# -ge 1 ]] || usage

SEQ_ARG=""
ITERATIONS="3000"
SUFFIX="smoke"
OVERWRITE=0
SOURCE_PATH=""
OUTPUT_PATH=""
TRAIN_ARGS=()
PARSE_TRAIN_ARGS=0
POSITIONAL=()

while [[ $# -gt 0 ]]; do
  if [[ "${PARSE_TRAIN_ARGS}" -eq 1 ]]; then
    TRAIN_ARGS+=("$1")
    shift
    continue
  fi
  case "$1" in
    --)
      PARSE_TRAIN_ARGS=1
      ;;
    --overwrite)
      OVERWRITE=1
      ;;
    --source-path)
      shift
      [[ $# -gt 0 ]] || usage
      SOURCE_PATH="$1"
      ;;
    --output-path)
      shift
      [[ $# -gt 0 ]] || usage
      OUTPUT_PATH="$1"
      ;;
    -h|--help)
      usage
      ;;
    *)
      POSITIONAL+=("$1")
      ;;
  esac
  shift
done

SEQ_ARG="${POSITIONAL[0]:-}"
ITERATIONS="${POSITIONAL[1]:-3000}"
SUFFIX="${POSITIONAL[2]:-smoke}"
[[ -n "${SEQ_ARG}" ]] || usage

set_seq_paths "${SEQ_ARG}" "${SUFFIX}"
if [[ -n "${OUTPUT_PATH}" ]]; then
  GS_OUTPUT_DIR="${OUTPUT_PATH}"
fi
LOG_FILE="${FULL_LOG_DIR}/60_train_3dgs_${SUFFIX}.log"
exec > >(tee "${LOG_FILE}") 2>&1

require_file "${GAUSSIAN_ROOT}/train.py"

TRAIN_SOURCE="${SOURCE_PATH:-${GS_DATA_DIR}}"
require_dir "${TRAIN_SOURCE}/images"
require_file "${TRAIN_SOURCE}/sparse/0/cameras.txt"
require_file "${TRAIN_SOURCE}/sparse/0/images.txt"
require_file "${TRAIN_SOURCE}/sparse/0/points3D.txt"

if [[ -z "${SOURCE_PATH}" ]]; then
  require_file "${GAUSSIAN_ROOT}/scripts/run_openmavis_aria_3dgs_train.sh"
  args=("${SEQ}" "${ITERATIONS}" "${SUFFIX}")
  [[ "${OVERWRITE}" -eq 1 ]] && args+=(--overwrite)
  if [[ ${#TRAIN_ARGS[@]} -gt 0 ]]; then
    args+=(-- "${TRAIN_ARGS[@]}")
  fi
  echo "[INFO] delegating to ${GAUSSIAN_ROOT}/scripts/run_openmavis_aria_3dgs_train.sh"
  "${GAUSSIAN_ROOT}/scripts/run_openmavis_aria_3dgs_train.sh" "${args[@]}"
else
  require_cmd conda
  conda_env_exists "${GS_ENV}" || { echo "[ERROR] missing conda env: ${GS_ENV}"; exit 1; }
  require_file "${CUDA_HOME_DEFAULT}/bin/nvcc"
  require_dir "${GAUSSIAN_ROOT}/submodules/simple-knn/simple_knn"

  if [[ -e "${GS_OUTPUT_DIR}" ]]; then
    if [[ "${OVERWRITE}" -eq 1 ]]; then
      SAFE_PARENT=""
      case "${GS_OUTPUT_DIR}" in
        "${BRIDGE_ROOT}/3dgs_output"/*) SAFE_PARENT="${BRIDGE_ROOT}/3dgs_output" ;;&
        "${GS_EXPERIMENT_OUTPUT_ROOT}"/*) SAFE_PARENT="${GS_EXPERIMENT_OUTPUT_ROOT}" ;;&
        "${GS_RUN_ROOT}"/*) SAFE_PARENT="${GS_RUN_ROOT}" ;;&
      esac
      [[ -n "${SAFE_PARENT}" ]] || { echo "[ERROR] refusing to remove output outside allowed roots: ${GS_OUTPUT_DIR}"; exit 1; }
      ensure_safe_delete_path "${GS_OUTPUT_DIR}" "${SAFE_PARENT}"
      echo "[WARN] removing existing output: ${GS_OUTPUT_DIR}"
      rm -rf "${GS_OUTPUT_DIR}"
    else
      echo "[ERROR] output already exists: ${GS_OUTPUT_DIR}"
      echo "        rerun with --overwrite to remove it"
      exit 1
    fi
  fi

  CONDA_BASE="$(conda info --base)"
  CONDA_SH="${CONDA_BASE}/etc/profile.d/conda.sh"
  require_file "${CONDA_SH}"
  mkdir -p "${BRIDGE_ROOT}/logs/3dgs_train/${SEQ}"
  GS_LOG_DIR="${BRIDGE_ROOT}/logs/3dgs_train/${SEQ}"
  TS="$(date +%Y%m%d_%H%M%S)"
  GS_LOG_FILE="${GS_LOG_DIR}/train_${SUFFIX}_${TS}.log"
  GS_RAW_LOG_FILE="${GS_LOG_DIR}/train_${SUFFIX}_${TS}.raw.log"

  TRAIN_CMD=(
    python -u train.py
    -s "${TRAIN_SOURCE}"
    -m "${GS_OUTPUT_DIR}"
    --iterations "${ITERATIONS}"
    --eval
    --save_iterations "${ITERATIONS}"
    --test_iterations "${ITERATIONS}"
    --checkpoint_iterations "${ITERATIONS}"
  )
  if [[ ${#TRAIN_ARGS[@]} -gt 0 ]]; then
    TRAIN_CMD+=("${TRAIN_ARGS[@]}")
  fi
  printf -v TRAIN_CMD_ESCAPED '%q ' "${TRAIN_CMD[@]}"
  TRAIN_CMD_ESCAPED="${TRAIN_CMD_ESCAPED% }"

  echo "[INFO] direct train mode with custom source path"
  echo "[INFO] source path    : ${TRAIN_SOURCE}"
  echo "[INFO] output        : ${GS_OUTPUT_DIR}"
  echo "[INFO] clean log     : ${GS_LOG_FILE}"
  echo "[INFO] raw log       : ${GS_RAW_LOG_FILE}"

  if command -v script >/dev/null 2>&1; then
    bash -lc "
set -euo pipefail
source '${CONDA_SH}'
conda activate '${GS_ENV}'
cd '${GAUSSIAN_ROOT}'
export CUDA_HOME='${CUDA_HOME_DEFAULT}'
export PATH=\"\$CUDA_HOME/bin:\$PATH\"
export LD_LIBRARY_PATH=\"\$CUDA_HOME/lib64:\${LD_LIBRARY_PATH:-}\"
export TORCH_CUDA_ARCH_LIST='${TORCH_CUDA_ARCH_LIST_DEFAULT}'
export PYTHONPATH='${GAUSSIAN_ROOT}/submodules/simple-knn':\${PYTHONPATH:-}
script -q -f -c \"${TRAIN_CMD_ESCAPED}\" '${GS_RAW_LOG_FILE}'
"
    python3 - <<PY
from pathlib import Path
raw = Path(${GS_RAW_LOG_FILE@Q})
clean = Path(${GS_LOG_FILE@Q})
clean.write_text(raw.read_text(errors='replace').replace('\r', '\n'))
PY
  else
    bash -lc "
set -euo pipefail
source '${CONDA_SH}'
conda activate '${GS_ENV}'
cd '${GAUSSIAN_ROOT}'
export CUDA_HOME='${CUDA_HOME_DEFAULT}'
export PATH=\"\$CUDA_HOME/bin:\$PATH\"
export LD_LIBRARY_PATH=\"\$CUDA_HOME/lib64:\${LD_LIBRARY_PATH:-}\"
export TORCH_CUDA_ARCH_LIST='${TORCH_CUDA_ARCH_LIST_DEFAULT}'
export PYTHONPATH='${GAUSSIAN_ROOT}/submodules/simple-knn':\${PYTHONPATH:-}
${TRAIN_CMD_ESCAPED}
" 2>&1 | tee "${GS_LOG_FILE}"
    cp "${GS_LOG_FILE}" "${GS_RAW_LOG_FILE}"
  fi

  LOG_FILE="${GS_LOG_FILE}"
fi

if [[ -d "${GS_OUTPUT_DIR}/point_cloud" ]]; then
  latest_pc="$(find "${GS_OUTPUT_DIR}/point_cloud" -maxdepth 1 -type d -name 'iteration_*' | sort -V | tail -n 1 || true)"
else
  latest_pc=""
fi

echo
echo "3DGS output checks:"
echo "  output dir          : ${GS_OUTPUT_DIR}"
echo "  point_cloud exists  : $([[ -d "${GS_OUTPUT_DIR}/point_cloud" ]] && echo yes || echo no)"
echo "  latest iteration dir: ${latest_pc:-not found}"
echo "  cameras.json        : $([[ -f "${GS_OUTPUT_DIR}/cameras.json" ]] && echo yes || echo no)"
echo "  cfg_args            : $([[ -f "${GS_OUTPUT_DIR}/cfg_args" ]] && echo yes || echo no)"
echo "Log saved to ${LOG_FILE}"
grep -m 1 "Number of points at initialisation" "${LOG_FILE}" || true
grep -m 1 "Training complete" "${LOG_FILE}" || true
