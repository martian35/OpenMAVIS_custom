#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 SEQ [ITERATIONS] [OUTPUT_SUFFIX] [--overwrite] [--progress|--no-progress] [-- train.py extra args]"
  exit 1
fi

SEQ=""
ITERATIONS="30000"
OUTPUT_SUFFIX=""
OVERWRITE=0
PROGRESS=1
POSITIONAL=()
TRAIN_ARGS=()
PARSE_TRAIN_ARGS=0

for arg in "$@"; do
  if [[ "${PARSE_TRAIN_ARGS}" -eq 1 ]]; then
    TRAIN_ARGS+=("$arg")
    continue
  fi
  case "$arg" in
    --)
      PARSE_TRAIN_ARGS=1
      ;;
    --overwrite)
      OVERWRITE=1
      ;;
    --progress)
      PROGRESS=1
      ;;
    --no-progress)
      PROGRESS=0
      ;;
    *)
      POSITIONAL+=("$arg")
      ;;
  esac
done

SEQ="${POSITIONAL[0]:-}"
ITERATIONS="${POSITIONAL[1]:-30000}"
OUTPUT_SUFFIX="${POSITIONAL[2]:-iter${ITERATIONS}}"

GAUSSIAN_REPO="/home/donghwi/Desktop/gaussian-splatting"
BRIDGE_ROOT="/home/donghwi/Desktop/orb_gs_bridge"
ENV_NAME="gaussian_splatting_cuda"
CUDA_HOME_DEFAULT="/usr/local/cuda-12.8"
SIMPLE_KNN_PATH="${GAUSSIAN_REPO}/submodules/simple-knn/simple_knn"
GS_DATA="${BRIDGE_ROOT}/3dgs_data/${SEQ}"
OUT="${BRIDGE_ROOT}/3dgs_output/${SEQ}_${OUTPUT_SUFFIX}"
LOG_DIR="${BRIDGE_ROOT}/logs/3dgs_train/${SEQ}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="${LOG_DIR}/train_${OUTPUT_SUFFIX}_${TIMESTAMP}.log"
RAW_LOG_FILE="${LOG_DIR}/train_${OUTPUT_SUFFIX}_${TIMESTAMP}.raw.log"

SAVE_ITERATIONS=("${ITERATIONS}")
TEST_ITERATIONS=("${ITERATIONS}")
CHECKPOINT_ITERATIONS=("${ITERATIONS}")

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

ensure_safe_output_path() {
  local out="$1"
  local parent="${BRIDGE_ROOT}/3dgs_output"
  case "$out" in
    "${parent}"/*) ;;
    *)
      echo "[ERROR] refusing to touch output outside ${parent}: ${out}"
      exit 1
      ;;
  esac
}

require_cmd conda
require_cmd python
conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}" || {
  echo "[ERROR] conda env not found: ${ENV_NAME}"
  exit 1
}

require_file "${GAUSSIAN_REPO}/train.py"
require_dir "${GS_DATA}/images"
require_file "${GS_DATA}/sparse/0/cameras.txt"
require_file "${GS_DATA}/sparse/0/images.txt"
require_file "${GS_DATA}/sparse/0/points3D.txt"
require_file "${CUDA_HOME_DEFAULT}/bin/nvcc"
require_dir "${SIMPLE_KNN_PATH}"

ensure_safe_output_path "${OUT}"
mkdir -p "${LOG_DIR}"

if [[ -e "${OUT}" ]]; then
  if [[ "${OVERWRITE}" -eq 1 ]]; then
    echo "[WARN] removing existing output: ${OUT}"
    rm -rf "${OUT}"
  else
    echo "[ERROR] output already exists: ${OUT}"
    echo "        rerun with --overwrite to remove it"
    exit 1
  fi
fi

CONDA_BASE="$(conda info --base)"
CONDA_SH="${CONDA_BASE}/etc/profile.d/conda.sh"
require_file "${CONDA_SH}"

SAVE_ARGS=()
for v in "${SAVE_ITERATIONS[@]}"; do
  SAVE_ARGS+=("$v")
done
TEST_ARGS=()
for v in "${TEST_ITERATIONS[@]}"; do
  TEST_ARGS+=("$v")
done
CHECKPOINT_ARGS=()
for v in "${CHECKPOINT_ITERATIONS[@]}"; do
  CHECKPOINT_ARGS+=("$v")
done

TRAIN_CMD=(
  python -u train.py
  -s "${GS_DATA}"
  -m "${OUT}"
  --iterations "${ITERATIONS}"
  --eval
  --save_iterations "${SAVE_ARGS[@]}"
  --test_iterations "${TEST_ARGS[@]}"
  --checkpoint_iterations "${CHECKPOINT_ARGS[@]}"
)
if [[ "${#TRAIN_ARGS[@]}" -gt 0 ]]; then
  TRAIN_CMD+=("${TRAIN_ARGS[@]}")
fi

echo "[INFO] sequence       : ${SEQ}"
echo "[INFO] iterations     : ${ITERATIONS}"
echo "[INFO] output suffix  : ${OUTPUT_SUFFIX}"
echo "[INFO] dataset        : ${GS_DATA}"
echo "[INFO] output         : ${OUT}"
echo "[INFO] progress mode  : $([[ "${PROGRESS}" -eq 1 ]] && echo enabled || echo disabled)"
echo "[INFO] log file       : ${LOG_FILE}"
echo "[INFO] raw log file   : ${RAW_LOG_FILE}"
echo "[INFO] save iters     : ${SAVE_ITERATIONS[*]}"
echo "[INFO] test iters     : ${TEST_ITERATIONS[*]}"
echo "[INFO] ckpt iters     : ${CHECKPOINT_ITERATIONS[*]}"
if [[ "${#TRAIN_ARGS[@]}" -gt 0 ]]; then
  echo "[INFO] extra train args: ${TRAIN_ARGS[*]}"
fi

train_cmd_escaped="$(printf '%q ' "${TRAIN_CMD[@]}")"

if [[ "${PROGRESS}" -eq 1 ]]; then
  if command -v script >/dev/null 2>&1; then
    bash -lc "
      set -e
      source '${CONDA_SH}'
      conda activate '${ENV_NAME}'
      cd '${GAUSSIAN_REPO}'
      export CUDA_HOME='${CUDA_HOME_DEFAULT}'
      export PATH=\"\$CUDA_HOME/bin:\$PATH\"
      export LD_LIBRARY_PATH=\"\$CUDA_HOME/lib64:\${LD_LIBRARY_PATH:-}\"
      export TORCH_CUDA_ARCH_LIST='8.6'
      export PYTHONPATH='${GAUSSIAN_REPO}/submodules/simple-knn':\${PYTHONPATH:-}
      script -q -f -c ${train_cmd_escaped@Q} '${RAW_LOG_FILE}'
    "
    python - <<PY
from pathlib import Path
raw = Path(${RAW_LOG_FILE@Q})
clean = Path(${LOG_FILE@Q})
text = raw.read_text(errors='ignore').replace('\r', '\n')
clean.write_text(text)
PY
  else
    bash -lc "
      set -e
      source '${CONDA_SH}'
      conda activate '${ENV_NAME}'
      cd '${GAUSSIAN_REPO}'
      export CUDA_HOME='${CUDA_HOME_DEFAULT}'
      export PATH=\"\$CUDA_HOME/bin:\$PATH\"
      export LD_LIBRARY_PATH=\"\$CUDA_HOME/lib64:\${LD_LIBRARY_PATH:-}\"
      export TORCH_CUDA_ARCH_LIST='8.6'
      export PYTHONPATH='${GAUSSIAN_REPO}/submodules/simple-knn':\${PYTHONPATH:-}
      ${train_cmd_escaped}
    " 2>&1 | tee "${LOG_FILE}"
    cp "${LOG_FILE}" "${RAW_LOG_FILE}"
  fi
else
  bash -lc "
    set -e
    source '${CONDA_SH}'
    conda activate '${ENV_NAME}'
    cd '${GAUSSIAN_REPO}'
    export CUDA_HOME='${CUDA_HOME_DEFAULT}'
    export PATH=\"\$CUDA_HOME/bin:\$PATH\"
    export LD_LIBRARY_PATH=\"\$CUDA_HOME/lib64:\${LD_LIBRARY_PATH:-}\"
    export TORCH_CUDA_ARCH_LIST='8.6'
    export PYTHONPATH='${GAUSSIAN_REPO}/submodules/simple-knn':\${PYTHONPATH:-}
    ${train_cmd_escaped}
  " 2>&1 | tee "${LOG_FILE}"
  cp "${LOG_FILE}" "${RAW_LOG_FILE}"
fi

echo
echo "[INFO] post-run checks"
if [[ -d "${OUT}" ]]; then
  echo "[OK] output directory exists: ${OUT}"
else
  echo "[WARN] output directory missing: ${OUT}"
fi

if [[ -d "${OUT}/point_cloud" ]]; then
  echo "[OK] point_cloud exists"
  LATEST_PC="$(find "${OUT}/point_cloud" -maxdepth 1 -type d -name 'iteration_*' | sort -V | tail -n 1 || true)"
  if [[ -n "${LATEST_PC}" ]]; then
    echo "[OK] latest point cloud dir: ${LATEST_PC}"
  else
    echo "[WARN] no iteration_* directory found under point_cloud"
  fi
else
  echo "[WARN] point_cloud directory missing"
fi

if [[ -f "${OUT}/cameras.json" ]]; then
  echo "[OK] cameras.json exists"
else
  echo "[WARN] cameras.json missing"
fi

if [[ -f "${OUT}/cfg_args" ]]; then
  echo "[OK] cfg_args exists"
else
  echo "[WARN] cfg_args missing"
fi

if grep -q "Training complete" "${LOG_FILE}"; then
  echo "[OK] log contains Training complete"
else
  echo "[WARN] log does not contain Training complete"
fi

grep -m 1 "Number of points at initialisation" "${LOG_FILE}" || echo "[WARN] initial points line not found"

echo
echo "[INFO] last 30 log lines"
tail -n 30 "${LOG_FILE}" || true
