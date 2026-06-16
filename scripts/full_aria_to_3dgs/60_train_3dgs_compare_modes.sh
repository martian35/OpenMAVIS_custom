#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/pipeline_config.sh"

usage() {
  cat <<'USAGE'
Usage:
  ./scripts/full_aria_to_3dgs/60_train_3dgs_compare_modes.sh SEQ [--iterations N] [--overwrite] [--execute] [--progress|--no-progress] [-- EXTRA_TRAIN_ARGS...]

Default behavior:
  - dry-run only
  - prints the three training commands without executing them

Examples:
  ./scripts/full_aria_to_3dgs/60_train_3dgs_compare_modes.sh 0416_301-1253-2_rot
  ./scripts/full_aria_to_3dgs/60_train_3dgs_compare_modes.sh 0416_301-1253-2_rot --iterations 30000
  ./scripts/full_aria_to_3dgs/60_train_3dgs_compare_modes.sh 0416_301-1253-2_rot --iterations 30000 --execute
  ./scripts/full_aria_to_3dgs/60_train_3dgs_compare_modes.sh 0416_301-1253-2_rot --iterations 30000 --execute --overwrite -- --disable_viewer
USAGE
}

[[ $# -ge 1 ]] || { usage; exit 1; }

SEQ_ARG=""
ITERATIONS="30000"
OVERWRITE=0
EXECUTE=0
PROGRESS=1
PARSE_TRAIN_ARGS=0
TRAIN_ARGS=()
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
    --iterations)
      shift
      [[ $# -gt 0 ]] || { usage; exit 1; }
      ITERATIONS="$1"
      ;;
    --overwrite)
      OVERWRITE=1
      ;;
    --execute)
      EXECUTE=1
      ;;
    --dry-run)
      EXECUTE=0
      ;;
    --progress)
      PROGRESS=1
      ;;
    --no-progress)
      PROGRESS=0
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      POSITIONAL+=("$1")
      ;;
  esac
  shift
done

SEQ_ARG="${POSITIONAL[0]:-}"
[[ -n "${SEQ_ARG}" ]] || { usage; exit 1; }
if ! [[ "${ITERATIONS}" =~ ^[0-9]+$ ]] || [[ "${ITERATIONS}" -lt 1 ]]; then
  echo "[ERROR] --iterations must be a positive integer"
  exit 1
fi

set_seq_paths "${SEQ_ARG}" "compare_unused"

OUTPUT_ROOT="${BRIDGE_ROOT}/3dgs_outputs"
COMPARE_LOG_DIR="${BRIDGE_ROOT}/logs/3dgs_compare/${SEQ}"
mkdir -p "${COMPARE_LOG_DIR}"
mkdir -p "${OUTPUT_ROOT}"

require_file "${GAUSSIAN_ROOT}/train.py"
require_cmd conda
conda_env_exists "${GS_ENV}" || { echo "[ERROR] missing conda env: ${GS_ENV}"; exit 1; }
require_file "${CUDA_HOME_DEFAULT}/bin/nvcc"
require_dir "${GAUSSIAN_ROOT}/submodules/simple-knn/simple_knn"

CONDA_BASE="$(conda info --base)"
CONDA_SH="${CONDA_BASE}/etc/profile.d/conda.sh"
require_file "${CONDA_SH}"

KF_SOURCE="${BRIDGE_ROOT}/3dgs_data/${SEQ}_keyframe_test"
ALL_TOL20_SOURCE="${BRIDGE_ROOT}/3dgs_data/${SEQ}_all_tol20_test"
ALL_STRIDE5_TOL20_SOURCE="${BRIDGE_ROOT}/3dgs_data/${SEQ}_all_stride5_tol20_test"

KF_OUTPUT="${OUTPUT_ROOT}/${SEQ}_keyframe_test"
ALL_STRIDE5_TOL20_OUTPUT="${OUTPUT_ROOT}/${SEQ}_all_stride5_tol20_test"
ALL_TOL20_OUTPUT="${OUTPUT_ROOT}/${SEQ}_all_tol20_test"

require_dir "${KF_SOURCE}/images"
require_file "${KF_SOURCE}/sparse/0/cameras.txt"
require_file "${KF_SOURCE}/sparse/0/images.txt"
require_file "${KF_SOURCE}/sparse/0/points3D.txt"

require_dir "${ALL_STRIDE5_TOL20_SOURCE}/images"
require_file "${ALL_STRIDE5_TOL20_SOURCE}/sparse/0/cameras.txt"
require_file "${ALL_STRIDE5_TOL20_SOURCE}/sparse/0/images.txt"
require_file "${ALL_STRIDE5_TOL20_SOURCE}/sparse/0/points3D.txt"

require_dir "${ALL_TOL20_SOURCE}/images"
require_file "${ALL_TOL20_SOURCE}/sparse/0/cameras.txt"
require_file "${ALL_TOL20_SOURCE}/sparse/0/images.txt"
require_file "${ALL_TOL20_SOURCE}/sparse/0/points3D.txt"

ensure_safe_compare_output() {
  local out="$1"
  case "$out" in
    "${OUTPUT_ROOT}"/*) ;;
    *)
      echo "[ERROR] refusing to touch output outside ${OUTPUT_ROOT}: ${out}"
      exit 1
      ;;
  esac
}

build_train_cmd() {
  local source_path="$1"
  local output_path="$2"
  local train_cmd=(
    python -u train.py
    -s "${source_path}"
    -m "${output_path}"
    --iterations "${ITERATIONS}"
    --eval
    --save_iterations "${ITERATIONS}"
    --test_iterations "${ITERATIONS}"
    --checkpoint_iterations "${ITERATIONS}"
  )
  if [[ ${#TRAIN_ARGS[@]} -gt 0 ]]; then
    train_cmd+=("${TRAIN_ARGS[@]}")
  fi
  printf '%q ' "${train_cmd[@]}"
}

print_one() {
  local label="$1"
  local source_path="$2"
  local output_path="$3"
  local cmd
  cmd="$(build_train_cmd "${source_path}" "${output_path}")"
  echo "${label}:"
  echo "  source: ${source_path}"
  echo "  output: ${output_path}"
  echo "  command:"
  echo "    source \"${CONDA_SH}\" && conda activate ${GS_ENV}"
  echo "    export CUDA_HOME=${CUDA_HOME_DEFAULT}"
  echo "    export PATH=\"\$CUDA_HOME/bin:\$PATH\""
  echo "    export LD_LIBRARY_PATH=\"\$CUDA_HOME/lib64:\${LD_LIBRARY_PATH:-}\""
  echo "    export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST_DEFAULT}"
  echo "    export PYTHONPATH=${GAUSSIAN_ROOT}/submodules/simple-knn:\${PYTHONPATH:-}"
  echo "    cd ${GAUSSIAN_ROOT}"
  echo "    ${cmd}"
  echo
}

run_one() {
  local label="$1"
  local source_path="$2"
  local output_path="$3"
  local safe_label="$4"
  local ts log_file raw_log_file train_cmd_escaped

  ensure_safe_compare_output "${output_path}"
  if [[ -e "${output_path}" ]]; then
    if [[ "${OVERWRITE}" -eq 1 ]]; then
      echo "[WARN] removing existing output: ${output_path}"
      rm -rf "${output_path}"
    else
      echo "[ERROR] output already exists: ${output_path}"
      echo "        rerun with --overwrite to replace it"
      exit 1
    fi
  fi

  ts="$(date +%Y%m%d_%H%M%S)"
  log_file="${COMPARE_LOG_DIR}/${safe_label}_${ITERATIONS}_${ts}.log"
  raw_log_file="${COMPARE_LOG_DIR}/${safe_label}_${ITERATIONS}_${ts}.raw.log"

  local train_cmd=(
    python -u train.py
    -s "${source_path}"
    -m "${output_path}"
    --iterations "${ITERATIONS}"
    --eval
    --save_iterations "${ITERATIONS}"
    --test_iterations "${ITERATIONS}"
    --checkpoint_iterations "${ITERATIONS}"
  )
  if [[ ${#TRAIN_ARGS[@]} -gt 0 ]]; then
    train_cmd+=("${TRAIN_ARGS[@]}")
  fi
  printf -v train_cmd_escaped '%q ' "${train_cmd[@]}"
  train_cmd_escaped="${train_cmd_escaped% }"

  echo "[RUN] ${label}"
  echo "[RUN] source : ${source_path}"
  echo "[RUN] output : ${output_path}"
  echo "[RUN] log    : ${log_file}"

  if [[ "${PROGRESS}" -eq 1 ]] && command -v script >/dev/null 2>&1; then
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
script -q -f -c \"${train_cmd_escaped}\" '${raw_log_file}'
"
    python3 - <<PY
from pathlib import Path
raw = Path(${raw_log_file@Q})
clean = Path(${log_file@Q})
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
${train_cmd_escaped}
" 2>&1 | tee "${log_file}"
    cp "${log_file}" "${raw_log_file}"
  fi

  echo "[DONE] ${label}"
  echo "[DONE] output: ${output_path}"
  grep -m 1 'Number of points at initialisation' "${log_file}" || true
  grep -m 1 'Training complete' "${log_file}" || true
  echo
}

echo "3DGS compare modes"
echo "  sequence    : ${SEQ}"
echo "  iterations  : ${ITERATIONS}"
echo "  execute     : $([[ "${EXECUTE}" -eq 1 ]] && echo yes || echo no)"
echo "  overwrite   : $([[ "${OVERWRITE}" -eq 1 ]] && echo yes || echo no)"
echo "  progress    : $([[ "${PROGRESS}" -eq 1 ]] && echo yes || echo no)"
echo "  output root : ${OUTPUT_ROOT}"
if [[ ${#TRAIN_ARGS[@]} -gt 0 ]]; then
  printf '  extra args  :'; printf ' %q' "${TRAIN_ARGS[@]}"; echo
else
  echo "  extra args  : (none)"
fi
echo

print_one "A. keyframe baseline" "${KF_SOURCE}" "${KF_OUTPUT}"
print_one "B. all stride5 tol20" "${ALL_STRIDE5_TOL20_SOURCE}" "${ALL_STRIDE5_TOL20_OUTPUT}"
print_one "C. all full tol20" "${ALL_TOL20_SOURCE}" "${ALL_TOL20_OUTPUT}"

if [[ "${EXECUTE}" -eq 0 ]]; then
  echo "[DRY-RUN] no training executed"
  echo "[DRY-RUN] rerun with --execute to start the three experiments in order"
  exit 0
fi

run_one "A. keyframe baseline" "${KF_SOURCE}" "${KF_OUTPUT}" "keyframe_test"
run_one "B. all stride5 tol20" "${ALL_STRIDE5_TOL20_SOURCE}" "${ALL_STRIDE5_TOL20_OUTPUT}" "all_stride5_tol20_test"
run_one "C. all full tol20" "${ALL_TOL20_SOURCE}" "${ALL_TOL20_OUTPUT}" "all_tol20_test"
