#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/pipeline_config.sh"

usage() {
  cat <<'USAGE'
Usage:
  ./scripts/full_aria_to_3dgs/05_convert_all_aria.sh [--skip-existing] [--force] [--dry-run] [--only SEQ] [--limit N] [--continue-on-error]

Defaults:
  --skip-existing

Examples:
  ./scripts/full_aria_to_3dgs/05_convert_all_aria.sh --dry-run
  ./scripts/full_aria_to_3dgs/05_convert_all_aria.sh --skip-existing --continue-on-error
  ./scripts/full_aria_to_3dgs/05_convert_all_aria.sh --only 0227_snu_floor2_1 --skip-existing
  ./scripts/full_aria_to_3dgs/05_convert_all_aria.sh --only 0227_snu_floor2_1 --force
USAGE
  exit 1
}

SKIP_EXISTING=1
FORCE=0
DRY_RUN=0
ONLY_SEQ=""
LIMIT=0
CONTINUE_ON_ERROR=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-existing) SKIP_EXISTING=1 ;;
    --force) FORCE=1; SKIP_EXISTING=0 ;;
    --dry-run) DRY_RUN=1 ;;
    --only)
      shift
      [[ $# -gt 0 ]] || usage
      ONLY_SEQ="$1"
      ;;
    --limit)
      shift
      [[ $# -gt 0 ]] || usage
      LIMIT="$1"
      ;;
    --continue-on-error) CONTINUE_ON_ERROR=1 ;;
    -h|--help) usage ;;
    *) usage ;;
  esac
  shift
done

LOG_DIR="${FULL_PIPELINE_LOG_ROOT}/convert_all"
mkdir -p "${LOG_DIR}"
TS="$(date +%Y%m%d_%H%M%S)"
SUMMARY_CSV="${LOG_DIR}/convert_all_summary.csv"
SUMMARY_TXT="${LOG_DIR}/convert_all_summary.txt"
RUN_LOG="${LOG_DIR}/convert_all_${TS}.log"
exec > >(tee "${RUN_LOG}") 2>&1

if [[ -f "${OPENMAVIS_ROOT}/scripts/full_aria_to_3dgs/10_convert_aria.sh" ]]; then
  CONVERT_SCRIPT="${OPENMAVIS_ROOT}/scripts/full_aria_to_3dgs/10_convert_aria.sh"
elif [[ -f "${OPENMAVIS_ROOT}/scripts/aria_original_style/10_convert.sh" ]]; then
  CONVERT_SCRIPT="${OPENMAVIS_ROOT}/scripts/aria_original_style/10_convert.sh"
else
  echo "[ERROR] No usable single-sequence conversion script found."
  exit 1
fi

discover_sequences() {
  find "${ARIA_RAW_ROOT}" -mindepth 1 -maxdepth 1 -type d | sort
}

find_vrs_quiet() {
  local raw_dir="$1"
  mapfile -t matches < <(find "$raw_dir" -maxdepth 2 -type f -name "*.vrs" | sort)
  if [[ ${#matches[@]} -eq 1 ]]; then
    echo "${matches[0]}"
  fi
}

find_mps_quiet() {
  local raw_dir="$1"
  local pattern="$2"
  mapfile -t matches < <(find "$raw_dir" -path "$pattern" -type f | sort)
  if [[ ${#matches[@]} -eq 1 ]]; then
    echo "${matches[0]}"
  fi
}

verify_dataset_counts() {
  local dataset_dir="$1"
  local cam0_count cam1_count ts_count imu_lines
  cam0_count="$(find "${dataset_dir}/mav0/cam0/data" -maxdepth 1 -name "*.png" | wc -l)"
  cam1_count="$(find "${dataset_dir}/mav0/cam1/data" -maxdepth 1 -name "*.png" | wc -l)"
  ts_count="$(wc -l < "${dataset_dir}/timestamps.txt")"
  imu_lines="$(wc -l < "${dataset_dir}/mav0/imu0/data.csv")"
  printf '%s,%s,%s,%s\n' "${cam0_count}" "${cam1_count}" "${ts_count}" "${imu_lines}"
}

append_csv() {
  local seq="$1" raw_dir="$2" vrs_file="$3" mps="$4" calib="$5" out_dir="$6" status="$7" cam0="$8" cam1="$9" ts="${10}" imu="${11}" msg="${12}"
  printf '"%s","%s","%s","%s","%s","%s","%s","%s","%s","%s","%s","%s"\n' \
    "$seq" "$raw_dir" "$vrs_file" "$mps" "$calib" "$out_dir" "$status" "$cam0" "$cam1" "$ts" "$imu" "$msg" >> "${SUMMARY_CSV}"
}

append_txt() {
  printf '%-24s %-16s %s\n' "$1" "$2" "$3" >> "${SUMMARY_TXT}"
}

echo 'seq,raw_dir,vrs_file,mps_closed_loop,online_calibration,output_dir,status,cam0_count,cam1_count,timestamp_count,imu_lines,message' > "${SUMMARY_CSV}"
printf '%-24s %-16s %s\n' "sequence" "status" "message" > "${SUMMARY_TXT}"

mapfile -t ALL_SEQ_DIRS < <(discover_sequences)
SELECTED=()
for raw_dir in "${ALL_SEQ_DIRS[@]}"; do
  seq="$(basename "${raw_dir}")"
  if [[ -n "${ONLY_SEQ}" && "${seq}" != "${ONLY_SEQ}" ]]; then
    continue
  fi
  SELECTED+=("${raw_dir}")
done

if [[ "${LIMIT}" -gt 0 && ${#SELECTED[@]} -gt "${LIMIT}" ]]; then
  SELECTED=("${SELECTED[@]:0:${LIMIT}}")
fi

printf '%-24s %-8s %-8s %-8s %-8s %s\n' "sequence" "vrs" "mps" "calib" "exists" "output_dir"
printf '%-24s %-8s %-8s %-8s %-8s %s\n' "--------" "---" "---" "-----" "------" "----------"

process_failure=0

for raw_dir in "${SELECTED[@]}"; do
  seq="$(basename "${raw_dir}")"
  set_seq_paths "${seq}"
  out_dir="${DATASET_DIR}"
  vrs_file="$(find_vrs_quiet "${raw_dir}" "*.vrs" || true)"
  mps_file="$(find_mps_quiet "${raw_dir}" "*/slam/closed_loop_trajectory.csv" || true)"
  calib_file="$(find_mps_quiet "${raw_dir}" "*/slam/online_calibration.jsonl" || true)"
  exists_flag="$([[ -d "${out_dir}" ]] && echo yes || echo no)"

  printf '%-24s %-8s %-8s %-8s %-8s %s\n' \
    "${seq}" \
    "$([[ -n "${vrs_file}" ]] && echo yes || echo no)" \
    "$([[ -n "${mps_file}" ]] && echo yes || echo no)" \
    "$([[ -n "${calib_file}" ]] && echo yes || echo no)" \
    "${exists_flag}" \
    "${out_dir}"

  if [[ "${DRY_RUN}" -eq 1 ]]; then
    status="PENDING"
    message="dry-run"
    if [[ -z "${vrs_file}" || -z "${mps_file}" || -z "${calib_file}" ]]; then
      status="MISSING_RAW_INPUT"
      message="missing VRS/MPS/calibration"
    elif [[ "${exists_flag}" == "yes" && "${SKIP_EXISTING}" -eq 1 && "${FORCE}" -eq 0 ]]; then
      status="SKIPPED_EXISTS"
      message="output already exists"
    fi
    append_csv "${seq}" "${raw_dir}" "${vrs_file}" "${mps_file}" "${calib_file}" "${out_dir}" "${status}" "" "" "" "" "${message}"
    append_txt "${seq}" "${status}" "${message}"
    continue
  fi

  if [[ -z "${vrs_file}" || -z "${mps_file}" || -z "${calib_file}" ]]; then
    append_csv "${seq}" "${raw_dir}" "${vrs_file}" "${mps_file}" "${calib_file}" "${out_dir}" "MISSING_RAW_INPUT" "" "" "" "" "missing VRS/MPS/calibration"
    append_txt "${seq}" "MISSING_RAW_INPUT" "missing VRS/MPS/calibration"
    process_failure=1
    [[ "${CONTINUE_ON_ERROR}" -eq 1 ]] && continue || exit 1
  fi

  if [[ -d "${out_dir}" && "${FORCE}" -eq 1 ]]; then
    ensure_safe_delete_path "${out_dir}" "${OPENMAVIS_ROOT}/datasets"
    case "${out_dir}" in
      "${OPENMAVIS_ROOT}/datasets/aria_"*) ;;
      *)
        echo "[ERROR] refusing to remove unexpected output dir: ${out_dir}"
        exit 1
        ;;
    esac
    echo "[WARN] force-removing existing dataset: ${out_dir}"
    rm -rf "${out_dir}"
  fi

  if [[ -d "${out_dir}" && "${SKIP_EXISTING}" -eq 1 && "${FORCE}" -eq 0 ]]; then
    counts="$(verify_dataset_counts "${out_dir}" 2>/dev/null || echo "0,0,0,0")"
    IFS=',' read -r cam0 cam1 ts imu <<< "${counts}"
    append_csv "${seq}" "${raw_dir}" "${vrs_file}" "${mps_file}" "${calib_file}" "${out_dir}" "SKIPPED_EXISTS" "${cam0}" "${cam1}" "${ts}" "${imu}" "existing output kept"
    append_txt "${seq}" "SKIPPED_EXISTS" "existing output kept"
    continue
  fi

  echo
  echo "[INFO] converting ${seq}"
  if [[ "${CONVERT_SCRIPT}" == *"/full_aria_to_3dgs/10_convert_aria.sh" ]]; then
    convert_args=("${seq}")
    [[ "${SKIP_EXISTING}" -eq 1 && "${FORCE}" -eq 0 ]] && convert_args+=(--skip-existing)
    [[ "${FORCE}" -eq 1 ]] && convert_args+=(--overwrite)
  else
    convert_args=("${seq}")
    [[ "${SKIP_EXISTING}" -eq 1 && "${FORCE}" -eq 0 ]] && convert_args+=(--skip-existing)
    [[ "${FORCE}" -eq 1 ]] && convert_args+=(--overwrite)
  fi

  if ! "${CONVERT_SCRIPT}" "${convert_args[@]}"; then
    append_csv "${seq}" "${raw_dir}" "${vrs_file}" "${mps_file}" "${calib_file}" "${out_dir}" "CONVERT_FAILED" "" "" "" "" "converter returned non-zero"
    append_txt "${seq}" "CONVERT_FAILED" "converter returned non-zero"
    process_failure=1
    [[ "${CONTINUE_ON_ERROR}" -eq 1 ]] && continue || exit 1
  fi

  if [[ ! -f "${out_dir}/Aria.yaml" || ! -f "${out_dir}/timestamps.txt" || ! -d "${out_dir}/mav0/cam0/data" || ! -d "${out_dir}/mav0/cam1/data" || ! -f "${out_dir}/mav0/imu0/data.csv" ]]; then
    append_csv "${seq}" "${raw_dir}" "${vrs_file}" "${mps_file}" "${calib_file}" "${out_dir}" "VERIFY_FAILED" "" "" "" "" "missing output files"
    append_txt "${seq}" "VERIFY_FAILED" "missing output files"
    process_failure=1
    [[ "${CONTINUE_ON_ERROR}" -eq 1 ]] && continue || exit 1
  fi

  counts="$(verify_dataset_counts "${out_dir}")"
  IFS=',' read -r cam0 cam1 ts imu <<< "${counts}"
  if [[ "${cam0}" -gt 0 && "${cam1}" -gt 0 && "${ts}" -eq "${cam0}" && "${imu}" -gt 0 ]]; then
    append_csv "${seq}" "${raw_dir}" "${vrs_file}" "${mps_file}" "${calib_file}" "${out_dir}" "OK" "${cam0}" "${cam1}" "${ts}" "${imu}" "verified"
    append_txt "${seq}" "OK" "cam0=${cam0} cam1=${cam1} ts=${ts} imu=${imu}"
  else
    append_csv "${seq}" "${raw_dir}" "${vrs_file}" "${mps_file}" "${calib_file}" "${out_dir}" "VERIFY_FAILED" "${cam0}" "${cam1}" "${ts}" "${imu}" "count verification failed"
    append_txt "${seq}" "VERIFY_FAILED" "cam0=${cam0} cam1=${cam1} ts=${ts} imu=${imu}"
    process_failure=1
    [[ "${CONTINUE_ON_ERROR}" -eq 1 ]] && continue || exit 1
  fi
done

echo
echo "Summary files:"
echo "  ${SUMMARY_CSV}"
echo "  ${SUMMARY_TXT}"
echo
cat "${SUMMARY_TXT}"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo
  echo "[INFO] dry-run only; no conversion executed"
fi

if [[ "${process_failure}" -ne 0 ]]; then
  exit 1
fi
