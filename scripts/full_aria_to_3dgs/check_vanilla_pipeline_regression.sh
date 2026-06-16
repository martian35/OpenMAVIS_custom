#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/pipeline_config.sh"

SEQ="0416_301-1253-2_rot"
ALIAS="0416"
DATA_ROOT_EXPECTED="/home/donghwi/Desktop/orb_gs_bridge/3dgs_data_clean"
RUN_ROOT_EXPECTED="/home/donghwi/Desktop/orb_gs_bridge/3dgs_runs"
LOG_ROOT_EXPECTED="/home/donghwi/Desktop/OpenMAVIS_custom/logs/3dgs_ablation"
REPORT_ROOT_EXPECTED="/home/donghwi/Desktop/OpenMAVIS_custom/reports/3dgs_ablation"
MANIFEST_ROOT_EXPECTED="/home/donghwi/Desktop/OpenMAVIS_custom/manifests/3dgs_ablation"

TMP_OUT="$(mktemp)"
trap 'rm -f "${TMP_OUT}"' EXIT

echo "== Vanilla 3DGS Pipeline Regression Check =="
echo "seq: ${SEQ}"
echo

status_row "alias 0416_s5" "$([[ -e "${GS_CLEAN_DATA_ROOT}/0416_s5" ]] && echo OK || echo FAIL)" "${GS_CLEAN_DATA_ROOT}/0416_s5"
status_row "alias 0416_full" "$([[ -e "${GS_CLEAN_DATA_ROOT}/0416_full" ]] && echo OK || echo FAIL)" "${GS_CLEAN_DATA_ROOT}/0416_full"
status_row "alias 0416_key" "$([[ -e "${GS_CLEAN_DATA_ROOT}/0416_key" ]] && echo OK || echo FAIL)" "${GS_CLEAN_DATA_ROOT}/0416_key"
[[ -e "${GS_CLEAN_DATA_ROOT}/0416_s5" ]]
[[ -e "${GS_CLEAN_DATA_ROOT}/0416_full" ]]
[[ -e "${GS_CLEAN_DATA_ROOT}/0416_key" ]]

echo
status_row "dataset root" "$([[ "${GS_CLEAN_DATA_ROOT}" == "${DATA_ROOT_EXPECTED}" ]] && echo OK || echo FAIL)" "${GS_CLEAN_DATA_ROOT}"
status_row "model root" "$([[ "${GS_RUN_ROOT}" == "${RUN_ROOT_EXPECTED}" ]] && echo OK || echo FAIL)" "${GS_RUN_ROOT}"
status_row "log root" "$([[ "${ABLATION_LOG_ROOT}" == "${LOG_ROOT_EXPECTED}" ]] && echo OK || echo FAIL)" "${ABLATION_LOG_ROOT}"
status_row "report root" "$([[ "${ABLATION_REPORT_ROOT}" == "${REPORT_ROOT_EXPECTED}" ]] && echo OK || echo FAIL)" "${ABLATION_REPORT_ROOT}"
status_row "manifest root" "$([[ "${ABLATION_MANIFEST_ROOT}" == "${MANIFEST_ROOT_EXPECTED}" ]] && echo OK || echo FAIL)" "${ABLATION_MANIFEST_ROOT}"
[[ "${GS_CLEAN_DATA_ROOT}" == "${DATA_ROOT_EXPECTED}" ]]
[[ "${GS_RUN_ROOT}" == "${RUN_ROOT_EXPECTED}" ]]
[[ "${ABLATION_LOG_ROOT}" == "${LOG_ROOT_EXPECTED}" ]]
[[ "${ABLATION_REPORT_ROOT}" == "${REPORT_ROOT_EXPECTED}" ]]
[[ "${ABLATION_MANIFEST_ROOT}" == "${MANIFEST_ROOT_EXPECTED}" ]]

echo
echo "[CHECK] raw-world pipeline consistency on 0416_s5"
"${SCRIPT_DIR}/check_3dgs_pipeline_consistency.sh" \
  "${SEQ}" \
  --dataset-path "${GS_CLEAN_DATA_ROOT}/0416_s5"

echo
echo "[CHECK] base_s5 dry-run command generation"
"${SCRIPT_DIR}/87_run_mapping_ablation.sh" \
  --seq "${SEQ}" \
  --alias "${ALIAS}" \
  --iterations 3000 \
  --only base_s5 \
  --dry-run | tee "${TMP_OUT}"

BASE_CMD_LINE="$(grep -F "[EXP 1/1 base_s5]" "${TMP_OUT}" | head -n 1 || true)"
[[ -n "${BASE_CMD_LINE}" ]] || {
  echo "[ERROR] could not find base_s5 command in dry-run output"
  exit 1
}

echo
echo "[CHECK] base_s5 must not contain experimental sparse-depth/surface/scale flags"
if grep -E -- '--depths|--depth|orbdepth|surface|scale[_-]reg|experimental' <<<"${BASE_CMD_LINE}" >/dev/null 2>&1; then
  echo "[ERROR] base_s5 dry-run command contains experimental flags:"
  echo "  ${BASE_CMD_LINE}"
  exit 1
fi
echo "base_s5 command is clean:"
echo "  ${BASE_CMD_LINE}"

echo
echo "Vanilla regression check passed."
