#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 SEQ [--t-max-diff VALUE]"
  exit 1
fi

SEQ=""
T_MAX_DIFF="0.01"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --t-max-diff)
      [[ $# -ge 2 ]] || { echo "[ERROR] --t-max-diff requires a value"; exit 1; }
      T_MAX_DIFF="$2"
      shift
      ;;
    -h|--help)
      echo "Usage: $0 SEQ [--t-max-diff VALUE]"
      exit 0
      ;;
    *)
      if [[ -z "${SEQ}" ]]; then
        SEQ="$1"
      else
        echo "[ERROR] Unexpected argument: $1"
        exit 1
      fi
      ;;
  esac
  shift
done

[[ -n "${SEQ}" ]] || { echo "[ERROR] Missing SEQ"; exit 1; }

LOG_DIR="${REPO_ROOT}/logs/aria_pipeline/${SEQ}"
EVO_DIR="${REPO_ROOT}/results/aria_pipeline/${SEQ}/evo"
mkdir -p "${LOG_DIR}" "${EVO_DIR}"
LOG_FILE="${LOG_DIR}/eval_evo.log"
exec > >(tee "${LOG_FILE}") 2>&1

for cmd in evo_ape evo_rpe evo_traj; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "[ERROR] ${cmd} not found in PATH."
    echo "Install evo first, for example:"
    echo "  conda create -y -n openmavis-evo python=3.10"
    echo "  conda run -n openmavis-evo python -m pip install --upgrade pip"
    echo "  conda run -n openmavis-evo python -m pip install evo pandas numpy matplotlib scipy"
    echo "Then run this script through that environment, e.g.:"
    echo "  conda run -n openmavis-evo ./scripts/aria_pipeline/40_eval_aria_evo.sh ${SEQ}"
    exit 1
  fi
done

GT="${EVO_DIR}/groundtruth_mps.tum"
[[ -f "${GT}" ]] || { echo "[ERROR] Missing GT TUM file: ${GT}"; exit 1; }

FAILED_STEPS=()

run_cmd() {
  local label="$1"
  shift
  echo "[RUN] ${label}"
  if "$@"; then
    echo "[OK] ${label}"
  else
    local rc=$?
    echo "[WARN] ${label} failed with exit code ${rc}"
    FAILED_STEPS+=("${label}")
    return 0
  fi
}

run_eval_set() {
  local traj_type="$1"
  local est="$2"
  [[ -f "${est}" ]] || return 0

  echo "[INFO] Evaluating ${traj_type}: ${est}"
  (
    cd "${EVO_DIR}"
    run_cmd "trajectory_plot_${traj_type}_xy" \
      bash -lc "evo_traj tum estimated_${traj_type}.tum --ref groundtruth_mps.tum --align --t_max_diff ${T_MAX_DIFF} --plot --plot_mode xy --save_plot trajectory_plot_${traj_type}_xy.png 2>&1 | tee trajectory_plot_${traj_type}_xy.txt"
    run_cmd "trajectory_plot_${traj_type}_xz" \
      bash -lc "evo_traj tum estimated_${traj_type}.tum --ref groundtruth_mps.tum --align --t_max_diff ${T_MAX_DIFF} --plot --plot_mode xz --save_plot trajectory_plot_${traj_type}_xz.png 2>&1 | tee trajectory_plot_${traj_type}_xz.txt"
    run_cmd "trajectory_plot_${traj_type}_yz" \
      bash -lc "evo_traj tum estimated_${traj_type}.tum --ref groundtruth_mps.tum --align --t_max_diff ${T_MAX_DIFF} --plot --plot_mode yz --save_plot trajectory_plot_${traj_type}_yz.png 2>&1 | tee trajectory_plot_${traj_type}_yz.txt"
    run_cmd "trajectory_plot_${traj_type}_xyz" \
      bash -lc "evo_traj tum estimated_${traj_type}.tum --ref groundtruth_mps.tum --align --t_max_diff ${T_MAX_DIFF} --plot --plot_mode xyz --save_plot trajectory_plot_${traj_type}_xyz.png 2>&1 | tee trajectory_plot_${traj_type}_xyz.txt"

    run_cmd "ape_translation_${traj_type}" \
      bash -lc "evo_ape tum groundtruth_mps.tum estimated_${traj_type}.tum --align --t_max_diff ${T_MAX_DIFF} --pose_relation trans_part --plot --plot_mode xy --save_plot ape_translation_${traj_type}_map.png --save_results ape_translation_${traj_type}.zip 2>&1 | tee ape_translation_${traj_type}.txt"
    run_cmd "ape_rotation_${traj_type}" \
      bash -lc "evo_ape tum groundtruth_mps.tum estimated_${traj_type}.tum --align --t_max_diff ${T_MAX_DIFF} --pose_relation angle_deg --plot --plot_mode xy --save_plot ape_rotation_${traj_type}_map.png --save_results ape_rotation_${traj_type}.zip 2>&1 | tee ape_rotation_${traj_type}.txt"
    run_cmd "rpe_translation_${traj_type}" \
      bash -lc "evo_rpe tum groundtruth_mps.tum estimated_${traj_type}.tum --align --t_max_diff ${T_MAX_DIFF} --pose_relation trans_part --delta 1 --delta_unit f --plot --plot_mode xy --save_plot rpe_translation_${traj_type}_map.png --save_results rpe_translation_${traj_type}.zip 2>&1 | tee rpe_translation_${traj_type}.txt"
    run_cmd "rpe_rotation_${traj_type}" \
      bash -lc "evo_rpe tum groundtruth_mps.tum estimated_${traj_type}.tum --align --t_max_diff ${T_MAX_DIFF} --pose_relation angle_deg --delta 1 --delta_unit f --plot --plot_mode xy --save_plot rpe_rotation_${traj_type}_map.png --save_results rpe_rotation_${traj_type}.zip 2>&1 | tee rpe_rotation_${traj_type}.txt"
  )
}

run_eval_set "f" "${EVO_DIR}/estimated_f.tum"
run_eval_set "kf" "${EVO_DIR}/estimated_kf.tum"

python3 - <<PY
from pathlib import Path
import csv
import re

evo_dir = Path("${EVO_DIR}")
rows = []
pat = re.compile(r"^(rmse|mean|median|std|min|max|sse)\\s+(.*)$")
traj_types = ["f", "kf"]
metric_specs = [
    ("ape_translation", "trans_part", "ape_translation_{traj}.zip", "ape_translation_{traj}.txt", "ape_translation_{traj}_map.png"),
    ("ape_rotation", "angle_deg", "ape_rotation_{traj}.zip", "ape_rotation_{traj}.txt", "ape_rotation_{traj}_map.png"),
    ("rpe_translation", "trans_part", "rpe_translation_{traj}.zip", "rpe_translation_{traj}.txt", "rpe_translation_{traj}_map.png"),
    ("rpe_rotation", "angle_deg", "rpe_rotation_{traj}.zip", "rpe_rotation_{traj}.txt", "rpe_rotation_{traj}_map.png"),
]

for traj in traj_types:
    if not (evo_dir / f"estimated_{traj}.tum").exists():
        continue
    for metric, pose_relation, zip_tmpl, txt_tmpl, plot_tmpl in metric_specs:
        txt = evo_dir / txt_tmpl.format(traj=traj)
        zip_name = zip_tmpl.format(traj=traj)
        plot_name = plot_tmpl.format(traj=traj)
        values = {}
        status = "missing"
        if txt.exists():
            status = "ok" if (evo_dir / zip_name).exists() else "txt_only"
            for line in txt.read_text(errors="ignore").splitlines():
                m = pat.match(line.strip())
                if m:
                    values[m.group(1)] = m.group(2).strip()
        rows.append({
            "seq": "${SEQ}",
            "traj_type": traj,
            "metric": metric,
            "pose_relation": pose_relation,
            "rmse": values.get("rmse", ""),
            "mean": values.get("mean", ""),
            "median": values.get("median", ""),
            "std": values.get("std", ""),
            "min": values.get("min", ""),
            "max": values.get("max", ""),
            "result_zip": zip_name if (evo_dir / zip_name).exists() else "",
            "result_txt": txt.name if txt.exists() else "",
            "plot_png": plot_name if (evo_dir / plot_name).exists() else "",
            "status": status,
        })

csv_path = evo_dir / "evo_summary.csv"
with csv_path.open("w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["seq", "traj_type", "metric", "pose_relation", "rmse", "mean", "median", "std", "min", "max", "result_zip", "result_txt", "plot_png", "status"],
    )
    writer.writeheader()
    writer.writerows(rows)
print(f"Wrote {csv_path}")
PY

for required in \
  "trajectory_plot_f_xy.png" \
  "ape_translation_f_map.png" \
  "rpe_translation_f_map.png" \
  "evo_summary.csv"
do
  if [[ -f "${EVO_DIR}/${required}" ]]; then
    echo "[OK] visualization generated: ${required}"
  else
    echo "[WARN] missing visualization: ${required}"
  fi
done

if [[ -f "${EVO_DIR}/estimated_kf.tum" ]]; then
  for required in \
    "trajectory_plot_kf_xy.png" \
    "ape_translation_kf_map.png" \
    "rpe_translation_kf_map.png"
  do
    if [[ -f "${EVO_DIR}/${required}" ]]; then
      echo "[OK] visualization generated: ${required}"
    else
      echo "[WARN] missing visualization: ${required}"
    fi
  done
fi

if [[ ${#FAILED_STEPS[@]} -gt 0 ]]; then
  echo "[WARN] Some evo commands failed:"
  printf '  %s\n' "${FAILED_STEPS[@]}"
fi

echo "Done. Log saved to ${LOG_FILE}"
