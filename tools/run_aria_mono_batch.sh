#!/usr/bin/env bash
set -uo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 /path/to/aria_root [dataset_prefix]"
  echo
  echo "Example:"
  echo "  $0 /home/wosas/Desktop/26-1_RPM/Datas/CustomData/0416_Data aria_0416"
  exit 1
fi

ROOT_DIR="$(realpath "$1")"
PREFIX="${2:-aria_batch}"

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

VOCAB="./Vocabulary/ORBvoc.txt"
CONVERTER="tools/aria_to_orbslam3_euroc.py"
PREPARE_EVO="tools/aria_evo_prepare.py"
REPORT_EVO="tools/aria_evo_single_report.py"
SLAM_BIN="./Examples/Monocular-Inertial/mono_inertial_euroc"

sanitize_name() {
  local raw="$1"
  raw="${raw// /_}"
  raw="${raw//-/_}"
  raw="${raw//./_}"
  echo "$raw"
}

find_sequence_dirs() {
  find "$ROOT_DIR" -mindepth 1 -maxdepth 1 -type d | sort
}

echo "Repository : $REPO_DIR"
echo "Aria root  : $ROOT_DIR"
echo "Prefix     : $PREFIX"
echo

processed=0
failed=0

while IFS= read -r seq_dir; do
  seq_base="$(basename "$seq_dir")"
  seq_name="$(sanitize_name "$seq_base")"
  out_name="${PREFIX}_${seq_name}_mono"
  dataset_dir="datasets/${out_name}"
  eval_dir="evaluation/${out_name}"
  result_name="${out_name}"
  slam_log="${eval_dir}/slam.log"
  report_pdf="${out_name}_report.pdf"

  vrs_file="$(find "$seq_dir" -maxdepth 1 -type f -name '*.vrs' | sort | head -n 1)"
  mps_csv="$(find "$seq_dir" -path '*/slam/closed_loop_trajectory.csv' -type f | sort | head -n 1)"
  mps_calib="$(find "$seq_dir" -path '*/slam/online_calibration.jsonl' -type f | sort | head -n 1)"

  if [[ -z "$vrs_file" || -z "$mps_csv" || -z "$mps_calib" ]]; then
    echo "[SKIP] $seq_base: missing .vrs or MPS slam files"
    continue
  fi

  echo "============================================================"
  echo "[SEQ] $seq_base"
  echo "  VRS    : $vrs_file"
  echo "  MPS    : $mps_csv"
  echo "  Dataset: $dataset_dir"
  echo "  Eval   : $eval_dir"

  mkdir -p "$eval_dir"

  echo "[1/4] Convert VRS to ORB-SLAM3 mono-inertial EuRoC layout"
  if ! conda run -n aria python "$CONVERTER" \
      --mode mono-inertial \
      --input "$seq_dir" \
      --output "$dataset_dir" \
      --viewer 0 \
      --overwrite; then
    echo "[FAIL] conversion failed: $seq_base"
    failed=$((failed + 1))
    continue
  fi

  echo "[2/4] Run ORB-SLAM3 mono-inertial without viewer"
  rm -f "f_${result_name}.txt" "kf_${result_name}.txt"
  set +e
  "$SLAM_BIN" "$VOCAB" "${dataset_dir}/Aria.yaml" "$dataset_dir" "${dataset_dir}/timestamps.txt" "$result_name" >"$slam_log" 2>&1
  slam_status=$?
  set -e

  if [[ ! -s "f_${result_name}.txt" ]]; then
    echo "[FAIL] SLAM did not produce f_${result_name}.txt (exit=$slam_status)"
    echo "       log: $slam_log"
    failed=$((failed + 1))
    continue
  fi
  if [[ $slam_status -ne 0 ]]; then
    echo "[WARN] SLAM exited with $slam_status, but trajectory exists. Continuing."
  fi

  echo "[3/4] Convert ORB/MPS trajectories to TUM"
  if ! conda run -n aria python "$PREPARE_EVO" \
      --orb "f_${result_name}.txt" \
      --mps "$mps_csv" \
      --calib "$mps_calib" \
      --out "$eval_dir"; then
    echo "[FAIL] evo preparation failed: $seq_base"
    failed=$((failed + 1))
    continue
  fi

  echo "[4/4] Generate single PDF evo report"
  if ! conda run -n aria python "$REPORT_EVO" \
      --dir "$eval_dir" \
      --title "$seq_base" \
      --pdf-name "$report_pdf" \
      --clean-old; then
    echo "[FAIL] report generation failed: $seq_base"
    failed=$((failed + 1))
    continue
  fi

  echo "[OK] $seq_base"
  echo "     report: ${eval_dir}/${report_pdf}"
  echo "     metrics: ${eval_dir}/metrics.csv"
  processed=$((processed + 1))
done < <(find_sequence_dirs)

echo
echo "============================================================"
echo "Done. processed=$processed failed=$failed"
echo "Reports:"
find "evaluation" -path "evaluation/${PREFIX}_*_mono/${PREFIX}_*_mono_report.pdf" -type f | sort || true

if [[ $failed -ne 0 ]]; then
  exit 2
fi
