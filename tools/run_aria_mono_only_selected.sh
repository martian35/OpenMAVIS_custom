#!/usr/bin/env bash
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

VOCAB="./Vocabulary/ORBvoc.txt"
SLAM_BIN="./Examples/Monocular/mono_euroc"
PREPARE_EVO="tools/aria_evo_prepare.py"
REPORT_EVO="tools/aria_evo_single_report.py"

# label|converted_orbslam_dataset|original_aria_sequence_with_mps
TARGETS=(
  "aria_301_12F|datasets/aria_301_12F_mono|/home/wosas/Desktop/26-1_RPM/Datas/CustomData/0203_301-12F/301_12F"
  "aria_301_1253|datasets/aria_301_1253_mono|/home/wosas/Desktop/26-1_RPM/Datas/CustomData/0203_301-12F/301_1253"
  "aria_0416_301_12F|datasets/aria_0416_0416_301_12F_mono|/home/wosas/Desktop/26-1_RPM/Datas/CustomData/0416_Data/0416_301-12F"
  "aria_0416_301_1253|datasets/aria_0416_0416_301_1253_mono|/home/wosas/Desktop/26-1_RPM/Datas/CustomData/0416_Data/0416_301-1253"
)

echo "Repository : $REPO_DIR"
echo "Mode       : ORB-SLAM3 monocular only"
echo

processed=0
failed=0

for item in "${TARGETS[@]}"; do
  IFS="|" read -r label dataset_dir source_dir <<<"$item"
  result_name="${label}_mono_only"
  eval_dir="evaluation/${result_name}"
  slam_log="${eval_dir}/slam.log"
  report_pdf="${result_name}_report.pdf"

  echo "============================================================"
  echo "[SEQ] $label"
  echo "  Dataset: $dataset_dir"
  echo "  Source : $source_dir"
  echo "  Eval   : $eval_dir"

  if [[ ! -d "$dataset_dir" ]]; then
    echo "[FAIL] converted dataset does not exist: $dataset_dir"
    failed=$((failed + 1))
    continue
  fi
  if [[ ! -f "${dataset_dir}/Aria.yaml" || ! -f "${dataset_dir}/timestamps.txt" ]]; then
    echo "[FAIL] missing Aria.yaml or timestamps.txt in $dataset_dir"
    failed=$((failed + 1))
    continue
  fi
  if [[ ! -d "$source_dir" ]]; then
    echo "[FAIL] source sequence does not exist: $source_dir"
    failed=$((failed + 1))
    continue
  fi

  mps_csv="$(find "$source_dir" -path '*/slam/closed_loop_trajectory.csv' -type f | sort | head -n 1)"
  mps_calib="$(find "$source_dir" -path '*/slam/online_calibration.jsonl' -type f | sort | head -n 1)"
  if [[ -z "$mps_csv" || -z "$mps_calib" ]]; then
    echo "[FAIL] missing MPS closed_loop_trajectory.csv or online_calibration.jsonl"
    failed=$((failed + 1))
    continue
  fi

  mkdir -p "$eval_dir"

  echo "[1/3] Run ORB-SLAM3 monocular without viewer"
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

  echo "[2/3] Convert ORB/MPS trajectories to TUM"
  if ! conda run -n aria python "$PREPARE_EVO" \
      --orb "f_${result_name}.txt" \
      --mps "$mps_csv" \
      --calib "$mps_calib" \
      --out "$eval_dir"; then
    echo "[FAIL] evo preparation failed: $label"
    failed=$((failed + 1))
    continue
  fi

  echo "[3/3] Generate single PDF evo report"
  if ! conda run -n aria python "$REPORT_EVO" \
      --dir "$eval_dir" \
      --title "$label mono-only" \
      --pdf-name "$report_pdf" \
      --clean-old; then
    echo "[FAIL] report generation failed: $label"
    failed=$((failed + 1))
    continue
  fi

  echo "[OK] $label"
  echo "     report: ${eval_dir}/${report_pdf}"
  echo "     metrics: ${eval_dir}/metrics.csv"
  processed=$((processed + 1))
done

echo
echo "============================================================"
echo "Done. processed=$processed failed=$failed"
echo "Reports:"
find "evaluation" -maxdepth 2 -name "*_mono_only_report.pdf" -type f | sort || true

if [[ $failed -ne 0 ]]; then
  exit 2
fi
