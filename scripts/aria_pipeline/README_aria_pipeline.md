# Aria Pipeline

Legacy/experimental pipeline. For original-author-style evaluation, use `scripts/aria_original_style/`.

This pipeline converts a raw Aria VRS sequence into an OpenMAVIS-ready `Fisheye624` stereo-inertial dataset, runs OpenMAVIS, prepares TUM trajectories for `evo`, generates PNG visualizations, and builds an HTML/PDF report.

## Environment

Conversion environment:

```bash
conda create -y -n openmavis-aria python=3.10
conda run -n openmavis-aria python -m pip install --upgrade pip
conda run -n openmavis-aria python -m pip install "projectaria-tools[all]" opencv-python numpy scipy tqdm pyyaml
```

Evaluation environment:

```bash
conda create -y -n openmavis-evo python=3.10
conda run -n openmavis-evo python -m pip install --upgrade pip
conda run -n openmavis-evo python -m pip install evo pandas numpy matplotlib scipy
```

## Quick start

```bash
cd /home/donghwi/Desktop/OpenMAVIS_custom

./scripts/aria_pipeline/00_check_aria_inputs.sh 0227_snu_floor2_1
./scripts/aria_pipeline/10_convert_aria_fisheye.sh 0227_snu_floor2_1
./scripts/aria_pipeline/20_run_openmavis_aria.sh 0227_snu_floor2_1
./scripts/aria_pipeline/30_prepare_evo_aria.sh 0227_snu_floor2_1
conda run -n openmavis-evo ./scripts/aria_pipeline/40_eval_aria_evo.sh 0227_snu_floor2_1
conda run -n openmavis-evo ./scripts/aria_pipeline/50_make_evo_report.sh 0227_snu_floor2_1
```

## One-shot

```bash
./scripts/aria_pipeline/90_run_all_aria.sh 0227_snu_floor2_1
```

If the converted dataset already exists and you only want the evo stages inside the evo env:

```bash
conda run -n openmavis-evo ./scripts/aria_pipeline/90_run_all_aria.sh 0227_snu_floor2_1 --skip-convert
```

## Scripts

Input check:

```bash
./scripts/aria_pipeline/00_check_aria_inputs.sh 0227_snu_floor2_1
```

Convert raw VRS to OpenMAVIS-ready fisheye dataset:

```bash
./scripts/aria_pipeline/10_convert_aria_fisheye.sh 0227_snu_floor2_1
```

Run SLAM only:

```bash
./scripts/aria_pipeline/20_run_openmavis_aria.sh 0227_snu_floor2_1
```

Prepare TUM trajectories for evo:

```bash
./scripts/aria_pipeline/30_prepare_evo_aria.sh 0227_snu_floor2_1
```

This wrapper uses the existing repository tool `tools/aria_evo_prepare.py` as the default source of truth for Aria MPS trajectory conversion.

Run evo evaluation and PNG visualization generation:

```bash
conda run -n openmavis-evo ./scripts/aria_pipeline/40_eval_aria_evo.sh 0227_snu_floor2_1
```

Generate HTML/PDF report:

```bash
conda run -n openmavis-evo ./scripts/aria_pipeline/50_make_evo_report.sh 0227_snu_floor2_1
```

Run the full pipeline:

```bash
./scripts/aria_pipeline/90_run_all_aria.sh 0227_snu_floor2_1
```

Useful options:

```bash
./scripts/aria_pipeline/10_convert_aria_fisheye.sh 0227_snu_floor2_1 --skip-existing
./scripts/aria_pipeline/10_convert_aria_fisheye.sh 0227_snu_floor2_1 --overwrite
./scripts/aria_pipeline/90_run_all_aria.sh 0227_snu_floor2_1 --skip-eval
./scripts/aria_pipeline/90_run_all_aria.sh 0227_snu_floor2_1 --skip-report
./scripts/aria_pipeline/90_run_all_aria.sh 0227_snu_floor2_1 --overwrite-convert
```

## Output layout

Logs:

```text
logs/aria_pipeline/${SEQ}/
  check.log
  convert.log
  run_openmavis.log
  prepare_evo.log
  eval_evo.log
  make_report.log
```

Results:

```text
results/aria_pipeline/${SEQ}/
  openmavis/
    f_aria_${SEQ}.txt
    kf_aria_${SEQ}.txt
    run_openmavis.log
    run_summary.txt
    backup_YYYYmmdd_HHMMSS/

  evo/
    estimated_f.tum
    estimated_kf.tum
    groundtruth_mps.tum
    conversion_summary.txt
    ape_translation_f.zip
    ape_translation_f.txt
    ape_rotation_f.zip
    ape_rotation_f.txt
    rpe_translation_f.zip
    rpe_translation_f.txt
    rpe_rotation_f.zip
    rpe_rotation_f.txt
    trajectory_plot_f_xy.png
    trajectory_plot_f_xz.png
    trajectory_plot_f_yz.png
    trajectory_plot_f_xyz.png
    ape_translation_f_map.png
    ape_rotation_f_map.png
    rpe_translation_f_map.png
    rpe_rotation_f_map.png
    evo_summary.csv

  report/
    aria_${SEQ}_evo_report.html
    aria_${SEQ}_evo_report.pdf
```

## Main files to open

```text
results/aria_pipeline/${SEQ}/report/aria_${SEQ}_evo_report.html
results/aria_pipeline/${SEQ}/evo/trajectory_plot_f_xy.png
results/aria_pipeline/${SEQ}/evo/ape_translation_f_map.png
results/aria_pipeline/${SEQ}/evo/evo_summary.csv
```

## Success criteria

- `Aria.yaml` contains `Camera.type: "Fisheye624"`
- `New Map created with N points` appears with `N > 0`
- `f_aria_${SEQ}.txt` and `kf_aria_${SEQ}.txt` are created
- `results/aria_pipeline/${SEQ}/evo/evo_summary.csv` is created
- trajectory comparison PNGs are generated
- the HTML report is generated

## Notes

- Tracking resets may still happen. The pipeline stores summaries instead of assuming a perfect run.
- `evo` comparisons are run with `--align`, so GT and estimated frames are rigidly aligned at evaluation time.
- GT and estimated frames may differ before alignment. The reported metrics are alignment-based.
- If `evo` is not installed, conversion and SLAM can still run. Only the evaluation step will stop.

## Deprecated

`scripts/aria_pipeline/prepare_evo_aria.py` is deprecated.

Default prepare uses `tools/aria_evo_prepare.py` through `scripts/aria_pipeline/30_prepare_evo_aria.sh`.
