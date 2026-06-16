# Aria Original-Style Pipeline

## Purpose

This pipeline follows the original author's execution style:

SLAM -> `tools/aria_evo_prepare.py` -> `tools/aria_evo_single_report.py`.

It keeps the converted Aria dataset in `datasets/`, runs OpenMAVIS from the repo root, and writes evaluation outputs into `evaluation/`.

## Quick start

```bash
cd /home/donghwi/Desktop/OpenMAVIS_custom

./scripts/aria_original_style/00_check.sh 0227_snu_floor2_1
./scripts/aria_original_style/10_convert.sh 0227_snu_floor2_1 --skip-existing
./scripts/aria_original_style/20_run_slam.sh 0227_snu_floor2_1
./scripts/aria_original_style/30_prepare_evo.sh 0227_snu_floor2_1
conda run -n openmavis-evo ./scripts/aria_original_style/40_make_report.sh 0227_snu_floor2_1
```

## Output

```text
evaluation/aria_0227_snu_floor2_1_stereo_aria_fisheye/
  orb.tum
  mps_imu.tum
  metrics.txt
  metrics.csv
  aria_0227_snu_floor2_1_stereo_aria_fisheye_report.pdf
  prepare_summary.txt
  run_summary.txt
  input/
    f_aria_0227_snu_floor2_1_stereo_aria_fisheye_inertial.txt
    kf_aria_0227_snu_floor2_1_stereo_aria_fisheye_inertial.txt
    slam.log
```

Repo-root trajectory outputs from SLAM:

```text
f_aria_0227_snu_floor2_1_stereo_aria_fisheye_inertial.txt
kf_aria_0227_snu_floor2_1_stereo_aria_fisheye_inertial.txt
```

## One shot

```bash
./scripts/aria_original_style/90_run_all.sh 0227_snu_floor2_1 --skip-convert
```

If report generation fails due to evo environment:

```bash
conda run -n openmavis-evo ./scripts/aria_original_style/40_make_report.sh 0227_snu_floor2_1
```

## Notes

- `10_convert.sh` uses `tools/aria_to_orbslam3_euroc.py` as the conversion source of truth.
- `30_prepare_evo.sh` uses `tools/aria_evo_prepare.py` as the prepare source of truth.
- In the current repo version, `tools/aria_evo_prepare.py` expects `online_calibration.jsonl` for `--calib`, even though older usage examples may show a dataset YAML path.
- `20_run_slam.sh` uses viewer on by default. Use `--no-viewer` to pass `0` as the last argument to `stereo_inertial_euroc`.
- `scripts/aria_pipeline/` is kept as a legacy/experimental path for comparison, but this directory is the preferred default.
