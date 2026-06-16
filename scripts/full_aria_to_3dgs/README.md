# Raw Aria -> OpenMAVIS SLAM -> evo Evaluation -> RGB 3DGS Pipeline

## Overview
This pipeline starts from raw Project Aria VRS data and goes through:

1. Aria VRS -> OpenMAVIS EuRoC-style stereo-inertial dataset
2. OpenMAVIS stereo-inertial SLAM
3. evo preparation + single-sequence report
4. ORB keyframe/map-point/observation export
5. RGB COLMAP-style dataset export for vanilla 3D Gaussian Splatting
6. Gaussian Splatting training

The wrappers in this directory are intentionally thin. They reuse the already validated tools and scripts in this repo instead of duplicating logic.

## Directory Layout
- OpenMAVIS repo:
  - `/home/donghwi/Desktop/OpenMAVIS_custom`
- Gaussian Splatting repo:
  - `/home/donghwi/Desktop/gaussian-splatting`
- Raw Aria data:
  - `/home/donghwi/Desktop/aria_data`
- ORB-GS bridge root:
  - `/home/donghwi/Desktop/orb_gs_bridge`

For a sequence `SEQ`:
- raw data:
  - `${ARIA_RAW_ROOT}/${SEQ}`
- converted OpenMAVIS dataset:
  - `${OPENMAVIS_ROOT}/datasets/aria_${SEQ}_stereo_aria_fisheye`
- SLAM evaluation:
  - `${OPENMAVIS_ROOT}/evaluation/aria_${SEQ}_stereo_aria_fisheye`
- ORB export:
  - `${BRIDGE_ROOT}/runs/${SEQ}/orb_export`
- RGB 3DGS dataset:
  - `${BRIDGE_ROOT}/3dgs_data/${SEQ}`
- 3DGS output:
  - `${BRIDGE_ROOT}/3dgs_output/${SEQ}_${SUFFIX}`

## Conda Environments
- `openmavis-aria`
  - used for Aria conversion and Aria/Python export tools
- `openmavis-evo`
  - used for evo evaluation/report generation
- `gaussian_splatting_cuda`
  - used for vanilla 3DGS training

## Viewer Behavior
- Default is `viewer off`.
- Recommended default:
  - `--no-viewer`
- If you want to inspect Pangolin:
  - use `--viewer`
- If viewer fails with:
  - `Pangolin X11: Failed to create an OpenGL context`
  - `GLXBadFBConfig`
  check:
  - `nvidia-smi`
  - driver/library mismatch
  - Wayland vs Xorg session

## Step-by-Step Commands
```bash
cd /home/donghwi/Desktop/OpenMAVIS_custom

./scripts/full_aria_to_3dgs/00_check_inputs.sh 0416_301-1253-2_rot
./scripts/full_aria_to_3dgs/10_convert_aria.sh 0416_301-1253-2_rot --skip-existing
./scripts/full_aria_to_3dgs/20_run_slam.sh 0416_301-1253-2_rot --no-viewer
./scripts/full_aria_to_3dgs/30_eval_slam.sh 0416_301-1253-2_rot
./scripts/full_aria_to_3dgs/40_export_orb_for_3dgs.sh 0416_301-1253-2_rot
./scripts/full_aria_to_3dgs/50_build_rgb_3dgs_dataset.sh 0416_301-1253-2_rot
./scripts/full_aria_to_3dgs/60_train_3dgs.sh 0416_301-1253-2_rot 3000 smoke
```

## Training Image Selection for RGB 3DGS Dataset Export
`50_build_rgb_3dgs_dataset.sh` defaults to the validated keyframe-only behavior. No existing command needs to change.

Available options:
- `--train_image_mode keyframe`
  - default; exports one RGB training image per OpenMAVIS/ORB keyframe.
- `--train_image_mode all`
  - exports RGB frames sampled from the full RGB stream and assigns each image the nearest valid raw-world full-frame pose from `${ORB_EXPORT_DIR}/full_frames_raw_world.jsonl`.
- `--train_image_stride N`
  - default `1`; applies only to `all` mode and keeps every N-th RGB frame.
- `--pose_match_tolerance_ms MS`
  - default `20.0`; applies only to `all` mode.
  - if the nearest raw-world full-frame pose is farther than this tolerance, that RGB frame is skipped.
- `--variant NAME`
  - writes to `${BRIDGE_ROOT}/3dgs_data/${SEQ}_${NAME}` instead of overwriting the default keyframe dataset path.

Examples:
```bash
# Existing behavior: keyframes only
./scripts/full_aria_to_3dgs/50_build_rgb_3dgs_dataset.sh 0416_301-1253-2_rot

# Explicit keyframe mode
./scripts/full_aria_to_3dgs/50_build_rgb_3dgs_dataset.sh \
  0416_301-1253-2_rot \
  --train_image_mode keyframe

# All RGB frames with default pose tolerance
./scripts/full_aria_to_3dgs/50_build_rgb_3dgs_dataset.sh \
  0416_301-1253-2_rot \
  --train_image_mode all \
  --variant all_rgb

# All RGB frames with relaxed pose tolerance
./scripts/full_aria_to_3dgs/50_build_rgb_3dgs_dataset.sh \
  0416_301-1253-2_rot \
  --train_image_mode all \
  --pose_match_tolerance_ms 50 \
  --variant all_rgb_tol50

# All RGB frames subsampled by stride 5
./scripts/full_aria_to_3dgs/50_build_rgb_3dgs_dataset.sh \
  0416_301-1253-2_rot \
  --train_image_mode all \
  --train_image_stride 5 \
  --pose_match_tolerance_ms 30 \
  --variant all_rgb_stride5
```

The `all` mode preserves the existing RGB undistortion, PINHOLE intrinsics, Project Aria extrinsics, and OpenMAVIS scale convention. It does not use `f_*.txt`. Instead it requires `${ORB_EXPORT_DIR}/full_frames_raw_world.jsonl`, which is exported in the same raw ORB map world frame as `keyframes.jsonl` and `map_points.jsonl`. RGB frames whose nearest raw-world full-frame pose exceeds `--pose_match_tolerance_ms` are skipped instead of being assigned stale poses.

## One-Shot Wrapper
```bash
./scripts/full_aria_to_3dgs/90_run_all.sh 0416_301-1253-2_rot --skip-convert --no-viewer --iterations 3000 --suffix smoke
```

## Full Train Example
```bash
./scripts/full_aria_to_3dgs/60_train_3dgs.sh 0416_301-1253-2_rot 30000 30000
```

## Step Outputs
### 10_convert_aria.sh
- `${DATASET_DIR}/Aria.yaml`
- `${DATASET_DIR}/timestamps.txt`
- `${DATASET_DIR}/mav0/cam0/data`
- `${DATASET_DIR}/mav0/cam1/data`
- `${DATASET_DIR}/mav0/imu0/data.csv`

### 20_run_slam.sh
- `f_aria_${SEQ}_stereo_aria_fisheye_inertial.txt`
- `kf_aria_${SEQ}_stereo_aria_fisheye_inertial.txt`
- `${BRIDGE_ROOT}/runs/${SEQ}/orb_export/*`

### 30_eval_slam.sh
- `${EVAL_DIR}/orb.tum`
- `${EVAL_DIR}/mps_imu.tum`
- `${EVAL_DIR}/metrics.txt`
- `${EVAL_DIR}/metrics.csv`
- `${EVAL_DIR}/aria_${SEQ}_stereo_aria_fisheye_report.pdf`

### 40_export_orb_for_3dgs.sh
- `${ORB_EXPORT_DIR}/keyframes.jsonl`
- `${ORB_EXPORT_DIR}/map_points.jsonl`
- `${ORB_EXPORT_DIR}/observations.jsonl`
- `${ORB_EXPORT_DIR}/export_summary.txt`

### 50_build_rgb_3dgs_dataset.sh
- `${GS_DATA_DIR}/images/*.png`
- `${GS_DATA_DIR}/sparse/0/cameras.txt`
- `${GS_DATA_DIR}/sparse/0/images.txt`
- `${GS_DATA_DIR}/sparse/0/points3D.txt`
- `${GS_DATA_DIR}/export_summary.txt`
- `${GS_DATA_DIR}/rgb_match_summary.csv`

### 60_train_3dgs.sh
- `${BRIDGE_ROOT}/3dgs_output/${SEQ}_${SUFFIX}`
- training logs under:
  - `${BRIDGE_ROOT}/logs/3dgs_train/${SEQ}/`

## Validated Sequence
- `0416_301-1253-2_rot`

## Smoke 3DGS Success Record
- RGB images: `64`
- map points: `7178`
- `3000` iteration training completed successfully

## Troubleshooting
### missing Aria.yaml
- conversion did not finish correctly
- rerun step 10

### `f_*.txt` not found
- SLAM did not finish or run name does not match
- rerun step 20 and verify `RUN_NAME`

### `orb.tum` missing
- evo prepare failed
- rerun step 30 and check `closed_loop_trajectory.csv` / `online_calibration.jsonl`

### no matching timestamps in evo
- verify correct MPS file under `*/slam/closed_loop_trajectory.csv`

### Pangolin X11 failed
- retry with `--no-viewer`
- check NVIDIA/OpenGL environment

### `nvidia-smi` driver/library mismatch
- reboot first
- if needed, retry under Ubuntu on Xorg

### 3DGS `simple_knn` missing
- verify `PYTHONPATH=/home/donghwi/Desktop/gaussian-splatting/submodules/simple-knn:${PYTHONPATH}`
- verify `gaussian_splatting_cuda` env

### CUDA_HOME not set
- expected default:
  - `/usr/local/cuda-12.8`

## Notes
- These wrappers are designed to protect successful outputs by default.
- If a step already produced output, the wrapper usually stops unless an explicit overwrite/skip option exists.
- Step-by-step execution is the recommended mode. The `90_run_all.sh` wrapper exists for convenience, but debugging is much easier with per-step runs.


## Clean 3DGS Mapping Ablations
Use short dataset aliases and short experiment names before trying any floater regularizers.

Prepare clean dataset aliases:
```bash
./scripts/full_aria_to_3dgs/86_prepare_clean_3dgs_datasets.sh 0416_301-1253-2_rot --alias 0416 --dry-run
./scripts/full_aria_to_3dgs/86_prepare_clean_3dgs_datasets.sh 0416_301-1253-2_rot --alias 0416
```

Dry-run the mapping ablation commands:
```bash
./scripts/full_aria_to_3dgs/87_run_mapping_ablation.sh   --seq 0416_301-1253-2_rot   --alias 0416   --only base_s5,sh1_s5,dens_late_s5   --dry-run
```

Execute smoke experiments (3000 iters):
```bash
./scripts/full_aria_to_3dgs/87_run_mapping_ablation.sh   --seq 0416_301-1253-2_rot   --alias 0416   --iterations 3000   --only base_s5,sh1_s5,dens_late_s5   --execute
```

Execute a full 30000-iteration experiment set:
```bash
./scripts/full_aria_to_3dgs/87_run_mapping_ablation.sh   --seq 0416_301-1253-2_rot   --alias 0416   --iterations 30000   --only base_s5,sh1_s5,dens_late_s5   --execute
```

Analyze completed runs:
```bash
./scripts/full_aria_to_3dgs/88_analyze_mapping_ablation.sh   --seq 0416_301-1253-2_rot   --alias 0416   --only base_s5,sh1_s5,dens_late_s5   --dry-run
```

Output layout:
- clean datasets:
  - `/home/donghwi/Desktop/orb_gs_bridge/3dgs_data_clean/{alias}_*`
- models:
  - `/home/donghwi/Desktop/orb_gs_bridge/3dgs_runs/{alias}_{exp_name}`
- logs:
  - `/home/donghwi/Desktop/OpenMAVIS_custom/logs/3dgs_ablation/{alias}/`
- reports:
  - `/home/donghwi/Desktop/OpenMAVIS_custom/reports/3dgs_ablation/{alias}/`
- manifests:
  - `/home/donghwi/Desktop/OpenMAVIS_custom/manifests/3dgs_ablation/{alias}_{exp_name}.json`

## Optional Sparse ORB Depth Targets
Sparse ORB depth targets are an optional experiment path for:

- geometry consistency
- floater reduction
- reusing existing ORB/OpenMAVIS map points without changing the vanilla dataset export

Build sparse ORB depth targets:
```bash
./scripts/full_aria_to_3dgs/89_build_sparse_orb_depth_targets.sh   --seq 0416_301-1253-2_rot   --alias 0416   --dataset-alias 0416_s5   --output-name 0416_s5_orb_depth   --dry-run
```

Execute target generation:
```bash
./scripts/full_aria_to_3dgs/89_build_sparse_orb_depth_targets.sh   --seq 0416_301-1253-2_rot   --alias 0416   --dataset-alias 0416_s5   --output-name 0416_s5_orb_depth   --execute   --overwrite
```

Target format:
- metric depth: `sparse_depth/<image_stem>.npy`
- sparse mask: `sparse_mask/<image_stem>.npy`
- training converts metric depth to inverse depth before computing sparse depth loss

Vanilla baseline remains unchanged:
- `base_s5` does not use any sparse-depth flags
- sparse ORB depth supervision is activated only by explicit ablation configs

Sparse-depth smoke dry-runs:
```bash
./scripts/full_aria_to_3dgs/87_run_mapping_ablation.sh   --seq 0416_301-1253-2_rot   --alias 0416   --iterations 3000   --only orbdepth_weak_s5,orbdepth_s5,dens_sparse_orbdepth_s5   --dry-run
```

