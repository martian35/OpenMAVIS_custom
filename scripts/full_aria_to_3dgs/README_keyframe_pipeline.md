# Keyframe-Only Aria SLAM-GS Pipeline

This document describes the stable, verified pipeline for:

1. raw Aria data
2. OpenMAVIS stereo-inertial SLAM
3. ORB export
4. keyframe-timestamp RGB 3DGS dataset generation
5. optional vanilla 3DGS training

This README intentionally does **not** cover:
- MPS full pose experiments
- MPS visible-filtered experiments
- colored `points3D` experiments

## Purpose

Use the existing, validated keyframe-only path first.

For sequence `<SEQ>`:

- raw data:
  - `/home/donghwi/Desktop/aria_data/<SEQ>`
- converted OpenMAVIS dataset:
  - `/home/donghwi/Desktop/OpenMAVIS_custom/datasets/aria_<SEQ>_stereo_aria_fisheye`
- SLAM run name:
  - `aria_<SEQ>_stereo_aria_fisheye_inertial`
- evaluation:
  - `/home/donghwi/Desktop/OpenMAVIS_custom/evaluation/aria_<SEQ>_stereo_aria_fisheye`
- ORB export:
  - `/home/donghwi/Desktop/orb_gs_bridge/runs/<SEQ>/orb_export`
- keyframe RGB 3DGS dataset:
  - `/home/donghwi/Desktop/orb_gs_bridge/3dgs_data/<SEQ>`
- full 3DGS output:
  - `/home/donghwi/Desktop/orb_gs_bridge/3dgs_output/<SEQ>_30000_keyframe`

## Sequence list

List all detected Aria sequences and their current status:

```bash
cd /home/donghwi/Desktop/OpenMAVIS_custom
./scripts/full_aria_to_3dgs/05_list_aria_sequences.sh
```

## Standard sequence workflow

Print commands for one sequence without executing them:

```bash
./scripts/full_aria_to_3dgs/90_print_keyframe_commands_for_sequence.sh 0227_snu_floor2_1
```

Run the stable pipeline until the keyframe RGB 3DGS dataset is ready:

```bash
./scripts/full_aria_to_3dgs/92_run_keyframe_until_gs_dataset.sh 0227_snu_floor2_1 --no-viewer --skip-existing
```

Then run 3DGS manually.

## Step-by-step commands

```bash
cd /home/donghwi/Desktop/OpenMAVIS_custom

./scripts/full_aria_to_3dgs/00_check_inputs.sh <SEQ>
./scripts/full_aria_to_3dgs/10_convert_aria.sh <SEQ> --skip-existing
./scripts/full_aria_to_3dgs/20_run_slam.sh <SEQ> --no-viewer
./scripts/full_aria_to_3dgs/30_eval_slam.sh <SEQ>
./scripts/full_aria_to_3dgs/40_export_orb_for_3dgs.sh <SEQ>
./scripts/full_aria_to_3dgs/50_build_rgb_3dgs_dataset.sh <SEQ>
./scripts/full_aria_to_3dgs/53_analyze_3dgs_visibility.sh <SEQ> --keyframe-only
```

## Output protection

- Converted dataset is not overwritten unless you pass `--overwrite` to:
  - `10_convert_aria.sh`
- Existing SLAM trajectory is protected by run name:
  - `20_run_slam.sh` stops if `f_<RUN_NAME>.txt` or `kf_<RUN_NAME>.txt` already exists.
- Existing 3DGS dataset is protected:
  - `50_build_rgb_3dgs_dataset.sh` stops if `/home/donghwi/Desktop/orb_gs_bridge/3dgs_data/<SEQ>` already exists.
- Existing 3DGS output is protected:
  - `60_train_3dgs.sh` stops unless `--overwrite` is given.

## Changing run name

If you want a separate SLAM run without touching existing trajectories:

```bash
./scripts/full_aria_to_3dgs/20_run_slam.sh <SEQ> --viewer --run-name aria_<SEQ>_stereo_aria_fisheye_inertial_gs
./scripts/full_aria_to_3dgs/30_eval_slam.sh <SEQ> --run-name aria_<SEQ>_stereo_aria_fisheye_inertial_gs
./scripts/full_aria_to_3dgs/40_export_orb_for_3dgs.sh <SEQ> --run-name aria_<SEQ>_stereo_aria_fisheye_inertial_gs
```

Note:
- `50_build_rgb_3dgs_dataset.sh` uses the default ORB export directory convention under `runs/<SEQ>/orb_export`.
- If you want multiple ORB export variants for the same sequence, you should move/rename the export directory first or add a separate sequence namespace.

## Smoke vs full training

Smoke training:

```bash
./scripts/full_aria_to_3dgs/60_train_3dgs.sh \
  <SEQ> \
  3000 \
  smoke_keyframe \
  --source-path /home/donghwi/Desktop/orb_gs_bridge/3dgs_data/<SEQ>
```

Full training:

```bash
./scripts/full_aria_to_3dgs/60_train_3dgs.sh \
  <SEQ> \
  30000 \
  30000_keyframe \
  --source-path /home/donghwi/Desktop/orb_gs_bridge/3dgs_data/<SEQ>
```

## Logs

OpenMAVIS pipeline logs:

```text
/home/donghwi/Desktop/OpenMAVIS_custom/logs/full_aria_to_3dgs/<SEQ>/
```

3DGS train logs:

```text
/home/donghwi/Desktop/orb_gs_bridge/logs/3dgs_train/<SEQ>/
```

## Typical result locations

```text
/home/donghwi/Desktop/OpenMAVIS_custom/datasets/aria_<SEQ>_stereo_aria_fisheye
/home/donghwi/Desktop/OpenMAVIS_custom/evaluation/aria_<SEQ>_stereo_aria_fisheye
/home/donghwi/Desktop/orb_gs_bridge/runs/<SEQ>/orb_export
/home/donghwi/Desktop/orb_gs_bridge/3dgs_data/<SEQ>
/home/donghwi/Desktop/orb_gs_bridge/3dgs_output/<SEQ>_30000_keyframe
```

## Troubleshooting

- Missing `Aria.yaml`
  - conversion did not complete successfully
- Missing `f_*.txt`
  - SLAM run failed or run-name mismatch
- Missing `orb.tum`
  - `30_eval_slam.sh` did not complete
- `Pangolin X11: Failed to create an OpenGL context`
  - viewer/environment issue; retry with `--no-viewer`
- `simple_knn` / `CUDA_HOME` / `nvcc` issues
  - these affect 3DGS training, not OpenMAVIS SLAM

## Useful helpers

List all sequences:

```bash
./scripts/full_aria_to_3dgs/05_list_aria_sequences.sh
```

Print commands for one sequence:

```bash
./scripts/full_aria_to_3dgs/90_print_keyframe_commands_for_sequence.sh 0416_301-1253-2_rot
```

Print commands for every sequence:

```bash
./scripts/full_aria_to_3dgs/91_print_keyframe_commands_for_all.sh
```
