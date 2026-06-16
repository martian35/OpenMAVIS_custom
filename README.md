# OpenMAVIS Custom Aria-to-3DGS Pipeline

## Overview
This repository contains a custom OpenMAVIS / ORB-SLAM based pipeline for turning Project Aria recordings into 3D Gaussian Splatting training datasets and reproducible mapping ablation experiments.

The main workflow is:
- Aria Glass raw data and calibration ingestion
- OpenMAVIS / ORB-SLAM stereo-inertial tracking
- raw ORB world export for keyframes, map points, observations, and full-frame poses
- COLMAP-style 3DGS dataset generation
- clean dataset aliases, ablation runners, and analysis tools
- downstream training in a modified gaussian-splatting fork

## Pipeline Summary
The pipeline is organized around the following artifacts:
- Aria VRS input
- OpenMAVIS / ORB-SLAM tracking output
- `keyframes.jsonl`
- `map_points.jsonl`
- `observations.jsonl`
- `full_frames_raw_world.jsonl`
- COLMAP-style 3DGS dataset export
- 3DGS training via the modified gaussian-splatting fork

The repository contains the C++ export changes, Python conversion utilities, dataset preparation scripts, consistency checks, ablation runners, and post-training analysis tools.

## Important Raw-World Convention
The only valid world frame for all-frame 3DGS export in this workflow is the raw ORB map world frame.

Use:
- `keyframes.jsonl`
- `map_points.jsonl`
- `observations.jsonl`
- `full_frames_raw_world.jsonl`

Do **not** use `f_*.txt` as a 3DGS camera pose source. That trajectory may be written in a normalized trajectory frame and is not guaranteed to match the exported ORB map points.

## Main Scripts
The main pipeline entrypoints live under `scripts/full_aria_to_3dgs/`:
- `50_build_rgb_3dgs_dataset.sh`
- `86_prepare_clean_3dgs_datasets.sh`
- `87_run_mapping_ablation.sh`
- `88_analyze_mapping_ablation.sh`
- `89_build_sparse_orb_depth_targets.sh`
- `90_select_3dgs_frames.sh`
- `check_3dgs_pipeline_consistency.sh`
- `check_vanilla_pipeline_regression.sh`

The repository also includes supporting tools under `tools/` for:
- raw-world RGB 3DGS export
- sparse ORB depth target generation
- frame quality and pose uncertainty analysis
- floater analysis and pruning
- frame selection

## Main Experiments
The current clean ablation naming follows short experiment aliases such as:
- `base_s5`
- `dens_sparse_s5`
- `dens_sparse_orbdepth_s5`
- `dens_sparse_orbdepth_full_lazy`
- `dens_sparse_sel800`
- `dens_sparse_orbdepth_sel800`

These are configured through TSV experiment lists and executed through the ablation runner scripts.

## Dependency on Modified gaussian-splatting
This repository depends on a separate modified gaussian-splatting fork:

- `git@github.com:martian35/gaussian-splatting-custom.git`

That fork contains:
- opt-in sparse ORB depth supervision
- lazy camera loading for large RGB datasets
- training-side support required by the OpenMAVIS Aria pipeline

## Data Warning
Raw Aria recordings and generated outputs are intentionally not included in this repository.

Not included:
- raw VRS data
- generated 3DGS datasets
- generated sparse depth targets
- trained models
- rendered outputs
- logs and reports

Users must provide their own data and generated artifacts locally.

## License and Upstream Attribution
This repository is based on OpenMAVIS / ORB-SLAM3 and retains upstream license files.

Please keep the upstream license and attribution files intact. This repository does not change upstream licensing terms. Review licensing carefully before any redistribution or commercial use.
