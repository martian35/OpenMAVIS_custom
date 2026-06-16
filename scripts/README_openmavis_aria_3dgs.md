# OpenMAVIS Aria 3DGS Training

## Preconditions
- OpenMAVIS export, reprojection test, and RGB 3DGS dataset export are already complete.
- Conda env `gaussian_splatting_cuda` exists.
- CUDA Toolkit `12.8` is installed at `/usr/local/cuda-12.8`.
- `simple_knn` requires this `PYTHONPATH` workaround:
  - `/home/donghwi/Desktop/gaussian-splatting/submodules/simple-knn`

## Smoke Train Success Record
- Sequence: `0416_301-1253-2_rot`
- Dataset: `/home/donghwi/Desktop/orb_gs_bridge/3dgs_data/0416_301-1253-2_rot`
- Cameras: `64`
- Initial points: `7178`
- `3000` iterations completed successfully

## Usage
```bash
cd /home/donghwi/Desktop/gaussian-splatting

./scripts/run_openmavis_aria_3dgs_train.sh 0416_301-1253-2_rot 30000 30000
./scripts/run_openmavis_aria_3dgs_train.sh 0416_301-1253-2_rot 7000 debug
./scripts/run_openmavis_aria_3dgs_train.sh 0416_301-1253-2_rot 30000 30000 --overwrite
./scripts/run_openmavis_aria_3dgs_train.sh 0416_301-1253-2_rot 30000 30000 -- --ip 127.0.0.1 --port 6009
```

Defaults:
- `ITERATIONS=30000`
- `OUTPUT_SUFFIX=iter${ITERATIONS}`
- default mode is `--progress`

## Progress Bar
- By default the wrapper runs in `--progress` mode.
- In this mode, the vanilla 3DGS `tqdm` progress bar is shown in the same terminal.
- Logs are still saved:
  - clean log: `train_...log`
  - raw terminal capture: `train_...raw.log`
- If you do not want live progress bar behavior, use:
```bash
./scripts/run_openmavis_aria_3dgs_train.sh 0416_301-1253-2_rot 30000 30000 --no-progress
```

## Internal Paths
- Gaussian repo:
  - `/home/donghwi/Desktop/gaussian-splatting`
- Bridge root:
  - `/home/donghwi/Desktop/orb_gs_bridge`
- Input dataset:
  - `/home/donghwi/Desktop/orb_gs_bridge/3dgs_data/${SEQ}`
- Output:
  - `/home/donghwi/Desktop/orb_gs_bridge/3dgs_output/${SEQ}_${OUTPUT_SUFFIX}`
- Logs:
  - `/home/donghwi/Desktop/orb_gs_bridge/logs/3dgs_train/${SEQ}/`

## 30000 Iteration Example
```bash
cd /home/donghwi/Desktop/gaussian-splatting
./scripts/run_openmavis_aria_3dgs_train.sh 0416_301-1253-2_rot 30000 30000
```

## What The Wrapper Sets
- `CUDA_HOME=/usr/local/cuda-12.8`
- `PATH=$CUDA_HOME/bin:$PATH`
- `LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH`
- `TORCH_CUDA_ARCH_LIST=8.6`
- `PYTHONPATH=/home/donghwi/Desktop/gaussian-splatting/submodules/simple-knn:$PYTHONPATH`

The wrapper activates conda with:
- `source "$(conda info --base)/etc/profile.d/conda.sh"`
- `conda activate gaussian_splatting_cuda`

## Output Checks
After training, the wrapper reports:
- output directory existence
- `point_cloud` existence
- latest `iteration_*` directory
- `cameras.json`
- `cfg_args`
- whether the log contains `Training complete`
- the `Number of points at initialisation` line

## Failure Checklist
- `nvidia-smi`
- `which nvcc`
- `nvcc --version`
- `python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"`
- `python -c "from simple_knn._C import distCUDA2"`
- `python -c "import diff_gaussian_rasterization"`
- `python -c "import plyfile"`
- dataset files:
  - `sparse/0/cameras.txt`
  - `sparse/0/images.txt`
  - `sparse/0/points3D.txt`
  - `images/*.png`

## Gaussian Count In Progress Bar
- The current `train.py` progress bar shows:
  - `Loss`
  - `Depth Loss`
- It does **not** currently show Gaussian count in the postfix.
- If you want:
  - `Gaussians=<count>`
  in the tqdm line, that would require a small display-only patch in `train.py`.
