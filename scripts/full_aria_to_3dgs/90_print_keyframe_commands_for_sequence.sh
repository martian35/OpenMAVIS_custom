#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/pipeline_config.sh"

usage() {
  echo "Usage: $0 SEQ"
  exit 1
}

[[ $# -eq 1 ]] || usage

set_seq_paths "$1" "30000_keyframe"
RUN_NAME="${DEFAULT_RUN_NAME}"

cat <<EOF
cd ${OPENMAVIS_ROOT}

# 1. input check
./scripts/full_aria_to_3dgs/00_check_inputs.sh ${SEQ}

# 2. raw Aria -> OpenMAVIS stereo-fisheye dataset conversion
./scripts/full_aria_to_3dgs/10_convert_aria.sh ${SEQ} --skip-existing

# conversion overwrite version
./scripts/full_aria_to_3dgs/10_convert_aria.sh ${SEQ} --overwrite

# 3. OpenMAVIS SLAM execution, viewer off by default
./scripts/full_aria_to_3dgs/20_run_slam.sh ${SEQ} --no-viewer

# viewer on version
./scripts/full_aria_to_3dgs/20_run_slam.sh ${SEQ} --viewer

# if you want a separate trajectory/export namespace, change run-name
./scripts/full_aria_to_3dgs/20_run_slam.sh ${SEQ} --viewer --run-name ${RUN_NAME}_gs

# 4. evo evaluation
./scripts/full_aria_to_3dgs/30_eval_slam.sh ${SEQ}

# alternate run-name evaluation
./scripts/full_aria_to_3dgs/30_eval_slam.sh ${SEQ} --run-name ${RUN_NAME}_gs

# 5. ORB export confirmation
ORB_EXPORT_DIR=${ORB_EXPORT_DIR}
ls -lah "\$ORB_EXPORT_DIR"
cat "\$ORB_EXPORT_DIR/export_summary.txt"

# 6. keyframe RGB 3DGS dataset generation
./scripts/full_aria_to_3dgs/50_build_rgb_3dgs_dataset.sh ${SEQ}

# optional: full RGB stream variant using every 5th RGB frame with nearest raw-world full-frame pose
./scripts/full_aria_to_3dgs/50_build_rgb_3dgs_dataset.sh ${SEQ} --train_image_mode all --train_image_stride 5 --pose_match_tolerance_ms 30 --variant all_rgb_stride5

GS_DATA=${GS_DATA_DIR}
cat "\$GS_DATA/export_summary.txt"
ls -lah "\$GS_DATA/images" | head
head -n 5 "\$GS_DATA/sparse/0/cameras.txt"
head -n 10 "\$GS_DATA/sparse/0/images.txt"
head -n 5 "\$GS_DATA/sparse/0/points3D.txt"

# 7. keyframe visibility/sanity analysis
./scripts/full_aria_to_3dgs/53_analyze_3dgs_visibility.sh ${SEQ} --keyframe-only

# 8. optional 3DGS smoke training
./scripts/full_aria_to_3dgs/60_train_3dgs.sh \\
  ${SEQ} \\
  3000 \\
  smoke_keyframe \\
  --source-path ${GS_DATA_DIR}

# 9. 3DGS 30000 iteration training
./scripts/full_aria_to_3dgs/60_train_3dgs.sh \\
  ${SEQ} \\
  30000 \\
  30000_keyframe \\
  --source-path ${GS_DATA_DIR}
EOF
