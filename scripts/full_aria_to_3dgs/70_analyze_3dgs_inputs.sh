#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/pipeline_config.sh"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 SEQ"
  exit 1
fi

set_seq_paths "$1"
ANALYSIS_DIR="${BRIDGE_ROOT}/analysis/${SEQ}"
GS_OUTPUT_ROOT="${BRIDGE_ROOT}/3dgs_output"
LOG_FILE="${FULL_LOG_DIR}/70_analyze_3dgs_inputs.log"
mkdir -p "${ANALYSIS_DIR}"
exec > >(tee "${LOG_FILE}") 2>&1

for path in \
  "${ORB_EXPORT_DIR}/keyframes.jsonl" \
  "${ORB_EXPORT_DIR}/map_points.jsonl" \
  "${ORB_EXPORT_DIR}/observations.jsonl" \
  "${GS_DATA_DIR}/sparse/0/cameras.txt" \
  "${GS_DATA_DIR}/sparse/0/images.txt" \
  "${GS_DATA_DIR}/sparse/0/points3D.txt" \
  "${GS_DATA_DIR}/rgb_match_summary.csv"
do
  require_file "${path}"
done
require_dir "${GS_DATA_DIR}/images"

python3 - <<PY
from pathlib import Path
import csv, json, math, statistics

seq = ${SEQ@Q}
orb_export = Path(${ORB_EXPORT_DIR@Q})
gs_data = Path(${GS_DATA_DIR@Q})
analysis = Path(${ANALYSIS_DIR@Q})
analysis.mkdir(parents=True, exist_ok=True)

def count_jsonl(path: Path):
    c = 0
    first = None
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                c += 1
                if first is None:
                    first = json.loads(line)
    return c, first

kf_count, first_kf = count_jsonl(orb_export / "keyframes.jsonl")
mp_count, _ = count_jsonl(orb_export / "map_points.jsonl")
obs_count, _ = count_jsonl(orb_export / "observations.jsonl")
export_summary = (orb_export / "export_summary.txt").read_text(encoding="utf-8")

images = sorted((gs_data / "images").glob("*.png"))
img_count = len(images)

cam_txt = (gs_data / "sparse/0/cameras.txt").read_text(encoding="utf-8")

image_rows = []
with (gs_data / "sparse/0/images.txt").open("r", encoding="utf-8") as f:
    lines = [line.rstrip("\\n") for line in f]
idx = 0
while idx < len(lines):
    line = lines[idx].strip()
    idx += 1
    if not line or line.startswith("#"):
        continue
    parts = line.split()
    if len(parts) >= 10:
        image_rows.append(parts)
    if idx < len(lines):
        idx += 1

img_pose_count = len(image_rows)
qnorm = []
translations = []
camera_centers = []
for p in image_rows:
    qw, qx, qy, qz = map(float, p[1:5])
    tx, ty, tz = map(float, p[5:8])
    qnorm.append((qw*qw + qx*qx + qy*qy + qz*qz) ** 0.5)
    translations.append((tx, ty, tz))
    # T_cw -> camera center C = -R^T t
    qw, qx, qy, qz = [x / qnorm[-1] for x in (qw, qx, qy, qz)]
    R = [
        [1 - 2*(qy*qy + qz*qz), 2*(qx*qy - qz*qw), 2*(qx*qz + qy*qw)],
        [2*(qx*qy + qz*qw), 1 - 2*(qx*qx + qz*qz), 2*(qy*qz - qx*qw)],
        [2*(qx*qz - qy*qw), 2*(qy*qz + qx*qw), 1 - 2*(qx*qx + qy*qy)],
    ]
    cx = -(R[0][0]*tx + R[1][0]*ty + R[2][0]*tz)
    cy = -(R[0][1]*tx + R[1][1]*ty + R[2][1]*tz)
    cz = -(R[0][2]*tx + R[1][2]*ty + R[2][2]*tz)
    camera_centers.append((int(p[0]), p[9], cx, cy, cz))

points = []
colors = set()
with (gs_data / "sparse/0/points3D.txt").open("r", encoding="utf-8") as f:
    for line in f:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        x, y, z = map(float, parts[1:4])
        rgb = tuple(map(int, parts[4:7]))
        points.append((int(parts[0]), x, y, z))
        colors.add(rgb)

dt_rows = []
with (gs_data / "rgb_match_summary.csv").open("r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        dt_rows.append(row)
dts = [float(r["dt_ms"]) for r in dt_rows]

hist_bins = [0, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50]
hist = []
for i in range(len(hist_bins)-1):
    lo, hi = hist_bins[i], hist_bins[i+1]
    hist.append((lo, hi, sum(lo <= d < hi for d in dts)))
hist.append((50, float("inf"), sum(d >= 50 for d in dts)))

with (analysis / "camera_centers_xyz.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["image_id", "image_name", "cx", "cy", "cz"])
    writer.writerows(camera_centers)

if points:
    xs = [p[1] for p in points]
    ys = [p[2] for p in points]
    zs = [p[3] for p in points]
    bbox_lines = [
        f"point_count: {len(points)}",
        f"x_min: {min(xs):.9f}",
        f"x_max: {max(xs):.9f}",
        f"y_min: {min(ys):.9f}",
        f"y_max: {max(ys):.9f}",
        f"z_min: {min(zs):.9f}",
        f"z_max: {max(zs):.9f}",
    ]
else:
    bbox_lines = ["point_count: 0"]
(analysis / "point_bbox_summary.txt").write_text("\\n".join(bbox_lines) + "\\n", encoding="utf-8")

with (analysis / "rgb_match_dt_histogram.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["dt_ms_lo", "dt_ms_hi", "count"])
    for lo, hi, count in hist:
        writer.writerow([lo, hi, count])

summary_lines = [
    f"sequence: {seq}",
    f"orb_export_dir: {orb_export}",
    f"gs_data_dir: {gs_data}",
    f"keyframes_jsonl_count: {kf_count}",
    f"map_points_jsonl_count: {mp_count}",
    f"observations_jsonl_count: {obs_count}",
    "",
    "export_summary.txt:",
    export_summary.rstrip(),
    "",
    f"gs_images_count: {img_count}",
    f"images_txt_pose_count: {img_pose_count}",
    f"points3D_count: {len(points)}",
    f"points3D_constant_color: {'yes' if len(colors) == 1 else 'no'}",
    f"points3D_unique_color_count: {len(colors)}",
    f"points3D_color_sample: {sorted(colors)[:5]}",
    "",
    f"quaternion_norm_min: {min(qnorm):.12f}" if qnorm else "quaternion_norm_min: n/a",
    f"quaternion_norm_max: {max(qnorm):.12f}" if qnorm else "quaternion_norm_max: n/a",
    f"translation_x_min: {min(t[0] for t in translations):.9f}" if translations else "translation_x_min: n/a",
    f"translation_x_max: {max(t[0] for t in translations):.9f}" if translations else "translation_x_max: n/a",
    f"translation_y_min: {min(t[1] for t in translations):.9f}" if translations else "translation_y_min: n/a",
    f"translation_y_max: {max(t[1] for t in translations):.9f}" if translations else "translation_y_max: n/a",
    f"translation_z_min: {min(t[2] for t in translations):.9f}" if translations else "translation_z_min: n/a",
    f"translation_z_max: {max(t[2] for t in translations):.9f}" if translations else "translation_z_max: n/a",
    "",
    f"rgb_match_mean_dt_ms: {sum(dts)/len(dts):.9f}" if dts else "rgb_match_mean_dt_ms: n/a",
    f"rgb_match_max_dt_ms: {max(dts):.9f}" if dts else "rgb_match_max_dt_ms: n/a",
    "",
    "cameras.txt:",
    cam_txt.rstrip(),
    "",
    "point_bbox_summary:",
    *bbox_lines,
]

(analysis / "3dgs_input_summary.txt").write_text("\\n".join(summary_lines) + "\\n", encoding="utf-8")
print("\\n".join(summary_lines))
PY

conda run -n "${ARIA_ENV}" python "${OPENMAVIS_ROOT}/tools/check_openmavis_rgb_projection_sanity.py" \
  --export-dir "${ORB_EXPORT_DIR}" \
  --gs-data "${GS_DATA_DIR}" \
  --out-dir "${ANALYSIS_DIR}" \
  --make-overlays

echo
echo "3DGS output inspection:"
if [[ -d "${GS_OUTPUT_ROOT}/${SEQ}_smoke" ]]; then
  OUT_DIR="${GS_OUTPUT_ROOT}/${SEQ}_smoke"
  echo "  training_type: smoke"
elif [[ -d "${GS_OUTPUT_ROOT}/${SEQ}_30000" ]]; then
  OUT_DIR="${GS_OUTPUT_ROOT}/${SEQ}_30000"
  echo "  training_type: full"
elif [[ -d "${GS_OUTPUT_ROOT}/${SEQ}" ]]; then
  OUT_DIR="${GS_OUTPUT_ROOT}/${SEQ}"
  echo "  training_type: unknown"
else
  OUT_DIR=""
  echo "  training_type: not found"
fi

if [[ -n "${OUT_DIR}" ]]; then
  echo "  output_dir: ${OUT_DIR}"
  for p in \
    "${OUT_DIR}/cfg_args" \
    "${OUT_DIR}/cameras.json" \
    "${OUT_DIR}/point_cloud/iteration_3000/point_cloud.ply" \
    "${OUT_DIR}/point_cloud/iteration_30000/point_cloud.ply"
  do
    echo "  $(basename "$p"): $([[ -f "$p" ]] && echo yes || echo no)"
  done
fi

echo
echo "Generated files:"
find "${ANALYSIS_DIR}" -maxdepth 2 -type f | sort
echo "Log saved to ${LOG_FILE}"
