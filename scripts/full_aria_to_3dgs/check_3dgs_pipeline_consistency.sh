#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/pipeline_config.sh"

usage() {
  local code="${1:-1}"
  echo "Usage: $0 SEQ [--variant NAME] [--dataset-path PATH] [--rot-thresh-deg DEG] [--center-thresh DIST]"
  exit "${code}"
}

[[ $# -ge 1 ]] || usage 1

SEQ_ARG=""
VARIANT=""
DATASET_PATH=""
ROT_THRESH_DEG="0.1"
CENTER_THRESH="0.001"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --variant)
      shift; [[ $# -gt 0 ]] || usage 1; VARIANT="$1" ;;
    --dataset-path)
      shift; [[ $# -gt 0 ]] || usage 1; DATASET_PATH="$1" ;;
    --rot-thresh-deg)
      shift; [[ $# -gt 0 ]] || usage 1; ROT_THRESH_DEG="$1" ;;
    --center-thresh)
      shift; [[ $# -gt 0 ]] || usage 1; CENTER_THRESH="$1" ;;
    -h|--help)
      usage 0 ;;
    *)
      if [[ -z "${SEQ_ARG}" ]]; then
        SEQ_ARG="$1"
      else
        usage 1
      fi ;;
  esac
  shift
done

set_seq_paths "${SEQ_ARG}"
if [[ -n "${DATASET_PATH}" ]]; then
  GS_DATA_CHECK="${DATASET_PATH}"
elif [[ -n "${VARIANT}" ]]; then
  GS_DATA_CHECK="${BRIDGE_ROOT}/3dgs_data/${SEQ}_${VARIANT}"
else
  GS_DATA_CHECK="${GS_DATA_DIR}"
fi

LOG_FILE="${EXPERIMENT_LOG_DIR}/check_3dgs_pipeline_consistency_${VARIANT:-default}.log"
exec > >(tee "${LOG_FILE}") 2>&1

for path in \
  "${ORB_EXPORT_DIR}/keyframes.jsonl" \
  "${ORB_EXPORT_DIR}/map_points.jsonl" \
  "${ORB_EXPORT_DIR}/observations.jsonl" \
  "${ORB_EXPORT_DIR}/full_frames_raw_world.jsonl" \
  "${GS_DATA_CHECK}/export_summary.txt" \
  "${GS_DATA_CHECK}/rgb_match_summary.csv" \
  "${GS_DATA_CHECK}/sparse/0/cameras.txt" \
  "${GS_DATA_CHECK}/sparse/0/images.txt" \
  "${GS_DATA_CHECK}/sparse/0/points3D.txt"
do
  require_file "${path}"
done
require_dir "${GS_DATA_CHECK}/images"

python3 - <<PY
from pathlib import Path
import csv
import json
import math
import sys

seq_name = ${SEQ@Q}
orb_export = Path(${ORB_EXPORT_DIR@Q})
gs_data = Path(${GS_DATA_CHECK@Q})
rot_thresh = float(${ROT_THRESH_DEG@Q})
center_thresh = float(${CENTER_THRESH@Q})


def load_jsonl(path: Path):
    rows = []
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def parse_summary(path: Path):
    vals = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        if ': ' in line and not line.startswith('- '):
            k, v = line.split(': ', 1)
            vals[k.strip()] = v.strip()
    return vals


def rotation_diff_deg(Ra, Rb):
    RbT = [[Rb[j][i] for j in range(3)] for i in range(3)]
    R = [[sum(Ra[i][k] * RbT[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    trace = R[0][0] + R[1][1] + R[2][2]
    val = max(-1.0, min(1.0, (trace - 1.0) / 2.0))
    return math.degrees(math.acos(val))


def camera_center_from_Tcw(T):
    R = [row[:3] for row in T[:3]]
    t = [row[3] for row in T[:3]]
    return [-(R[0][0]*t[0] + R[1][0]*t[1] + R[2][0]*t[2]), -(R[0][1]*t[0] + R[1][1]*t[1] + R[2][1]*t[2]), -(R[0][2]*t[0] + R[1][2]*t[1] + R[2][2]*t[2])]


def nearest_index(sorted_values, target):
    import bisect
    idx = bisect.bisect_left(sorted_values, target)
    cand = []
    if idx < len(sorted_values):
        cand.append((abs(sorted_values[idx] - target), idx))
    if idx > 0:
        cand.append((abs(sorted_values[idx - 1] - target), idx - 1))
    if not cand:
        return None
    return min(cand, key=lambda x: x[0])[1]


def count_images_txt(path: Path):
    count = 0
    lines = path.read_text(encoding='utf-8').splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line or line.startswith('#'):
            continue
        parts = line.split()
        if len(parts) >= 10:
            count += 1
            if i < len(lines):
                i += 1
    return count

kfs = sorted(load_jsonl(orb_export / 'keyframes.jsonl'), key=lambda x: (float(x['timestamp']), int(x['kf_id'])))
full_frames = [r for r in load_jsonl(orb_export / 'full_frames_raw_world.jsonl') if r.get('valid', False)]
full_frames.sort(key=lambda x: (float(x['timestamp']), int(x.get('frame_id', 0))))
full_ts = [float(r['timestamp']) for r in full_frames]

pose_rows = []
for kf in kfs:
    ts = float(kf['timestamp'])
    idx = nearest_index(full_ts, ts)
    if idx is None:
        continue
    ff = full_frames[idx]
    flat_kf = [float(v) for v in kf['Tcw']]
    flat_ff = [float(v) for v in ff['Tcw']]
    T_kf = [flat_kf[r*4:(r+1)*4] for r in range(4)]
    T_ff = [flat_ff[r*4:(r+1)*4] for r in range(4)]
    rot_deg = rotation_diff_deg([row[:3] for row in T_kf[:3]], [row[:3] for row in T_ff[:3]])
    ckf = camera_center_from_Tcw(T_kf)
    cff = camera_center_from_Tcw(T_ff)
    ctr_diff = math.sqrt(sum((a-b)*(a-b) for a,b in zip(ckf, cff)))
    pose_rows.append({
        'kf_id': int(kf['kf_id']),
        'frame_id': int(ff.get('frame_id', -1)),
        'dt_ms': abs(float(ff['timestamp']) - ts) * 1000.0,
        'rot_deg': rot_deg,
        'center_diff': ctr_diff,
    })

if not pose_rows:
    print('[ERROR] no matching pose rows between keyframes.jsonl and full_frames_raw_world.jsonl')
    sys.exit(1)

rot_vals = [float(r['rot_deg']) for r in pose_rows]
ctr_vals = [float(r['center_diff']) for r in pose_rows]
dt_vals = [float(r['dt_ms']) for r in pose_rows]
summary = parse_summary(gs_data / 'export_summary.txt')

required = ['pose_match_tolerance_ms', 'rgb_match_max_dt_ms', 'selected_training_image_count']
for key in required:
    if key not in summary:
        print(f'[ERROR] missing summary field: {key}')
        sys.exit(1)

tol_ms = float(summary['pose_match_tolerance_ms'])
max_dt_ms = float(summary['rgb_match_max_dt_ms'])
selected_count = int(summary['selected_training_image_count'])
images_dir_count = len(list((gs_data / 'images').glob('*.png')))
images_txt_count = count_images_txt(gs_data / 'sparse/0/images.txt')
with (gs_data / 'rgb_match_summary.csv').open('r', encoding='utf-8') as f:
    match_rows = list(csv.DictReader(f))
match_count = len(match_rows)

checks = [
    ('orb_export keyframes.jsonl', True, str(orb_export / 'keyframes.jsonl')),
    ('orb_export map_points.jsonl', True, str(orb_export / 'map_points.jsonl')),
    ('orb_export observations.jsonl', True, str(orb_export / 'observations.jsonl')),
    ('orb_export full_frames_raw_world.jsonl', True, str(orb_export / 'full_frames_raw_world.jsonl')),
    ('pose consistency rotation', max(rot_vals) <= rot_thresh, f'max={max(rot_vals):.9f} deg threshold={rot_thresh}'),
    ('pose consistency center', max(ctr_vals) <= center_thresh, f'max={max(ctr_vals):.9f} threshold={center_thresh}'),
    ('pose consistency timestamp', max(dt_vals) <= 1e-6, f'max={max(dt_vals):.9f} ms'),
    ('export_summary exists', True, str(gs_data / 'export_summary.txt')),
    ('rgb_match_max_dt_ms <= tolerance', max_dt_ms <= tol_ms + 1e-9, f'max={max_dt_ms:.6f} tol={tol_ms:.6f}'),
    ('images dir count == selected_training_image_count', images_dir_count == selected_count, f'images={images_dir_count} selected={selected_count}'),
    ('images.txt count == selected_training_image_count', images_txt_count == selected_count, f'images_txt={images_txt_count} selected={selected_count}'),
    ('rgb_match_summary count == selected_training_image_count', match_count == selected_count, f'rgb_match_rows={match_count} selected={selected_count}'),
]

failed = False
print('== 3DGS Pipeline Consistency Check ==')
print(f'seq: {seq_name}')
print(f'gs_data: {gs_data}')
print(f'keyframes exported: {len(kfs)}')
print(f'full frames exported: {len(full_frames)}')
rot_sorted = sorted(rot_vals)
ctr_sorted = sorted(ctr_vals)
def median(vals):
    n = len(vals)
    m = n // 2
    return vals[m] if n % 2 == 1 else 0.5 * (vals[m-1] + vals[m])
print(f'rotation diff deg mean/median/max: {sum(rot_vals)/len(rot_vals):.9f} / {median(rot_sorted):.9f} / {max(rot_vals):.9f}')
print(f'center diff mean/median/max: {sum(ctr_vals)/len(ctr_vals):.9f} / {median(ctr_sorted):.9f} / {max(ctr_vals):.9f}')
print(f'keyframe-vs-fullframe timestamp dt ms max: {max(dt_vals):.9f}')
print(f'pose_match_tolerance_ms: {tol_ms:.6f}')
print(f'rgb_match_max_dt_ms: {max_dt_ms:.6f}')
print(f'selected_training_image_count: {selected_count}')
print(f'images dir count: {images_dir_count}')
print(f'images.txt count: {images_txt_count}')
print(f'rgb_match_summary count: {match_count}')
print('')
for name, ok, detail in checks:
    status = 'OK' if ok else 'FAIL'
    print(f'{name:<44} {status:<5} {detail}')
    if not ok:
        failed = True
if failed:
    sys.exit(1)
PY

echo "Consistency log saved to ${LOG_FILE}"
