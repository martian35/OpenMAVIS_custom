#!/usr/bin/env python3
import argparse
import bisect
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
from projectaria_tools.core import calibration, data_provider
from scipy.spatial.transform import Rotation

RGB_LABEL_CANDIDATES = [
    'camera-rgb',
    'camera_rgb',
    'rgb',
    'camera-rgb-camera',
]
LEFT_LABEL_CANDIDATES = [
    'camera-slam-left',
    'camera-slam_left',
    'camera-left',
    'camera_left',
]


def load_jsonl(path: Path):
    rows = []
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def parse_csv(path: Path):
    with path.open('r', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def parse_summary(path: Path):
    data = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        if ': ' in line and not line.startswith('- '):
            k, v = line.split(': ', 1)
            data[k.strip()] = v.strip()
    return data


def parse_images_txt(path: Path):
    rows = {}
    lines = path.read_text(encoding='utf-8').splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line or line.startswith('#'):
            continue
        parts = line.split()
        if len(parts) < 10:
            continue
        image_id = int(parts[0])
        qw, qx, qy, qz = map(float, parts[1:5])
        tx, ty, tz = map(float, parts[5:8])
        image_name = parts[9]
        rows[image_name] = {
            'image_id': image_id,
            'qvec': np.array([qw, qx, qy, qz], dtype=np.float64),
            'tvec': np.array([tx, ty, tz], dtype=np.float64),
            'image_name': image_name,
        }
        if i < len(lines):
            i += 1
    return rows


def quat_wxyz_to_rot(q):
    q = np.asarray(q, dtype=np.float64)
    q /= np.linalg.norm(q)
    qw, qx, qy, qz = q
    return np.array([
        [1 - 2 * (qy*qy + qz*qz), 2 * (qx*qy - qz*qw), 2 * (qx*qz + qy*qw)],
        [2 * (qx*qy + qz*qw), 1 - 2 * (qx*qx + qz*qz), 2 * (qy*qz - qx*qw)],
        [2 * (qx*qz - qy*qw), 2 * (qy*qz + qx*qw), 1 - 2 * (qx*qx + qy*qy)],
    ], dtype=np.float64)


def make_T_from_images_row(row):
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_wxyz_to_rot(row['qvec'])
    T[:3, 3] = row['tvec']
    return T


def homogeneous_from_row_major(values):
    return np.array(values, dtype=np.float64).reshape(4, 4)


def matrix_from_se3(se3) -> np.ndarray:
    return np.asarray(se3.to_matrix(), dtype=np.float64)


def choose_label(available_labels, candidates, label_kind):
    for cand in candidates:
        if cand in available_labels:
            return cand
    raise RuntimeError(f'Could not determine {label_kind} label. Available labels: {sorted(available_labels)}')


def find_single_vrs(raw_dir: Path) -> Path:
    matches = sorted(raw_dir.glob('*.vrs'))
    if not matches:
        raise RuntimeError(f'No .vrs file found under {raw_dir}')
    if len(matches) > 1:
        raise RuntimeError(f'Multiple .vrs files found under {raw_dir}: {[m.name for m in matches]}')
    return matches[0]


def camera_center_from_Tcw(Tcw):
    R = Tcw[:3, :3]
    t = Tcw[:3, 3]
    return -R.T @ t


def rotation_diff_deg(Ra, Rb):
    R = Ra @ Rb.T
    val = float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    return math.degrees(math.acos(val))


def nearest_index(sorted_values, target):
    idx = bisect.bisect_left(sorted_values, target)
    cand = []
    if idx < len(sorted_values):
        cand.append((abs(sorted_values[idx] - target), idx))
    if idx > 0:
        cand.append((abs(sorted_values[idx - 1] - target), idx - 1))
    if not cand:
        return None
    return min(cand, key=lambda x: x[0])[1]


def median(vals):
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return float('nan')
    return float(np.median(arr))


def mad(vals):
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return float('nan')
    med = np.median(arr)
    return float(np.median(np.abs(arr - med)))


def robust_high_threshold(vals, fallback):
    arr = np.asarray([v for v in vals if np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return fallback
    med = np.median(arr)
    m = np.median(np.abs(arr - med))
    robust_std = 1.4826 * m
    return float(max(fallback, med + 3.0 * robust_std))


def robust_low_high_thresholds(vals):
    arr = np.asarray([v for v in vals if np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return float('nan'), float('nan')
    med = np.median(arr)
    m = np.median(np.abs(arr - med))
    robust_std = 1.4826 * m
    return float(med - 3.0 * robust_std), float(med + 3.0 * robust_std)


def image_quality_metrics(image_path: Path):
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f'Failed to load image: {image_path}')
    img_f = img.astype(np.float32)
    lap_var = float(cv2.Laplacian(img_f, cv2.CV_32F).var())
    mean = float(img_f.mean())
    std = float(img_f.std())
    dark_ratio = float(np.mean(img_f <= 20.0))
    bright_ratio = float(np.mean(img_f >= 235.0))
    return lap_var, mean, std, dark_ratio, bright_ratio


def summarize(vals):
    arr = np.asarray([v for v in vals if np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {'count': 0}
    return {
        'count': int(arr.size),
        'min': float(np.min(arr)),
        'median': float(np.median(arr)),
        'mean': float(np.mean(arr)),
        'p95': float(np.percentile(arr, 95)),
        'max': float(np.max(arr)),
    }


def build_keyframe_rgb_pose_records(export_dir: Path, raw_dir: Path):
    keyframes = sorted(load_jsonl(export_dir / 'keyframes.jsonl'), key=lambda x: (float(x['timestamp']), int(x['kf_id'])))
    vrs_path = find_single_vrs(raw_dir)
    provider = data_provider.create_vrs_data_provider(str(vrs_path))
    device_calib = provider.get_device_calibration()
    available_labels = set(device_calib.get_camera_labels())
    rgb_label = choose_label(available_labels, RGB_LABEL_CANDIDATES, 'RGB stream')
    left_label = choose_label(available_labels, LEFT_LABEL_CANDIDATES, 'left SLAM stream')
    rgb_raw_calib = device_calib.get_camera_calib(rgb_label)
    left_raw_calib = device_calib.get_camera_calib(left_label)
    T_device_left = matrix_from_se3(left_raw_calib.get_transform_device_camera())
    T_device_rgb = matrix_from_se3(rgb_raw_calib.get_transform_device_camera())
    T_rgb_device = np.linalg.inv(T_device_rgb)

    records = []
    for kf in keyframes:
        T_left_world = homogeneous_from_row_major(kf['Tcw'])
        T_rgb_world = T_rgb_device @ T_device_left @ T_left_world
        records.append({
            'kf_id': int(kf['kf_id']),
            'timestamp': float(kf['timestamp']),
            'timestamp_ms': float(kf['timestamp']) * 1000.0,
            'Tcw_rgb': T_rgb_world,
            'Rcw_rgb': T_rgb_world[:3, :3],
            'Cw_rgb': camera_center_from_Tcw(T_rgb_world),
        })
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--export-dir', required=True, type=Path)
    ap.add_argument('--dataset-dir', required=True, type=Path)
    ap.add_argument('--raw-dir', required=True, type=Path)
    ap.add_argument('--output-dir', type=Path, default=None)
    args = ap.parse_args()

    export_dir = args.export_dir
    dataset_dir = args.dataset_dir
    raw_dir = args.raw_dir
    output_dir = args.output_dir or (dataset_dir / 'pose_uncertainty')
    output_dir.mkdir(parents=True, exist_ok=True)

    match_rows = parse_csv(dataset_dir / 'rgb_match_summary.csv')
    images_rows = parse_images_txt(dataset_dir / 'sparse/0/images.txt')
    summary = parse_summary(dataset_dir / 'export_summary.txt')
    keyframe_rgb = build_keyframe_rgb_pose_records(export_dir, raw_dir)
    kf_ts = [r['timestamp'] for r in keyframe_rgb]

    pose_tol_ms = float(summary.get('pose_match_tolerance_ms', '20.0'))

    frames = []
    for row in sorted(match_rows, key=lambda r: int(r['image_id'])):
        image_name = row['image_name']
        if image_name not in images_rows:
            continue
        img_row = images_rows[image_name]
        Tcw = make_T_from_images_row(img_row)
        Rcw = Tcw[:3, :3]
        Cw = camera_center_from_Tcw(Tcw)
        rgb_ts = float(row['rgb_timestamp'])
        pose_ts = float(row.get('pose_timestamp') or row.get('kf_timestamp'))
        pose_dt_ms = float(row.get('pose_dt_ms') or row.get('dt_ms') or 0.0)
        idx = nearest_index(kf_ts, pose_ts)
        nearest = keyframe_rgb[idx] if idx is not None else None
        if nearest is not None:
            nearest_dt_ms = abs(rgb_ts - nearest['timestamp']) * 1000.0
            rot_to_kf = rotation_diff_deg(Rcw, nearest['Rcw_rgb'])
            ctr_to_kf = float(np.linalg.norm(Cw - nearest['Cw_rgb']))
            nearest_kf_ts = nearest['timestamp']
            nearest_kf_id = nearest['kf_id']
        else:
            nearest_dt_ms = float('nan')
            rot_to_kf = float('nan')
            ctr_to_kf = float('nan')
            nearest_kf_ts = float('nan')
            nearest_kf_id = -1

        image_path = dataset_dir / 'images' / image_name
        blur, bmean, bstd, dark_ratio, bright_ratio = image_quality_metrics(image_path)
        frames.append({
            'image_id': int(row['image_id']),
            'image_name': image_name,
            'rgb_timestamp': rgb_ts,
            'pose_timestamp': pose_ts,
            'pose_dt_ms': pose_dt_ms,
            'train_image_mode': row.get('train_image_mode', ''),
            'frame_index': int(row.get('pose_id') or -1),
            'nearest_keyframe_id': nearest_kf_id,
            'nearest_keyframe_timestamp': nearest_kf_ts,
            'nearest_keyframe_dt_ms': nearest_dt_ms,
            'rotation_diff_to_nearest_keyframe_deg': rot_to_kf,
            'camera_center_diff_to_nearest_keyframe': ctr_to_kf,
            'blur_score': blur,
            'brightness_mean': bmean,
            'brightness_std': bstd,
            'dark_pixel_ratio': dark_ratio,
            'bright_pixel_ratio': bright_ratio,
            'Tcw': Tcw,
            'Rcw': Rcw,
            'Cw': Cw,
        })

    # consecutive smoothness
    pair_rot = []
    pair_trans = []
    for i in range(len(frames) - 1):
        ra = frames[i]['Rcw']
        rb = frames[i + 1]['Rcw']
        ca = frames[i]['Cw']
        cb = frames[i + 1]['Cw']
        pair_rot.append(rotation_diff_deg(ra, rb))
        pair_trans.append(float(np.linalg.norm(ca - cb)))
    rot_jump_thr = robust_high_threshold(pair_rot, 15.0)
    trans_jump_thr = robust_high_threshold(pair_trans, 0.5)

    for i, fr in enumerate(frames):
        if i > 0:
            fr['rotation_delta_prev_deg'] = pair_rot[i - 1]
            fr['translation_delta_prev'] = pair_trans[i - 1]
        else:
            fr['rotation_delta_prev_deg'] = float('nan')
            fr['translation_delta_prev'] = float('nan')
        if i < len(frames) - 1:
            fr['rotation_delta_next_deg'] = pair_rot[i]
            fr['translation_delta_next'] = pair_trans[i]
        else:
            fr['rotation_delta_next_deg'] = float('nan')
            fr['translation_delta_next'] = float('nan')

    # robust thresholds for flags
    high_pose_dt_thr = min(pose_tol_ms, robust_high_threshold([f['pose_dt_ms'] for f in frames], pose_tol_ms * 0.5))
    far_kf_rot_thr = robust_high_threshold([f['rotation_diff_to_nearest_keyframe_deg'] for f in frames], 2.0)
    far_kf_ctr_thr = robust_high_threshold([f['camera_center_diff_to_nearest_keyframe'] for f in frames], 0.2)
    blur_low_thr = max(10.0, median([f['blur_score'] for f in frames]) - 3.0 * 1.4826 * mad([f['blur_score'] for f in frames]))
    bright_mean_low, bright_mean_high = robust_low_high_thresholds([f['brightness_mean'] for f in frames])
    bright_std_low, bright_std_high = robust_low_high_thresholds([f['brightness_std'] for f in frames])
    dark_ratio_thr = robust_high_threshold([f['dark_pixel_ratio'] for f in frames], 0.5)
    bright_ratio_thr = robust_high_threshold([f['bright_pixel_ratio'] for f in frames], 0.5)

    flag_counts = {
        'high_pose_dt': 0,
        'far_from_keyframe': 0,
        'pose_jump': 0,
        'blurry': 0,
        'brightness_outlier': 0,
    }

    for fr in frames:
        high_pose_dt = fr['pose_dt_ms'] > high_pose_dt_thr
        far_from_keyframe = (
            (np.isfinite(fr['rotation_diff_to_nearest_keyframe_deg']) and fr['rotation_diff_to_nearest_keyframe_deg'] > far_kf_rot_thr) or
            (np.isfinite(fr['camera_center_diff_to_nearest_keyframe']) and fr['camera_center_diff_to_nearest_keyframe'] > far_kf_ctr_thr)
        )
        pose_jump = (
            (np.isfinite(fr['rotation_delta_prev_deg']) and fr['rotation_delta_prev_deg'] > rot_jump_thr) or
            (np.isfinite(fr['rotation_delta_next_deg']) and fr['rotation_delta_next_deg'] > rot_jump_thr) or
            (np.isfinite(fr['translation_delta_prev']) and fr['translation_delta_prev'] > trans_jump_thr) or
            (np.isfinite(fr['translation_delta_next']) and fr['translation_delta_next'] > trans_jump_thr)
        )
        blurry = fr['blur_score'] < blur_low_thr
        brightness_outlier = (
            fr['brightness_mean'] < bright_mean_low or fr['brightness_mean'] > bright_mean_high or
            fr['brightness_std'] < bright_std_low or fr['brightness_std'] > bright_std_high or
            fr['dark_pixel_ratio'] > dark_ratio_thr or fr['bright_pixel_ratio'] > bright_ratio_thr
        )

        fr['high_pose_dt'] = bool(high_pose_dt)
        fr['far_from_keyframe'] = bool(far_from_keyframe)
        fr['pose_jump'] = bool(pose_jump)
        fr['blurry'] = bool(blurry)
        fr['brightness_outlier'] = bool(brightness_outlier)

        for key in flag_counts:
            if fr[key]:
                flag_counts[key] += 1

        penalties = []
        penalties.append(min(fr['pose_dt_ms'] / max(pose_tol_ms, 1e-9), 1.0))
        penalties.append(min((fr['rotation_diff_to_nearest_keyframe_deg'] / max(far_kf_rot_thr, 1e-9)) if np.isfinite(fr['rotation_diff_to_nearest_keyframe_deg']) else 1.0, 1.0))
        penalties.append(1.0 if pose_jump else 0.0)
        penalties.append(min(max((blur_low_thr - fr['blur_score']) / max(blur_low_thr, 1e-9), 0.0), 1.0))
        penalties.append(1.0 if brightness_outlier else 0.0)
        fr['quality_score'] = float(max(0.0, 1.0 - (0.25 * penalties[0] + 0.20 * penalties[1] + 0.20 * penalties[2] + 0.20 * penalties[3] + 0.15 * penalties[4])))

    frames_sorted_worst = sorted(frames, key=lambda x: (x['quality_score'], x['pose_dt_ms']))
    top20 = [{k: v for k, v in fr.items() if k not in ('Tcw', 'Rcw', 'Cw')} for fr in frames_sorted_worst[:20]]

    csv_path = output_dir / 'frame_pose_uncertainty.csv'
    json_path = output_dir / 'frame_pose_uncertainty.json'
    txt_path = output_dir / 'frame_pose_uncertainty_summary.txt'

    csv_fields = [
        'image_id', 'image_name', 'rgb_timestamp', 'pose_timestamp', 'pose_dt_ms', 'train_image_mode', 'frame_index',
        'nearest_keyframe_id', 'nearest_keyframe_timestamp', 'nearest_keyframe_dt_ms',
        'rotation_diff_to_nearest_keyframe_deg', 'camera_center_diff_to_nearest_keyframe',
        'rotation_delta_prev_deg', 'translation_delta_prev', 'rotation_delta_next_deg', 'translation_delta_next',
        'blur_score', 'brightness_mean', 'brightness_std', 'dark_pixel_ratio', 'bright_pixel_ratio',
        'high_pose_dt', 'far_from_keyframe', 'pose_jump', 'blurry', 'brightness_outlier', 'quality_score',
    ]
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for fr in frames:
            writer.writerow({k: fr.get(k) for k in csv_fields})

    result = {
        'export_dir': str(export_dir),
        'dataset_dir': str(dataset_dir),
        'raw_dir': str(raw_dir),
        'frame_count': len(frames),
        'train_image_mode': frames[0]['train_image_mode'] if frames else '',
        'thresholds': {
            'pose_match_tolerance_ms': pose_tol_ms,
            'high_pose_dt_threshold_ms': high_pose_dt_thr,
            'far_keyframe_rotation_threshold_deg': far_kf_rot_thr,
            'far_keyframe_center_threshold': far_kf_ctr_thr,
            'pose_jump_rotation_threshold_deg': rot_jump_thr,
            'pose_jump_translation_threshold': trans_jump_thr,
            'blur_low_threshold': blur_low_thr,
            'brightness_mean_low': bright_mean_low,
            'brightness_mean_high': bright_mean_high,
            'brightness_std_low': bright_std_low,
            'brightness_std_high': bright_std_high,
            'dark_ratio_threshold': dark_ratio_thr,
            'bright_ratio_threshold': bright_ratio_thr,
        },
        'flag_counts': flag_counts,
        'summaries': {
            'pose_dt_ms': summarize([f['pose_dt_ms'] for f in frames]),
            'nearest_keyframe_dt_ms': summarize([f['nearest_keyframe_dt_ms'] for f in frames]),
            'rotation_diff_to_nearest_keyframe_deg': summarize([f['rotation_diff_to_nearest_keyframe_deg'] for f in frames]),
            'camera_center_diff_to_nearest_keyframe': summarize([f['camera_center_diff_to_nearest_keyframe'] for f in frames]),
            'blur_score': summarize([f['blur_score'] for f in frames]),
            'brightness_mean': summarize([f['brightness_mean'] for f in frames]),
            'brightness_std': summarize([f['brightness_std'] for f in frames]),
            'quality_score': summarize([f['quality_score'] for f in frames]),
        },
        'top20_worst_frames': top20,
        'frames': [{k: v for k, v in fr.items() if k not in ('Tcw', 'Rcw', 'Cw')} for fr in frames],
    }
    json_path.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')

    lines = []
    lines.append('== Frame Pose Uncertainty Summary ==')
    lines.append(f'frame_count: {len(frames)}')
    lines.append(f'train_image_mode: {result["train_image_mode"]}')
    lines.append(f'high_pose_dt_count: {flag_counts["high_pose_dt"]}')
    lines.append(f'far_from_keyframe_count: {flag_counts["far_from_keyframe"]}')
    lines.append(f'pose_jump_count: {flag_counts["pose_jump"]}')
    lines.append(f'blurry_count: {flag_counts["blurry"]}')
    lines.append(f'brightness_outlier_count: {flag_counts["brightness_outlier"]}')
    lines.append('suggested_filter_thresholds:')
    lines.append(f'  pose_dt_ms > {high_pose_dt_thr:.6f}')
    lines.append(f'  nearest_keyframe_rot_deg > {far_kf_rot_thr:.6f}')
    lines.append(f'  nearest_keyframe_center_diff > {far_kf_ctr_thr:.6f}')
    lines.append(f'  pose_jump_rot_deg > {rot_jump_thr:.6f}')
    lines.append(f'  pose_jump_translation > {trans_jump_thr:.6f}')
    lines.append(f'  blur_score < {blur_low_thr:.6f}')
    lines.append('top 20 worst frames by quality_score:')
    for fr in top20:
        flags = [name for name in ['high_pose_dt', 'far_from_keyframe', 'pose_jump', 'blurry', 'brightness_outlier'] if fr[name]]
        lines.append(
            f"  {fr['image_name']}: score={fr['quality_score']:.6f}, pose_dt_ms={fr['pose_dt_ms']:.6f}, "
            f"kf_rot_deg={fr['rotation_diff_to_nearest_keyframe_deg']:.6f}, kf_ctr={fr['camera_center_diff_to_nearest_keyframe']:.6f}, "
            f"blur={fr['blur_score']:.6f}, flags={','.join(flags) if flags else 'none'}"
        )
    txt_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')

    print('\n'.join(lines))
    print(f'frame_pose_uncertainty.csv: {csv_path}')
    print(f'frame_pose_uncertainty.json: {json_path}')
    print(f'frame_pose_uncertainty_summary.txt: {txt_path}')


if __name__ == '__main__':
    main()
