#!/usr/bin/env python3
import argparse
import csv
import json
import math
import os
import shutil
from pathlib import Path
from statistics import median


def parse_csv(path: Path):
    with path.open('r', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def parse_summary(path: Path):
    lines = path.read_text(encoding='utf-8').splitlines()
    pairs = []
    data = {}
    for line in lines:
        if ': ' in line and not line.startswith('- '):
            k, v = line.split(': ', 1)
            pairs.append((k, v))
            data[k.strip()] = v.strip()
    return data, pairs, lines


def to_float(value, default=float('nan')):
    try:
        if value is None or value == '':
            return default
        return float(value)
    except Exception:
        return default


def to_int(value, default=-1):
    try:
        if value is None or value == '':
            return default
        return int(float(value))
    except Exception:
        return default


def quantile(values, q):
    vals = sorted(v for v in values if math.isfinite(v))
    if not vals:
        return float('nan')
    if len(vals) == 1:
        return vals[0]
    pos = (len(vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return vals[lo]
    frac = pos - lo
    return vals[lo] * (1.0 - frac) + vals[hi] * frac


def clamp01(x):
    return max(0.0, min(1.0, x))


def parse_images_txt_entries(path: Path):
    entries = []
    lines = path.read_text(encoding='utf-8').splitlines()
    i = 0
    while i < len(lines):
        raw = lines[i]
        line = raw.strip()
        i += 1
        if not line or line.startswith('#'):
            continue
        parts = line.split()
        if len(parts) < 10:
            continue
        image_name = parts[9]
        points_line = lines[i] if i < len(lines) else ''
        if i < len(lines):
            i += 1
        entries.append({
            'image_id': int(parts[0]),
            'image_name': image_name,
            'header_line': raw,
            'points_line': points_line,
        })
    return entries


def write_filtered_images_txt(src_path: Path, dst_path: Path, selected_names):
    entries = parse_images_txt_entries(src_path)
    selected_entries = [e for e in entries if e['image_name'] in selected_names]
    header = [
        '# Image list with two lines of data per image:',
        '# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, IMAGE_NAME',
        '# POINTS2D[] as (X, Y, POINT3D_ID)',
        f'# Number of images: {len(selected_entries)}',
    ]
    out = header + ['']
    for e in selected_entries:
        out.append(e['header_line'])
        out.append(e['points_line'])
    dst_path.write_text('\n'.join(out) + '\n', encoding='utf-8')
    return len(selected_entries)


def build_records(match_rows, sparse_rows, quality_rows):
    sparse_by_name = {r['image_name']: r for r in sparse_rows}
    quality_by_name = {r['image_name']: r for r in quality_rows}
    records = []
    sorted_match_rows = sorted(match_rows, key=lambda r: to_int(r.get('image_id'), 10**9))
    for idx, row in enumerate(sorted_match_rows):
        name = row['image_name']
        sparse = sparse_by_name.get(name, {})
        quality = quality_by_name.get(name, {})
        rgb_ts = to_float(row.get('rgb_timestamp'))
        kf_ts = to_float(row.get('kf_timestamp'))
        pose_dt_ms = to_float(row.get('pose_dt_ms', row.get('dt_ms', 0.0)), 0.0)
        valid_sparse_pixels = to_int(sparse.get('valid_sparse_depth_pixels'), 0)
        coverage_ratio = to_float(sparse.get('coverage_ratio'), 0.0)
        qscore = to_float(quality.get('quality_score'), float('nan'))
        if not math.isfinite(qscore):
            qscore = 0.75
        keyframe_like = math.isfinite(kf_ts) and math.isfinite(rgb_ts) and abs(rgb_ts - kf_ts) * 1000.0 <= 1.0
        rec = {
            'source_order': idx,
            'image_id': to_int(row.get('image_id'), idx + 1),
            'image_name': name,
            'rgb_timestamp': rgb_ts,
            'kf_timestamp': kf_ts,
            'kf_id': to_int(row.get('kf_id')),
            'pose_timestamp': to_float(row.get('pose_timestamp', row.get('kf_timestamp'))),
            'pose_dt_ms': pose_dt_ms,
            'train_image_mode': row.get('train_image_mode', ''),
            'frame_index': to_int(row.get('pose_id')),
            'valid_sparse_depth_pixels': valid_sparse_pixels,
            'coverage_ratio': coverage_ratio,
            'projected_points': to_int(sparse.get('projected_points'), 0),
            'sparse_skipped_reason': sparse.get('skipped_reason', ''),
            'quality_score_input': qscore,
            'high_pose_dt': quality.get('high_pose_dt', 'False') == 'True',
            'far_from_keyframe': quality.get('far_from_keyframe', 'False') == 'True',
            'pose_jump': quality.get('pose_jump', 'False') == 'True',
            'blurry': quality.get('blurry', 'False') == 'True',
            'brightness_outlier': quality.get('brightness_outlier', 'False') == 'True',
            'blur_score': to_float(quality.get('blur_score')),
            'nearest_keyframe_dt_ms': to_float(quality.get('nearest_keyframe_dt_ms')),
            'rot_to_kf_deg': to_float(quality.get('rotation_diff_to_nearest_keyframe_deg')),
            'ctr_to_kf': to_float(quality.get('camera_center_diff_to_nearest_keyframe')),
            'keyframe_like': keyframe_like,
        }
        records.append(rec)
    return records


def score_records(records):
    p90_sparse_pixels = quantile([r['valid_sparse_depth_pixels'] for r in records], 0.9)
    p90_coverage = quantile([r['coverage_ratio'] for r in records], 0.9)
    low_sparse_pixels_thr = max(20.0, quantile([r['valid_sparse_depth_pixels'] for r in records], 0.15))
    if not math.isfinite(p90_sparse_pixels) or p90_sparse_pixels <= 0:
        p90_sparse_pixels = 1.0
    if not math.isfinite(p90_coverage) or p90_coverage <= 0:
        p90_coverage = 1.0

    for r in records:
        depth_pixels_norm = clamp01(r['valid_sparse_depth_pixels'] / p90_sparse_pixels)
        depth_cov_norm = clamp01(r['coverage_ratio'] / p90_coverage)
        depth_quality = 0.7 * depth_pixels_norm + 0.3 * depth_cov_norm
        score = 0.65 * r['quality_score_input'] + 0.30 * depth_quality + (0.05 if r['keyframe_like'] else 0.0)

        if r['blurry']:
            score -= 0.12
        if r['brightness_outlier']:
            score -= 0.10
        if r['pose_jump']:
            score -= 0.12
        if r['far_from_keyframe']:
            score -= 0.06
        if r['high_pose_dt']:
            score -= 0.05
        if r['valid_sparse_depth_pixels'] < low_sparse_pixels_thr:
            score -= 0.10

        r['low_sparse_coverage'] = r['valid_sparse_depth_pixels'] < low_sparse_pixels_thr
        r['selection_score'] = clamp01(score)

    return {
        'p90_sparse_pixels': p90_sparse_pixels,
        'p90_coverage': p90_coverage,
        'low_sparse_pixels_threshold': low_sparse_pixels_thr,
    }


def select_records(records, target_count, min_spacing):
    n = len(records)
    if target_count >= n:
        for r in records:
            r['selected'] = True
            r['selection_reason'] = 'all_kept'
        return records

    bins = [[] for _ in range(target_count)]
    for idx, r in enumerate(records):
        b = min(target_count - 1, int(idx * target_count / n))
        bins[b].append(r)

    selected_positions = []
    selected_names = set()

    def spacing_ok(pos):
        return all(abs(pos - other) >= min_spacing for other in selected_positions)

    for bin_records in bins:
        for r in sorted(bin_records, key=lambda x: (-x['selection_score'], x['source_order'])):
            pos = r['source_order']
            if r['image_name'] in selected_names:
                continue
            if spacing_ok(pos):
                r['selected'] = True
                r['selection_reason'] = 'bin_best'
                selected_positions.append(pos)
                selected_names.add(r['image_name'])
                break

    if len(selected_names) < target_count:
        for r in sorted(records, key=lambda x: (-x['selection_score'], x['source_order'])):
            if r['image_name'] in selected_names:
                continue
            pos = r['source_order']
            if spacing_ok(pos):
                r['selected'] = True
                r['selection_reason'] = 'global_fill'
                selected_positions.append(pos)
                selected_names.add(r['image_name'])
                if len(selected_names) >= target_count:
                    break

    if len(selected_names) < target_count:
        for r in sorted(records, key=lambda x: (-x['selection_score'], x['source_order'])):
            if r['image_name'] in selected_names:
                continue
            r['selected'] = True
            r['selection_reason'] = 'spacing_relaxed_fill'
            selected_positions.append(r['source_order'])
            selected_names.add(r['image_name'])
            if len(selected_names) >= target_count:
                break

    for r in records:
        if 'selected' not in r:
            r['selected'] = False
            r['selection_reason'] = 'not_selected'
    return records


def write_csv(path: Path, rows, fieldnames):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k) for k in fieldnames})


def make_output_dataset(args, records, summary_pairs, source_dataset: Path, output_dataset: Path):
    if output_dataset.exists():
        if not args.overwrite:
            raise RuntimeError(f'Output dataset already exists: {output_dataset}')
        shutil.rmtree(output_dataset)
    (output_dataset / 'images').mkdir(parents=True, exist_ok=True)
    (output_dataset / 'sparse/0').mkdir(parents=True, exist_ok=True)

    selected = [r for r in records if r['selected']]
    selected_names = {r['image_name'] for r in selected}

    for name in selected_names:
        src = source_dataset / 'images' / name
        dst = output_dataset / 'images' / name
        if args.copy_images:
            shutil.copy2(src, dst)
        else:
            os.symlink(src, dst)

    shutil.copy2(source_dataset / 'sparse/0/cameras.txt', output_dataset / 'sparse/0/cameras.txt')
    shutil.copy2(source_dataset / 'sparse/0/points3D.txt', output_dataset / 'sparse/0/points3D.txt')
    write_filtered_images_txt(source_dataset / 'sparse/0/images.txt', output_dataset / 'sparse/0/images.txt', selected_names)

    match_fields = ['image_id','kf_id','kf_timestamp','rgb_timestamp','dt_ms','image_name','pose_source','pose_id','pose_timestamp','pose_dt_ms','train_image_mode']
    source_match_rows = parse_csv(source_dataset / 'rgb_match_summary.csv')
    source_by_name = {r['image_name']: r for r in source_match_rows}
    filtered_match = [source_by_name[r['image_name']] for r in sorted(selected, key=lambda r: r['image_id'])]
    write_csv(output_dataset / 'rgb_match_summary.csv', filtered_match, match_fields)

    updated = {}
    ordered_keys = []
    seen = set()
    for k, v in summary_pairs:
        updated[k] = v
        if k not in seen:
            ordered_keys.append(k)
            seen.add(k)

    pose_dts = [to_float(r.get('pose_dt_ms'), 0.0) for r in filtered_match]
    updated['selected_training_image_count'] = str(len(filtered_match))
    updated['rgb_match_mean_dt_ms'] = f'{sum(pose_dts)/len(pose_dts) if pose_dts else 0.0:.6f}'
    updated['rgb_match_max_dt_ms'] = f'{max(pose_dts) if pose_dts else 0.0:.6f}'
    updated['source_dataset'] = str(source_dataset)
    updated['selection_target_count'] = str(args.target_count)
    updated['selection_output_name'] = output_dataset.name
    updated['selection_copy_images'] = 'yes' if args.copy_images else 'no_symlink'
    for k in ['selected_training_image_count','rgb_match_mean_dt_ms','rgb_match_max_dt_ms','source_dataset','selection_target_count','selection_output_name','selection_copy_images']:
        if k not in seen:
            ordered_keys.append(k)
            seen.add(k)
    lines = [f'{k}: {updated[k]}' for k in ordered_keys if k in updated]
    (output_dataset / 'export_summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input-dataset', required=True, type=Path)
    ap.add_argument('--output-dataset', required=True, type=Path)
    ap.add_argument('--target-count', type=int, default=800)
    ap.add_argument('--pose-uncertainty-csv', type=Path, default=None)
    ap.add_argument('--sparse-depth-summary-csv', type=Path, default=None)
    ap.add_argument('--min-spacing', type=int, default=1)
    ap.add_argument('--copy-images', action='store_true', default=False)
    ap.add_argument('--overwrite', action='store_true', default=False)
    args = ap.parse_args()

    source_dataset = args.input_dataset
    output_dataset = args.output_dataset
    pose_uncertainty_csv = args.pose_uncertainty_csv or (source_dataset / 'pose_uncertainty' / 'frame_pose_uncertainty.csv')
    sparse_depth_summary_csv = args.sparse_depth_summary_csv
    if sparse_depth_summary_csv is None:
        sparse_depth_summary_csv = source_dataset.parent.parent / '3dgs_depth_targets' / f'{source_dataset.name}_orb_depth' / 'sparse_depth_summary.csv'

    match_rows = parse_csv(source_dataset / 'rgb_match_summary.csv')
    _, summary_pairs, _ = parse_summary(source_dataset / 'export_summary.txt')
    sparse_rows = parse_csv(sparse_depth_summary_csv) if sparse_depth_summary_csv.exists() else []
    quality_rows = parse_csv(pose_uncertainty_csv) if pose_uncertainty_csv.exists() else []

    records = build_records(match_rows, sparse_rows, quality_rows)
    score_meta = score_records(records)
    records = select_records(records, args.target_count, max(1, args.min_spacing))
    selected = [r for r in records if r['selected']]

    output_dataset.mkdir(parents=True, exist_ok=True)
    selection_report_fields = [
        'selected','selection_reason','selection_score','source_order','image_id','image_name','rgb_timestamp','kf_id','kf_timestamp','pose_timestamp','pose_dt_ms','frame_index','train_image_mode',
        'valid_sparse_depth_pixels','coverage_ratio','projected_points','quality_score_input','high_pose_dt','far_from_keyframe','pose_jump','blurry','brightness_outlier','low_sparse_coverage','keyframe_like'
    ]
    report_csv = output_dataset / 'selection_report.csv'
    write_csv(report_csv, records, selection_report_fields)

    selected_count = len(selected)
    source_count = len(records)
    selected_pose_dts = [r['pose_dt_ms'] for r in selected if math.isfinite(r['pose_dt_ms'])]
    selected_valid_sparse = [r['valid_sparse_depth_pixels'] for r in selected]
    selected_cov = [r['coverage_ratio'] for r in selected if math.isfinite(r['coverage_ratio'])]
    selected_scores = [r['selection_score'] for r in selected]
    low_cov_selected = sum(1 for r in selected if r['low_sparse_coverage'])

    summary = {
        'input_dataset': str(source_dataset),
        'output_dataset': str(output_dataset),
        'target_count': args.target_count,
        'source_image_count': source_count,
        'selected_image_count': selected_count,
        'pose_uncertainty_csv_used': str(pose_uncertainty_csv) if pose_uncertainty_csv.exists() else '',
        'sparse_depth_summary_csv_used': str(sparse_depth_summary_csv) if sparse_depth_summary_csv.exists() else '',
        'selection_policy': {
            'min_spacing': max(1, args.min_spacing),
            'temporal_bins': min(args.target_count, source_count),
            'score_meta': score_meta,
        },
        'selected_stats': {
            'mean_selection_score': sum(selected_scores) / len(selected_scores) if selected_scores else 0.0,
            'median_valid_sparse_depth_pixels': median(selected_valid_sparse) if selected_valid_sparse else 0.0,
            'median_coverage_ratio': median(selected_cov) if selected_cov else 0.0,
            'max_pose_dt_ms': max(selected_pose_dts) if selected_pose_dts else 0.0,
            'low_sparse_coverage_selected_count': low_cov_selected,
        },
        'flag_counts_selected': {
            'blurry': sum(1 for r in selected if r['blurry']),
            'brightness_outlier': sum(1 for r in selected if r['brightness_outlier']),
            'pose_jump': sum(1 for r in selected if r['pose_jump']),
            'far_from_keyframe': sum(1 for r in selected if r['far_from_keyframe']),
            'high_pose_dt': sum(1 for r in selected if r['high_pose_dt']),
            'keyframe_like': sum(1 for r in selected if r['keyframe_like']),
        },
        'top_dropped_frames': [
            {
                'image_name': r['image_name'],
                'selection_score': r['selection_score'],
                'valid_sparse_depth_pixels': r['valid_sparse_depth_pixels'],
                'pose_jump': r['pose_jump'],
                'blurry': r['blurry'],
                'brightness_outlier': r['brightness_outlier'],
                'high_pose_dt': r['high_pose_dt'],
            }
            for r in sorted((r for r in records if not r['selected']), key=lambda x: (x['selection_score'], x['source_order']))[:20]
        ],
    }
    (output_dataset / 'selection_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    txt_lines = [
        '== 3DGS Frame Selection Summary ==',
        f'input_dataset: {source_dataset}',
        f'output_dataset: {output_dataset}',
        f'source_image_count: {source_count}',
        f'target_count: {args.target_count}',
        f'selected_image_count: {selected_count}',
        f'median_valid_sparse_depth_pixels: {summary["selected_stats"]["median_valid_sparse_depth_pixels"]}',
        f'median_coverage_ratio: {summary["selected_stats"]["median_coverage_ratio"]}',
        f'max_pose_dt_ms: {summary["selected_stats"]["max_pose_dt_ms"]}',
        f'low_sparse_coverage_selected_count: {summary["selected_stats"]["low_sparse_coverage_selected_count"]}',
        f'pose_uncertainty_csv_used: {summary["pose_uncertainty_csv_used"] or "none"}',
        f'sparse_depth_summary_csv_used: {summary["sparse_depth_summary_csv_used"] or "none"}',
        'selected_flag_counts:',
    ]
    for k, v in summary['flag_counts_selected'].items():
        txt_lines.append(f'  {k}: {v}')
    txt_lines.append('top dropped frames:')
    for r in summary['top_dropped_frames'][:10]:
        txt_lines.append(f"  {r['image_name']}: score={r['selection_score']:.6f}, sparse={r['valid_sparse_depth_pixels']}, pose_jump={r['pose_jump']}, blurry={r['blurry']}, brightness_outlier={r['brightness_outlier']}, high_pose_dt={r['high_pose_dt']}")
    (output_dataset / 'selection_summary.txt').write_text('\n'.join(txt_lines) + '\n', encoding='utf-8')

    make_output_dataset(args, records, summary_pairs, source_dataset, output_dataset)

    images_dir_count = len(list((output_dataset / 'images').glob('*.png')))
    filtered_match_count = len(parse_csv(output_dataset / 'rgb_match_summary.csv'))
    print('\n'.join(txt_lines))
    print(f'selection_report.csv: {report_csv}')
    print(f'selection_summary.json: {output_dataset / "selection_summary.json"}')
    print(f'selection_summary.txt: {output_dataset / "selection_summary.txt"}')
    print(f'output_images_count: {images_dir_count}')
    print(f'output_rgb_match_count: {filtered_match_count}')


if __name__ == '__main__':
    main()
