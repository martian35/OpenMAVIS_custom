#!/usr/bin/env python3
import argparse
import json
import math
import shutil
import struct
from pathlib import Path

import numpy as np


COPY_FILES = [
    'cameras.json',
    'cfg_args',
    'exposure.json',
    'input.ply',
]

PRUNE_MODES = {
    'opacity_only',
    'opacity_and_scale',
    'opacity_and_orb_distance',
    'opacity_scale_orb_distance',
}


def sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    neg = ~pos
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[neg])
    out[neg] = ex / (1.0 + ex)
    return out


def percentile(sorted_vals, q):
    if len(sorted_vals) == 0:
        return float('nan')
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def summarize(values):
    vals = sorted(float(v) for v in values)
    if not vals:
        return {'count': 0}
    return {
        'count': len(vals),
        'min': vals[0],
        'p5': percentile(vals, 0.05),
        'p25': percentile(vals, 0.25),
        'median': percentile(vals, 0.5),
        'p75': percentile(vals, 0.75),
        'p95': percentile(vals, 0.95),
        'max': vals[-1],
        'mean': sum(vals) / len(vals),
    }


def make_hist(values, bins):
    counts = [0 for _ in range(len(bins) - 1)]
    for v in values:
        for i in range(len(bins) - 1):
            lo = bins[i]
            hi = bins[i + 1]
            last = i == len(bins) - 2
            if (v >= lo and v < hi) or (last and v == hi):
                counts[i] += 1
                break
    return [{'lo': bins[i], 'hi': bins[i + 1], 'count': counts[i]} for i in range(len(counts))]


def find_latest_ply(model_dir: Path, iteration=None):
    if model_dir.is_file() and model_dir.suffix.lower() == '.ply':
        return model_dir
    if iteration is not None:
        candidate = model_dir / 'point_cloud' / f'iteration_{iteration}' / 'point_cloud.ply'
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f'Missing point_cloud.ply for iteration {iteration}: {candidate}')
    candidates = sorted(model_dir.glob('point_cloud/iteration_*/point_cloud.ply'))
    if not candidates:
        raise FileNotFoundError(f'Could not find point_cloud.ply under {model_dir}')
    candidates.sort(key=lambda p: int(p.parent.name.split('_')[-1]))
    return candidates[-1]


def parse_ply_header(path: Path):
    with path.open('rb') as f:
        header_lines = []
        while True:
            line = f.readline()
            if not line:
                raise RuntimeError('Unexpected EOF while reading PLY header')
            s = line.decode('ascii', errors='strict').rstrip('\n')
            header_lines.append(s)
            if s == 'end_header':
                break
        header_size = f.tell()
    fmt = None
    vertex_count = None
    in_vertex = False
    props = []
    vertex_element_index = None
    for idx, line in enumerate(header_lines):
        parts = line.split()
        if not parts:
            continue
        if parts[0] == 'format':
            fmt = parts[1]
        elif parts[0] == 'element':
            in_vertex = parts[1] == 'vertex'
            if in_vertex:
                vertex_count = int(parts[2])
                vertex_element_index = idx
        elif parts[0] == 'property' and in_vertex:
            if parts[1] == 'list':
                raise RuntimeError('List properties are not supported for vertex element')
            props.append((parts[2], parts[1]))
    if fmt != 'binary_little_endian':
        raise RuntimeError(f'Unsupported PLY format: {fmt}')
    if vertex_count is None or vertex_element_index is None:
        raise RuntimeError('PLY vertex count not found')
    return header_lines, header_size, vertex_count, vertex_element_index, props


def make_struct(props):
    fmt_map = {
        'float': 'f', 'float32': 'f', 'double': 'd', 'float64': 'd',
        'uchar': 'B', 'uint8': 'B', 'char': 'b', 'int8': 'b',
        'ushort': 'H', 'uint16': 'H', 'short': 'h', 'int16': 'h',
        'uint': 'I', 'uint32': 'I', 'int': 'i', 'int32': 'i',
    }
    fmt = '<' + ''.join(fmt_map[t] for _, t in props)
    return struct.Struct(fmt), [n for n, _ in props]


def read_vertex_rows(path: Path, header_size, vertex_count, props):
    row_struct, names = make_struct(props)
    rows = []
    with path.open('rb') as f:
        f.seek(header_size)
        for _ in range(vertex_count):
            data = f.read(row_struct.size)
            if len(data) != row_struct.size:
                raise RuntimeError('Unexpected EOF while reading PLY vertices')
            vals = row_struct.unpack(data)
            rows.append(dict(zip(names, vals)))
    return rows


def write_pruned_ply(src_path: Path, dst_path: Path, header_lines, vertex_element_index, props, kept_rows):
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    row_struct, names = make_struct(props)
    new_header = list(header_lines)
    new_header[vertex_element_index] = f'element vertex {len(kept_rows)}'
    header_bytes = ('\n'.join(new_header) + '\n').encode('ascii')
    with dst_path.open('wb') as f:
        f.write(header_bytes)
        for row in kept_rows:
            f.write(row_struct.pack(*(row[name] for name in names)))


def load_initial_points(points3d_path: Path):
    pts = []
    with points3d_path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            pts.append((float(parts[1]), float(parts[2]), float(parts[3])))
    return np.asarray(pts, dtype=np.float32)


def compute_nearest_initial_distances(xyz: np.ndarray, initial_xyz: np.ndarray, chunk_size: int = 1024):
    if xyz.size == 0 or initial_xyz.size == 0:
        return None
    result = np.empty((xyz.shape[0],), dtype=np.float32)
    init = initial_xyz.astype(np.float32, copy=False)
    for start in range(0, xyz.shape[0], chunk_size):
        end = min(start + chunk_size, xyz.shape[0])
        chunk = xyz[start:end].astype(np.float32, copy=False)
        diff = chunk[:, None, :] - init[None, :, :]
        d2 = np.sum(diff * diff, axis=2)
        result[start:end] = np.sqrt(np.min(d2, axis=1))
    return result


def determine_prune_mask(mode, opacity_vals, max_scale_vals, orb_dist_vals, opacity_thr, scale_thr, orb_thr):
    low_opacity = opacity_vals < opacity_thr
    large_scale = max_scale_vals > scale_thr
    if orb_dist_vals is None:
        far_orb = np.zeros_like(low_opacity, dtype=bool)
    else:
        far_orb = orb_dist_vals > orb_thr

    if mode == 'opacity_only':
        mask = low_opacity
    elif mode == 'opacity_and_scale':
        mask = low_opacity & large_scale
    elif mode == 'opacity_and_orb_distance':
        mask = low_opacity & far_orb
    elif mode == 'opacity_scale_orb_distance':
        mask = low_opacity & large_scale & far_orb
    else:
        raise ValueError(f'Unsupported prune mode: {mode}')
    return mask, low_opacity, large_scale, far_orb


def copy_model_metadata(src_model_dir: Path, dst_model_dir: Path, selected_iteration_dir: Path, pruned_iteration_dir: Path):
    dst_model_dir.mkdir(parents=True, exist_ok=True)
    for name in COPY_FILES:
        src = src_model_dir / name
        if src.is_file():
            shutil.copy2(src, dst_model_dir / name)
    # preserve point_cloud directory with only the selected iteration
    pruned_iteration_dir.parent.mkdir(parents=True, exist_ok=True)


def suggested_commands(model_dir: Path, source_dir: Path, iteration: int):
    return {
        'render_command': f'cd /home/donghwi/Desktop/gaussian-splatting && conda run -n gaussian_splatting_cuda python render.py -m {model_dir} -s {source_dir} --iteration {iteration}',
        'metrics_command': f'cd /home/donghwi/Desktop/gaussian-splatting && conda run -n gaussian_splatting_cuda python metrics.py -m {model_dir}',
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', required=True, type=Path)
    ap.add_argument('--source-dir', required=True, type=Path)
    ap.add_argument('--output-dir', required=True, type=Path)
    ap.add_argument('--iteration', type=int, default=None)
    ap.add_argument('--mode', choices=sorted(PRUNE_MODES), required=True)
    ap.add_argument('--opacity-threshold', type=float, default=0.05)
    ap.add_argument('--scale-threshold', type=float, default=0.1)
    ap.add_argument('--orb-distance-threshold', type=float, default=0.2)
    ap.add_argument('--nearest-distance-chunk-size', type=int, default=1024)
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    ply_path = find_latest_ply(args.model_dir, args.iteration)
    iteration = int(ply_path.parent.name.split('_')[-1])
    header_lines, header_size, vertex_count, vertex_element_index, props = parse_ply_header(ply_path)
    rows = read_vertex_rows(ply_path, header_size, vertex_count, props)
    prop_names = [n for n, _ in props]
    if 'opacity' not in prop_names:
        raise RuntimeError("PLY missing 'opacity' property")
    scale_props = sorted([n for n in prop_names if n.startswith('scale_')], key=lambda x: int(x.split('_')[-1]))
    if not scale_props:
        raise RuntimeError('PLY missing scale_* properties')

    xyz = np.asarray([[float(r['x']), float(r['y']), float(r['z'])] for r in rows], dtype=np.float32)
    opacity_raw = np.asarray([float(r['opacity']) for r in rows], dtype=np.float32)
    opacity_vals = sigmoid(opacity_raw)
    scales = np.exp(np.asarray([[float(r[p]) for p in scale_props] for r in rows], dtype=np.float32))
    max_scale_vals = np.max(scales, axis=1)

    points3d_path = args.source_dir / 'sparse/0/points3D.txt'
    orb_dist_vals = None
    initial_xyz = None
    need_orb_distance = args.mode in {'opacity_and_orb_distance', 'opacity_scale_orb_distance'}
    if need_orb_distance and points3d_path.is_file():
        initial_xyz = load_initial_points(points3d_path)
        if initial_xyz.size > 0:
            orb_dist_vals = compute_nearest_initial_distances(xyz, initial_xyz, args.nearest_distance_chunk_size)

    prune_mask, low_opacity_mask, large_scale_mask, far_orb_mask = determine_prune_mask(
        args.mode,
        opacity_vals,
        max_scale_vals,
        orb_dist_vals,
        args.opacity_threshold,
        args.scale_threshold,
        args.orb_distance_threshold,
    )

    keep_mask = ~prune_mask
    kept_rows = [row for row, keep in zip(rows, keep_mask) if keep]
    removed_count = int(np.sum(prune_mask))
    kept_count = int(np.sum(keep_mask))

    output_iteration_dir = args.output_dir / 'point_cloud' / f'iteration_{iteration}'
    output_ply = output_iteration_dir / 'point_cloud.ply'
    report_json = args.output_dir / 'pruning_report.json'
    report_txt = args.output_dir / 'pruning_report.txt'
    args.output_dir.mkdir(parents=True, exist_ok=True)

    report = {
        'model_dir': str(args.model_dir),
        'source_dir': str(args.source_dir),
        'output_dir': str(args.output_dir),
        'input_ply': str(ply_path),
        'output_ply': str(output_ply),
        'iteration': iteration,
        'dry_run': bool(args.dry_run),
        'mode': args.mode,
        'thresholds': {
            'opacity_threshold': args.opacity_threshold,
            'scale_threshold': args.scale_threshold,
            'orb_distance_threshold': args.orb_distance_threshold,
        },
        'input_gaussian_count': len(rows),
        'kept_gaussian_count': kept_count,
        'removed_gaussian_count': removed_count,
        'removed_ratio': removed_count / len(rows) if rows else 0.0,
        'condition_counts': {
            'low_opacity_count': int(np.sum(low_opacity_mask)),
            'large_scale_count': int(np.sum(large_scale_mask)),
            'far_from_orb_count': int(np.sum(far_orb_mask)) if orb_dist_vals is not None else None,
        },
        'opacity_summary': summarize(opacity_vals.tolist()),
        'scale_max_summary': summarize(max_scale_vals.tolist()),
        'orb_distance_summary': summarize(orb_dist_vals.tolist()) if orb_dist_vals is not None else None,
        'opacity_histogram': make_hist(opacity_vals.tolist(), [0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]),
        'scale_histogram': make_hist(max_scale_vals.tolist(), [0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 10.0]),
        'suggestions': suggested_commands(args.output_dir, args.source_dir, iteration),
    }

    if not args.dry_run:
        existing_entries = list(args.output_dir.iterdir())
        if existing_entries:
            raise RuntimeError(f'Output dir already exists and is not empty: {args.output_dir}')
        copy_model_metadata(args.model_dir, args.output_dir, ply_path.parent, output_iteration_dir)
        write_pruned_ply(ply_path, output_ply, header_lines, vertex_element_index, props, kept_rows)
        report_json.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        lines = []
        lines.append('== 3DGS Pruning Report ==')
        lines.append(f'mode: {args.mode}')
        lines.append(f'dry_run: {args.dry_run}')
        lines.append(f'input_ply: {ply_path}')
        lines.append(f'output_ply: {output_ply}')
        lines.append(f'input_gaussian_count: {len(rows)}')
        lines.append(f'kept_gaussian_count: {kept_count}')
        lines.append(f'removed_gaussian_count: {removed_count}')
        lines.append(f'removed_ratio: {report["removed_ratio"]:.6f}')
        lines.append(f'low_opacity_count: {report["condition_counts"]["low_opacity_count"]}')
        lines.append(f'large_scale_count: {report["condition_counts"]["large_scale_count"]}')
        if report['condition_counts']['far_from_orb_count'] is not None:
            lines.append(f'far_from_orb_count: {report["condition_counts"]["far_from_orb_count"]}')
        lines.append('render_command:')
        lines.append(f'  {report["suggestions"]["render_command"]}')
        lines.append('metrics_command:')
        lines.append(f'  {report["suggestions"]["metrics_command"]}')
        report_txt.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    else:
        report_json.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        report_txt.write_text(
            '\n'.join([
                '== 3DGS Pruning Report (Dry Run) ==',
                f'mode: {args.mode}',
                f'input_ply: {ply_path}',
                f'input_gaussian_count: {len(rows)}',
                f'kept_gaussian_count: {kept_count}',
                f'removed_gaussian_count: {removed_count}',
                f'removed_ratio: {report["removed_ratio"]:.6f}',
                f'low_opacity_count: {report["condition_counts"]["low_opacity_count"]}',
                f'large_scale_count: {report["condition_counts"]["large_scale_count"]}',
                f'far_from_orb_count: {report["condition_counts"]["far_from_orb_count"]}',
                'render_command:',
                f'  {report["suggestions"]["render_command"]}',
                'metrics_command:',
                f'  {report["suggestions"]["metrics_command"]}',
            ]) + '\n',
            encoding='utf-8'
        )

    print(report_txt.read_text(encoding='utf-8'))
    print(f'pruning_report.json: {report_json}')
    print(f'pruning_report.txt: {report_txt}')
    if args.dry_run:
        print('[INFO] dry-run only; no pruned PLY was written')


if __name__ == '__main__':
    main()
