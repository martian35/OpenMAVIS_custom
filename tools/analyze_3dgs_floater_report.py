#!/usr/bin/env python3
import argparse
import json
import math
import os
import random
import struct
from pathlib import Path


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def percentile(sorted_vals, q):
    if not sorted_vals:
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
        return {"count": 0}
    return {
        "count": len(vals),
        "min": vals[0],
        "p5": percentile(vals, 0.05),
        "p25": percentile(vals, 0.25),
        "median": percentile(vals, 0.5),
        "p75": percentile(vals, 0.75),
        "p95": percentile(vals, 0.95),
        "max": vals[-1],
        "mean": sum(vals) / len(vals),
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
    return [
        {"lo": bins[i], "hi": bins[i + 1], "count": counts[i]}
        for i in range(len(counts))
    ]


def find_latest_ply(model_dir: Path) -> Path:
    if model_dir.is_file() and model_dir.suffix.lower() == ".ply":
        return model_dir
    candidates = sorted(model_dir.glob("point_cloud/iteration_*/point_cloud.ply"), key=lambda p: p.parent.name)
    if candidates:
        def iter_num(p):
            try:
                return int(p.parent.name.split("_")[-1])
            except Exception:
                return -1
        candidates.sort(key=iter_num)
        return candidates[-1]
    direct = model_dir / "point_cloud.ply"
    if direct.is_file():
        return direct
    raise FileNotFoundError(f"Could not find point_cloud.ply under {model_dir}")


def parse_ply_header(path: Path):
    with path.open("rb") as f:
        header_lines = []
        while True:
            line = f.readline()
            if not line:
                raise RuntimeError("Unexpected EOF while reading PLY header")
            s = line.decode("ascii", errors="strict").rstrip("\n")
            header_lines.append(s)
            if s == "end_header":
                break
        header_size = f.tell()
    if not header_lines or header_lines[0].strip() != "ply":
        raise RuntimeError("Not a PLY file")
    fmt = None
    vertex_count = None
    in_vertex = False
    props = []
    for line in header_lines[1:]:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "format":
            fmt = parts[1]
        elif parts[0] == "element":
            in_vertex = parts[1] == "vertex"
            if in_vertex:
                vertex_count = int(parts[2])
        elif parts[0] == "property" and in_vertex:
            if parts[1] == "list":
                raise RuntimeError("List properties are not supported for vertex element")
            props.append((parts[2], parts[1]))
    if fmt != "binary_little_endian":
        raise RuntimeError(f"Unsupported PLY format: {fmt}")
    if vertex_count is None:
        raise RuntimeError("PLY vertex count not found")
    return header_size, vertex_count, props


def read_vertex_rows(path: Path, header_size, vertex_count, props):
    fmt_map = {
        "float": "f",
        "float32": "f",
        "double": "d",
        "float64": "d",
        "uchar": "B",
        "uint8": "B",
        "char": "b",
        "int8": "b",
        "ushort": "H",
        "uint16": "H",
        "short": "h",
        "int16": "h",
        "uint": "I",
        "uint32": "I",
        "int": "i",
        "int32": "i",
    }
    fmt = "<" + "".join(fmt_map[t] for _, t in props)
    row_struct = struct.Struct(fmt)
    names = [n for n, _ in props]
    rows = []
    with path.open("rb") as f:
        f.seek(header_size)
        for _ in range(vertex_count):
            data = f.read(row_struct.size)
            if len(data) != row_struct.size:
                raise RuntimeError("Unexpected EOF while reading PLY vertices")
            vals = row_struct.unpack(data)
            rows.append(dict(zip(names, vals)))
    return rows


def load_initial_points(points3d_path: Path):
    pts = []
    with points3d_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            pts.append((float(parts[1]), float(parts[2]), float(parts[3])))
    return pts


def sample_nearest_distances(gaussian_xyz, initial_xyz, max_samples):
    if not gaussian_xyz or not initial_xyz:
        return None
    sample_count = min(max_samples, len(gaussian_xyz))
    if sample_count < len(gaussian_xyz):
        rng = random.Random(0)
        sample_idx = rng.sample(range(len(gaussian_xyz)), sample_count)
        sampled = [gaussian_xyz[i] for i in sample_idx]
    else:
        sampled = list(gaussian_xyz)
    dists = []
    for gx, gy, gz in sampled:
        best = None
        for px, py, pz in initial_xyz:
            dx = gx - px
            dy = gy - py
            dz = gz - pz
            d2 = dx*dx + dy*dy + dz*dz
            if best is None or d2 < best:
                best = d2
        dists.append(math.sqrt(best) if best is not None else float('nan'))
    return {
        "sample_count": sample_count,
        "stats": summarize(dists),
    }


def find_render_eval_suggestions(model_dir: Path, source_dir: Path):
    return {
        "render_command": f"cd /home/donghwi/Desktop/gaussian-splatting && conda run -n gaussian_splatting_cuda python render.py -m {model_dir} -s {source_dir}",
        "metrics_command": f"cd /home/donghwi/Desktop/gaussian-splatting && conda run -n gaussian_splatting_cuda python metrics.py -m {model_dir}",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--source-dir", required=True, type=Path)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--opacity-threshold", type=float, default=0.05)
    ap.add_argument("--large-scale-threshold", type=float, default=0.1)
    ap.add_argument("--nearest-initial-samples", type=int, default=5000)
    ap.add_argument("--skip-nearest-initial-distance", action="store_true")
    args = ap.parse_args()

    model_dir = args.model_dir
    source_dir = args.source_dir
    ply_path = find_latest_ply(model_dir)
    out_dir = args.output_dir or model_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    report_json = out_dir / "floater_report.json"
    report_txt = out_dir / "floater_report.txt"

    points3d_path = source_dir / "sparse/0/points3D.txt"
    if not points3d_path.is_file():
        raise FileNotFoundError(f"Missing source points3D.txt: {points3d_path}")

    header_size, vertex_count, props = parse_ply_header(ply_path)
    rows = read_vertex_rows(ply_path, header_size, vertex_count, props)
    prop_names = [n for n, _ in props]
    if "opacity" not in prop_names:
        raise RuntimeError("PLY is missing 'opacity' property")
    scale_props = sorted([n for n in prop_names if n.startswith("scale_")], key=lambda x: int(x.split("_")[-1]))
    if not scale_props:
        raise RuntimeError("PLY is missing scale_* properties")

    xyz = [(float(r["x"]), float(r["y"]), float(r["z"])) for r in rows]
    opacity_raw = [float(r["opacity"]) for r in rows]
    opacity_sigmoid = [sigmoid(v) for v in opacity_raw]
    scales_xyz = [[math.exp(float(r[p])) for p in scale_props] for r in rows]
    scale_max = [max(v) for v in scales_xyz]
    scale_mean = [sum(v) / len(v) for v in scales_xyz]

    opacity_bins = [0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
    scale_bins = [0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 10.0]

    low_opacity_count = sum(1 for v in opacity_sigmoid if v < args.opacity_threshold)
    large_scale_count = sum(1 for v in scale_max if v > args.large_scale_threshold)

    nearest_initial = None
    if not args.skip_nearest_initial_distance:
        initial_xyz = load_initial_points(points3d_path)
        nearest_initial = sample_nearest_distances(xyz, initial_xyz, args.nearest_initial_samples)

    report = {
        "model_dir": str(model_dir),
        "source_dir": str(source_dir),
        "ply_path": str(ply_path),
        "point_cloud_iteration": ply_path.parent.name,
        "gaussian_count": len(rows),
        "property_names": prop_names,
        "opacity": {
            "threshold": args.opacity_threshold,
            "low_opacity_count": low_opacity_count,
            "low_opacity_ratio": low_opacity_count / len(rows) if rows else 0.0,
            "raw_summary": summarize(opacity_raw),
            "sigmoid_summary": summarize(opacity_sigmoid),
            "histogram": make_hist(opacity_sigmoid, opacity_bins),
        },
        "scale": {
            "threshold_max_axis": args.large_scale_threshold,
            "large_scale_count": large_scale_count,
            "large_scale_ratio": large_scale_count / len(rows) if rows else 0.0,
            "max_axis_summary": summarize(scale_max),
            "mean_axis_summary": summarize(scale_mean),
            "histogram": make_hist(scale_max, scale_bins),
        },
        "nearest_initial_point_distance": nearest_initial,
        "suggestions": find_render_eval_suggestions(model_dir, source_dir),
        "notes": {
            "opacity_interpretation": "Saved PLY stores raw opacity logits; report includes both raw values and sigmoid-activated opacity.",
            "scale_interpretation": "Saved PLY stores log-scales; report converts them with exp() before histogramming and thresholding.",
            "floater_hint": "Large-scale and/or low-opacity Gaussians far from initial ORB points are common floater candidates.",
        },
    }

    report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    lines = []
    lines.append("== 3DGS Floater Report ==")
    lines.append(f"model_dir: {model_dir}")
    lines.append(f"source_dir: {source_dir}")
    lines.append(f"ply_path: {ply_path}")
    lines.append(f"gaussian_count: {len(rows)}")
    lines.append(f"low_opacity_threshold: {args.opacity_threshold}")
    lines.append(f"low_opacity_count: {low_opacity_count}")
    lines.append(f"large_scale_threshold_max_axis: {args.large_scale_threshold}")
    lines.append(f"large_scale_count: {large_scale_count}")
    sig = report['opacity']['sigmoid_summary']
    lines.append(f"opacity_sigmoid mean/median/p95/max: {sig['mean']:.6f} / {sig['median']:.6f} / {sig['p95']:.6f} / {sig['max']:.6f}")
    sc = report['scale']['max_axis_summary']
    lines.append(f"scale_max mean/median/p95/max: {sc['mean']:.6f} / {sc['median']:.6f} / {sc['p95']:.6f} / {sc['max']:.6f}")
    if nearest_initial is not None:
        nd = nearest_initial['stats']
        lines.append(f"nearest_initial_point_distance sample_count: {nearest_initial['sample_count']}")
        lines.append(f"nearest_initial_point_distance mean/median/p95/max: {nd['mean']:.6f} / {nd['median']:.6f} / {nd['p95']:.6f} / {nd['max']:.6f}")
    lines.append("opacity_histogram:")
    for b in report['opacity']['histogram']:
        lines.append(f"  [{b['lo']:.3f}, {b['hi']:.3f}]: {b['count']}")
    lines.append("scale_histogram_max_axis:")
    for b in report['scale']['histogram']:
        lines.append(f"  [{b['lo']:.3f}, {b['hi']:.3f}]: {b['count']}")
    lines.append("render_command:")
    lines.append(f"  {report['suggestions']['render_command']}")
    lines.append("metrics_command:")
    lines.append(f"  {report['suggestions']['metrics_command']}")
    report_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines))
    print(f"floater_report.json: {report_json}")
    print(f"floater_report.txt: {report_txt}")


if __name__ == "__main__":
    main()
