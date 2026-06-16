#!/usr/bin/env python3
import argparse
import math
from pathlib import Path
from statistics import mean, median


def resolve_sparse(path_str: str):
    path = Path(path_str).expanduser().resolve()
    if (path / "points3D.txt").is_file():
        return path
    if (path / "sparse" / "0" / "points3D.txt").is_file():
        return path / "sparse" / "0"
    if (path / "sparse_slam_cam" / "0" / "points3D.txt").is_file():
        return path / "sparse_slam_cam" / "0"
    if (path / "sparse_slam_cam" / "0" / "points3D.txt").is_file():
        return path / "sparse_slam_cam" / "0"
    raise FileNotFoundError(f"Could not resolve points3D.txt from: {path}")


def parse_points3d(path: Path):
    points = []
    errors = []
    track_lengths = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 8:
                continue
            x, y, z = [float(parts[i]) for i in range(1, 4)]
            err = float(parts[7])
            track = parts[8:]
            track_len = len(track) // 2
            points.append((x, y, z))
            errors.append(err)
            track_lengths.append(track_len)
    return points, errors, track_lengths


def vec_sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def vec_norm(v):
    return math.sqrt(sum(x * x for x in v))


def summarize(points):
    if not points:
        return None
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    zs = [p[2] for p in points]
    bbox_min = (min(xs), min(ys), min(zs))
    bbox_max = (max(xs), max(ys), max(zs))
    centroid = (mean(xs), mean(ys), mean(zs))
    diag = vec_norm(vec_sub(bbox_max, bbox_min))
    radial = [vec_norm(vec_sub(p, centroid)) for p in points]
    return {
        "count": len(points),
        "bbox_min": bbox_min,
        "bbox_max": bbox_max,
        "centroid": centroid,
        "scale": diag,
        "median_radius_from_centroid": median(radial) if radial else float("nan"),
    }


def format_tuple(v):
    if v is None:
        return "n/a"
    return "(" + ", ".join(f"{x:.6f}" for x in v) + ")"


def inspect(path_str: str):
    sparse_dir = resolve_sparse(path_str)
    points, errors, tracks = parse_points3d(sparse_dir / "points3D.txt")
    summary = summarize(points)
    finite_count = sum(1 for p in points if all(math.isfinite(v) for v in p))
    print(f"[model] {path_str}")
    print(f"  sparse_dir: {sparse_dir}")
    print(f"  point count: {summary['count'] if summary else 0}")
    print(f"  finite point count: {finite_count}")
    print(f"  point cloud bbox min: {format_tuple(summary['bbox_min'] if summary else None)}")
    print(f"  point cloud bbox max: {format_tuple(summary['bbox_max'] if summary else None)}")
    print(f"  point cloud centroid: {format_tuple(summary['centroid'] if summary else None)}")
    print(f"  point cloud scale: {summary['scale'] if summary else float('nan'):.6f}")
    print(
        "  median radius from centroid: "
        f"{summary['median_radius_from_centroid'] if summary else float('nan'):.6f}"
    )
    print(f"  error min/mean/max: {min(errors) if errors else float('nan'):.6f}, {mean(errors) if errors else float('nan'):.6f}, {max(errors) if errors else float('nan'):.6f}")
    print(f"  track length min/mean/median/max: {min(tracks) if tracks else 0}, {mean(tracks) if tracks else float('nan'):.3f}, {median(tracks) if tracks else float('nan'):.3f}, {max(tracks) if tracks else 0}")


def main():
    parser = argparse.ArgumentParser(description="Inspect points3D.txt from one or two sparse models.")
    parser.add_argument("paths", nargs="+", help="One or two sparse/0 directories or output directories")
    args = parser.parse_args()
    for idx, path_str in enumerate(args.paths):
        if idx:
            print()
        inspect(path_str)


if __name__ == "__main__":
    main()
