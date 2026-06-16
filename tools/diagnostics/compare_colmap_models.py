#!/usr/bin/env python3
import argparse
import csv
import json
import math
import re
from pathlib import Path
from statistics import mean, median


def resolve_output_and_sparse(path_str: str):
    path = Path(path_str).expanduser().resolve()
    if (path / "cameras.txt").is_file() and (path / "images.txt").is_file():
        sparse_dir = path
        output_dir = path.parent.parent if path.name == "0" and path.parent.name == "sparse" else None
        return output_dir, sparse_dir
    if (path / "sparse" / "0" / "cameras.txt").is_file():
        return path, path / "sparse" / "0"
    if (path / "sparse_slam_cam" / "0" / "images.txt").is_file():
        return path, path / "sparse_slam_cam" / "0"
    if (path / "sparse_slam_cam" / "0" / "images.txt").is_file():
        return path, path / "sparse_slam_cam" / "0"
    raise FileNotFoundError(f"Could not resolve sparse model from: {path}")


def resolve_related_orb_export(output_dir: Path):
    if not output_dir:
        return None
    direct = output_dir / "keyframes.jsonl"
    if direct.is_file():
        return output_dir
    if output_dir.parts[-3:-1] == ("orb_gs_bridge", "3dgs_data"):
        seq_name = output_dir.name
        candidates = [seq_name]
        for suffix in ("_colored", "_mps_full_100", "_mps_full_500"):
            if seq_name.endswith(suffix):
                candidates.append(seq_name[: -len(suffix)])
        runs_root = output_dir.parent.parent / "runs"
        for cand in candidates:
            orb_export = runs_root / cand / "orb_export"
            if (orb_export / "keyframes.jsonl").is_file():
                return orb_export
    return None


def parse_timestamp_ns_from_name(name: str):
    stem = Path(name).stem
    if stem.isdigit():
        return int(stem)
    match = re.search(r"(\d{9,})", stem)
    if match:
        return int(match.group(1))
    return None


def parse_cameras_txt(path: Path):
    cameras = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 5:
                continue
            camera_id = int(parts[0])
            model = parts[1]
            width = int(parts[2])
            height = int(parts[3])
            params = [float(v) for v in parts[4:]]
            cameras.append(
                {
                    "camera_id": camera_id,
                    "model": model,
                    "width": width,
                    "height": height,
                    "params": params,
                }
            )
    return cameras


def parse_images_txt(path: Path):
    images = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 10:
                continue
            image_id = int(parts[0])
            qw, qx, qy, qz = [float(v) for v in parts[1:5]]
            tx, ty, tz = [float(v) for v in parts[5:8]]
            camera_id = int(parts[8])
            image_name = parts[9]
            images.append(
                {
                    "image_id": image_id,
                    "qvec": (qw, qx, qy, qz),
                    "tvec": (tx, ty, tz),
                    "camera_id": camera_id,
                    "image_name": image_name,
                }
            )
    return images


def parse_points3d_txt(path: Path):
    points = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            points.append((float(parts[1]), float(parts[2]), float(parts[3])))
    return points


def qvec_to_rotmat(qw, qx, qy, qz):
    norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if norm == 0:
        return None
    qw, qx, qy, qz = [v / norm for v in (qw, qx, qy, qz)]
    return [
        [
            1 - 2 * (qy * qy + qz * qz),
            2 * (qx * qy - qz * qw),
            2 * (qx * qz + qy * qw),
        ],
        [
            2 * (qx * qy + qz * qw),
            1 - 2 * (qx * qx + qz * qz),
            2 * (qy * qz - qx * qw),
        ],
        [
            2 * (qx * qz - qy * qw),
            2 * (qy * qz + qx * qw),
            1 - 2 * (qx * qx + qy * qy),
        ],
    ]


def transpose3(r):
    return [[r[j][i] for j in range(3)] for i in range(3)]


def matvec3(r, t):
    return (
        r[0][0] * t[0] + r[0][1] * t[1] + r[0][2] * t[2],
        r[1][0] * t[0] + r[1][1] * t[1] + r[1][2] * t[2],
        r[2][0] * t[0] + r[2][1] * t[1] + r[2][2] * t[2],
    )


def camera_center_from_w2c(qvec, tvec):
    r = qvec_to_rotmat(*qvec)
    if r is None:
        return None
    r_t = transpose3(r)
    x, y, z = matvec3(r_t, tvec)
    return (-x, -y, -z)


def vec_norm(v):
    return math.sqrt(sum(x * x for x in v))


def vec_sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def summarize_points(points):
    if not points:
        return None
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    zs = [p[2] for p in points]
    bbox_min = (min(xs), min(ys), min(zs))
    bbox_max = (max(xs), max(ys), max(zs))
    centroid = (mean(xs), mean(ys), mean(zs))
    diag = vec_norm(vec_sub(bbox_max, bbox_min))
    return {
        "count": len(points),
        "bbox_min": bbox_min,
        "bbox_max": bbox_max,
        "centroid": centroid,
        "scale": diag,
    }


def load_rgb_match_summary(output_dir: Path):
    if not output_dir:
        return []
    path = output_dir / "rgb_match_summary.csv"
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_keyframes_jsonl(output_dir: Path):
    output_dir = resolve_related_orb_export(output_dir)
    if not output_dir:
        return []
    path = output_dir / "keyframes.jsonl"
    if not path.is_file():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def matching_rate(images, output_dir):
    rows = load_rgb_match_summary(output_dir)
    if rows:
        names = {r.get("image_name") for r in rows if r.get("image_name")}
        matched = len(names)
        return {
            "source": "rgb_match_summary.csv",
            "matched": matched,
            "total": len(images),
            "rate": matched / len(images) if images else float("nan"),
        }

    keyframes = load_keyframes_jsonl(output_dir)
    if keyframes:
        name_set = {img["image_name"] for img in images}
        matched = 0
        for row in keyframes:
            ts_ns = row.get("timestamp_ns")
            if ts_ns is None and "timestamp" in row:
                ts_ns = int(round(float(row["timestamp"]) * 1e9))
            if ts_ns is None:
                continue
            if f"{ts_ns}.png" in name_set:
                matched += 1
        return {
            "source": "keyframes.jsonl",
            "matched": matched,
            "total": len(images),
            "rate": matched / len(images) if images else float("nan"),
        }

    parsed = sum(1 for img in images if parse_timestamp_ns_from_name(img["image_name"]) is not None)
    return {
        "source": "image_filename_only",
        "matched": parsed,
        "total": len(images),
        "rate": parsed / len(images) if images else float("nan"),
    }


def collect_stats(path_str: str):
    output_dir, sparse_dir = resolve_output_and_sparse(path_str)
    cameras = parse_cameras_txt(sparse_dir / "cameras.txt") if (sparse_dir / "cameras.txt").is_file() else []
    images = parse_images_txt(sparse_dir / "images.txt")
    points = parse_points3d_txt(sparse_dir / "points3D.txt")

    qnorms = [vec_norm(img["qvec"]) for img in images]
    centers = [camera_center_from_w2c(img["qvec"], img["tvec"]) for img in images]
    centers = [c for c in centers if c is not None and all(math.isfinite(v) for v in c)]
    steps = [vec_norm(vec_sub(centers[i], centers[i - 1])) for i in range(1, len(centers))]
    traj_len = sum(steps)

    cam0 = cameras[0] if cameras else None
    if cam0 and len(cam0["params"]) >= 4:
        fx, fy, cx, cy = cam0["params"][:4]
    else:
        fx = fy = cx = cy = float("nan")

    point_stats = summarize_points(points)
    match = matching_rate(images, output_dir)

    return {
        "input": path_str,
        "output_dir": str(output_dir) if output_dir else "n/a",
        "sparse_dir": str(sparse_dir),
        "number_of_cameras": len(cameras),
        "number_of_images": len(images),
        "number_of_valid_poses": len(centers),
        "image_resolution": f"{cam0['width']}x{cam0['height']}" if cam0 else "n/a",
        "camera_model": cam0["model"] if cam0 else "n/a",
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "quaternion_norm_min": min(qnorms) if qnorms else float("nan"),
        "quaternion_norm_mean": mean(qnorms) if qnorms else float("nan"),
        "quaternion_norm_max": max(qnorms) if qnorms else float("nan"),
        "trajectory_length": traj_len,
        "median_camera_step": median(steps) if steps else float("nan"),
        "point_count": point_stats["count"] if point_stats else 0,
        "point_cloud_bbox_min": point_stats["bbox_min"] if point_stats else None,
        "point_cloud_bbox_max": point_stats["bbox_max"] if point_stats else None,
        "point_cloud_centroid": point_stats["centroid"] if point_stats else None,
        "point_cloud_scale": point_stats["scale"] if point_stats else float("nan"),
        "timestamp_match_source": match["source"],
        "filename_pose_timestamp_matching_rate": match["rate"],
        "filename_pose_timestamp_matching": f"{match['matched']}/{match['total']}",
    }


def format_tuple(v):
    if v is None:
        return "n/a"
    return "(" + ", ".join(f"{x:.6f}" for x in v) + ")"


def print_stats(label, stats):
    print(f"[{label}] {stats['input']}")
    print(f"  sparse_dir: {stats['sparse_dir']}")
    print(f"  output_dir: {stats['output_dir']}")
    print(f"  number of cameras: {stats['number_of_cameras']}")
    print(f"  number of images: {stats['number_of_images']}")
    print(f"  number of valid poses: {stats['number_of_valid_poses']}")
    print(f"  image resolution: {stats['image_resolution']}")
    print(f"  camera model: {stats['camera_model']}")
    print(f"  fx, fy, cx, cy: {stats['fx']:.9f}, {stats['fy']:.9f}, {stats['cx']:.9f}, {stats['cy']:.9f}")
    print(
        "  quaternion norm min/mean/max: "
        f"{stats['quaternion_norm_min']:.9f}, {stats['quaternion_norm_mean']:.9f}, {stats['quaternion_norm_max']:.9f}"
    )
    print(f"  trajectory length: {stats['trajectory_length']:.6f}")
    print(f"  median camera step: {stats['median_camera_step']:.6f}")
    print(f"  point count: {stats['point_count']}")
    print(f"  point cloud bbox min: {format_tuple(stats['point_cloud_bbox_min'])}")
    print(f"  point cloud bbox max: {format_tuple(stats['point_cloud_bbox_max'])}")
    print(f"  point cloud centroid: {format_tuple(stats['point_cloud_centroid'])}")
    print(f"  point cloud scale: {stats['point_cloud_scale']:.6f}")
    print(
        "  filename timestamp <-> pose timestamp matching rate: "
        f"{stats['filename_pose_timestamp_matching_rate']:.3%} "
        f"({stats['filename_pose_timestamp_matching']}, source={stats['timestamp_match_source']})"
    )


def print_delta(a, b):
    print("[delta] second - first")
    print(f"  images: {b['number_of_images'] - a['number_of_images']}")
    print(f"  valid poses: {b['number_of_valid_poses'] - a['number_of_valid_poses']}")
    print(f"  trajectory length: {b['trajectory_length'] - a['trajectory_length']:.6f}")
    print(f"  median camera step: {b['median_camera_step'] - a['median_camera_step']:.6f}")
    print(f"  point count: {b['point_count'] - a['point_count']}")
    print(f"  point cloud scale: {b['point_cloud_scale'] - a['point_cloud_scale']:.6f}")


def main():
    parser = argparse.ArgumentParser(description="Compare two COLMAP-style sparse models or output directories.")
    parser.add_argument("first", help="First sparse/0 directory or output directory")
    parser.add_argument("second", help="Second sparse/0 directory or output directory")
    args = parser.parse_args()

    first = collect_stats(args.first)
    second = collect_stats(args.second)
    print_stats("first", first)
    print()
    print_stats("second", second)
    print()
    print_delta(first, second)


if __name__ == "__main__":
    main()
