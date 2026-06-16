#!/usr/bin/env python3
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def parse_cameras_txt(path: Path):
    cameras = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        cam_id = int(parts[0])
        model = parts[1]
        width = int(parts[2])
        height = int(parts[3])
        params = [float(v) for v in parts[4:]]
        if model == "PINHOLE":
            fx, fy, cx, cy = params[:4]
        elif model == "SIMPLE_PINHOLE":
            fx = fy = params[0]
            cx, cy = params[1:3]
        else:
            raise ValueError(f"Unsupported camera model for sparse depth export: {model}")
        cameras[cam_id] = {
            "model": model,
            "width": width,
            "height": height,
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy,
        }
    return cameras


def qvec2rotmat(qvec):
    w, x, y, z = qvec
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
    ], dtype=np.float64)


def parse_images_txt(path: Path):
    images = []
    lines = path.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 10:
            continue
        image_id = int(parts[0])
        qvec = np.array([float(v) for v in parts[1:5]], dtype=np.float64)
        tvec = np.array([float(v) for v in parts[5:8]], dtype=np.float64)
        cam_id = int(parts[8])
        image_name = parts[9]
        images.append({
            "image_id": image_id,
            "qvec": qvec,
            "tvec": tvec,
            "camera_id": cam_id,
            "image_name": image_name,
        })
        if i < len(lines):
            i += 1
    return images


def parse_points3d_txt(path: Path):
    ids = []
    xyz = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 4:
            continue
        ids.append(int(parts[0]))
        xyz.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return np.asarray(ids, dtype=np.int64), np.asarray(xyz, dtype=np.float64)


def load_rgb_match_summary(path: Path):
    rows = {}
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows[row["image_name"]] = row
    return rows


def percentile(values, q):
    if not values:
        return float("nan")
    vals = sorted(float(v) for v in values)
    pos = (len(vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return vals[lo]
    frac = pos - lo
    return vals[lo] * (1.0 - frac) + vals[hi] * frac


def write_overlay(image_path: Path, uv: np.ndarray, out_path: Path, max_points: int = 500):
    if uv.shape[0] == 0:
        return
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    if uv.shape[0] > max_points:
        idx = np.linspace(0, uv.shape[0] - 1, max_points).astype(int)
        uv = uv[idx]
    for u, v in uv:
        r = 2
        draw.ellipse((u - r, v - r, u + r, v + r), outline=(255, 64, 64), width=1)
    image.save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-dir", required=True, type=Path)
    ap.add_argument("--orb-export-dir", required=True, type=Path)
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--min-depth", type=float, default=0.0)
    ap.add_argument("--max-depth", type=float, default=1.0e9)
    ap.add_argument("--min-valid-points", type=int, default=20)
    ap.add_argument("--max-vis", type=int, default=10)
    args = ap.parse_args()

    source_dir = args.source_dir
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    depth_dir = output_dir / "sparse_depth"
    mask_dir = output_dir / "sparse_mask"
    vis_dir = output_dir / "vis"
    depth_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)

    cameras = parse_cameras_txt(source_dir / "sparse/0/cameras.txt")
    images = parse_images_txt(source_dir / "sparse/0/images.txt")
    point_ids, points_xyz = parse_points3d_txt(source_dir / "sparse/0/points3D.txt")
    rgb_match = load_rgb_match_summary(source_dir / "rgb_match_summary.csv")

    summary_rows = []
    low_coverage_rows = []
    coverage_values = []
    valid_pixels_values = []

    for idx, image_info in enumerate(images):
        image_name = image_info["image_name"]
        cam = cameras[image_info["camera_id"]]
        R = qvec2rotmat(image_info["qvec"])
        t = image_info["tvec"].reshape(3, 1)
        x_c = (R @ points_xyz.T) + t
        z = x_c[2]
        finite = np.isfinite(x_c).all(axis=0)
        valid = finite & (z > args.min_depth) & (z < args.max_depth)

        if np.any(valid):
            uv_x = cam["fx"] * (x_c[0, valid] / z[valid]) + cam["cx"]
            uv_y = cam["fy"] * (x_c[1, valid] / z[valid]) + cam["cy"]
            in_bounds = (
                np.isfinite(uv_x) & np.isfinite(uv_y) &
                (uv_x >= 0) & (uv_x < cam["width"]) &
                (uv_y >= 0) & (uv_y < cam["height"])
            )
            uv_x = uv_x[in_bounds]
            uv_y = uv_y[in_bounds]
            depth_vals = z[valid][in_bounds]
        else:
            uv_x = np.empty((0,), dtype=np.float64)
            uv_y = np.empty((0,), dtype=np.float64)
            depth_vals = np.empty((0,), dtype=np.float64)

        depth_map = np.full((cam["height"], cam["width"]), np.nan, dtype=np.float32)
        mask_map = np.zeros((cam["height"], cam["width"]), dtype=np.uint8)
        if depth_vals.size > 0:
            pix_x = np.floor(uv_x).astype(np.int32)
            pix_y = np.floor(uv_y).astype(np.int32)
            order = np.argsort(depth_vals)
            pix_x = pix_x[order]
            pix_y = pix_y[order]
            depth_vals = depth_vals[order]
            for px, py, depth in zip(pix_x, pix_y, depth_vals):
                if mask_map[py, px] == 0:
                    depth_map[py, px] = float(depth)
                    mask_map[py, px] = 1

        valid_pixel_count = int(mask_map.sum())
        coverage_ratio = valid_pixel_count / float(cam["width"] * cam["height"])
        depth_valid = depth_map[mask_map.astype(bool)]

        np.save(depth_dir / f"{Path(image_name).stem}.npy", depth_map)
        np.save(mask_dir / f"{Path(image_name).stem}.npy", mask_map)

        if idx < args.max_vis and valid_pixel_count > 0:
            coords = np.column_stack(np.where(mask_map > 0))[:, ::-1].astype(np.float32)
            write_overlay(source_dir / "images" / image_name, coords, vis_dir / image_name)

        row = {
            "image_name": image_name,
            "rgb_timestamp": rgb_match.get(image_name, {}).get("rgb_timestamp", ""),
            "pose_timestamp": rgb_match.get(image_name, {}).get("pose_timestamp", ""),
            "projected_points": int(depth_vals.size),
            "valid_sparse_depth_pixels": valid_pixel_count,
            "coverage_ratio": coverage_ratio,
            "min_depth": float(np.min(depth_valid)) if depth_valid.size else float("nan"),
            "median_depth": float(np.median(depth_valid)) if depth_valid.size else float("nan"),
            "p95_depth": percentile(depth_valid.tolist(), 0.95) if depth_valid.size else float("nan"),
            "max_depth": float(np.max(depth_valid)) if depth_valid.size else float("nan"),
            "skipped_reason": "" if valid_pixel_count > 0 else "no_valid_projected_points",
        }
        summary_rows.append(row)
        coverage_values.append(coverage_ratio)
        valid_pixels_values.append(valid_pixel_count)
        if valid_pixel_count < args.min_valid_points:
            low_coverage_rows.append(row)

    csv_path = output_dir / "sparse_depth_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    global_summary = {
        "source_dir": str(source_dir),
        "orb_export_dir": str(args.orb_export_dir),
        "output_dir": str(output_dir),
        "image_count": len(summary_rows),
        "point_count": int(points_xyz.shape[0]),
        "median_valid_sparse_depth_pixels_per_image": float(np.median(valid_pixels_values)) if valid_pixels_values else float("nan"),
        "median_coverage_ratio": float(np.median(coverage_values)) if coverage_values else float("nan"),
        "frames_below_min_valid_points": len(low_coverage_rows),
        "min_valid_points_threshold": args.min_valid_points,
        "top20_lowest_coverage_frames": sorted(low_coverage_rows, key=lambda r: (r["coverage_ratio"], r["valid_sparse_depth_pixels"]))[:20],
        "per_image_summary_csv": str(csv_path),
    }

    json_path = output_dir / "sparse_depth_summary.json"
    json_path.write_text(json.dumps(global_summary, indent=2) + "\n", encoding="utf-8")

    txt_lines = [
        "== Sparse ORB Depth Summary ==",
        f"source_dir: {source_dir}",
        f"orb_export_dir: {args.orb_export_dir}",
        f"output_dir: {output_dir}",
        f"image_count: {global_summary['image_count']}",
        f"point_count: {global_summary['point_count']}",
        f"median_valid_sparse_depth_pixels_per_image: {global_summary['median_valid_sparse_depth_pixels_per_image']}",
        f"median_coverage_ratio: {global_summary['median_coverage_ratio']}",
        f"frames_below_min_valid_points: {global_summary['frames_below_min_valid_points']}",
        f"min_valid_points_threshold: {args.min_valid_points}",
        "top 20 lowest coverage frames:",
    ]
    for row in global_summary["top20_lowest_coverage_frames"]:
        txt_lines.append(
            f"  {row['image_name']}: valid_pixels={row['valid_sparse_depth_pixels']} "
            f"coverage={row['coverage_ratio']:.8f} projected_points={row['projected_points']}"
        )
    txt_lines.append(f"sparse_depth_summary.csv: {csv_path}")
    txt_lines.append(f"sparse_depth_summary.json: {json_path}")
    txt_path = output_dir / "sparse_depth_summary.txt"
    txt_path.write_text("\n".join(txt_lines) + "\n", encoding="utf-8")

    print("\n".join(txt_lines))


if __name__ == "__main__":
    main()
