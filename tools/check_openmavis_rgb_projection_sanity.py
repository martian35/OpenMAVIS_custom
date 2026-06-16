#!/usr/bin/env python3
import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def read_cameras_txt(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                rows.append(line.split())
    if len(rows) != 1:
        raise RuntimeError(f"Expected one camera in {path}, got {len(rows)}")
    row = rows[0]
    if row[1] != "PINHOLE":
        raise RuntimeError(f"Expected PINHOLE camera, got {row[1]}")
    return {
        "camera_id": int(row[0]),
        "model": row[1],
        "width": int(row[2]),
        "height": int(row[3]),
        "fx": float(row[4]),
        "fy": float(row[5]),
        "cx": float(row[6]),
        "cy": float(row[7]),
    }


def quat_to_rot(qw, qx, qy, qz):
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if n == 0.0:
        raise RuntimeError("Zero quaternion encountered")
    qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    return np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def read_images_txt(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        lines = [line.rstrip("\n") for line in f]
    idx = 0
    while idx < len(lines):
        line = lines[idx].strip()
        idx += 1
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 10:
            continue
        image_id = int(parts[0])
        qw, qx, qy, qz = map(float, parts[1:5])
        tx, ty, tz = map(float, parts[5:8])
        camera_id = int(parts[8])
        image_name = parts[9]
        # Skip optional points2D line.
        if idx < len(lines):
            idx += 1
        R = quat_to_rot(qw, qx, qy, qz)
        t = np.array([tx, ty, tz], dtype=np.float64)
        rows.append(
            {
                "image_id": image_id,
                "qw": qw,
                "qx": qx,
                "qy": qy,
                "qz": qz,
                "tx": tx,
                "ty": ty,
                "tz": tz,
                "camera_id": camera_id,
                "image_name": image_name,
                "R": R,
                "t": t,
            }
        )
    return rows


def read_points3d_txt(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            rows.append(
                {
                    "point3d_id": int(parts[0]),
                    "xyz": np.array(list(map(float, parts[1:4])), dtype=np.float64),
                    "rgb": tuple(map(int, parts[4:7])),
                    "error": float(parts[7]),
                }
            )
    return rows


def project_points(R, t, xyz_world, fx, fy, cx, cy):
    xyz_cam = (R @ xyz_world.T).T + t
    z = xyz_cam[:, 2]
    valid_z = z > 1e-9
    uv = np.full((xyz_cam.shape[0], 2), np.nan, dtype=np.float64)
    if np.any(valid_z):
        x = xyz_cam[valid_z, 0] / z[valid_z]
        y = xyz_cam[valid_z, 1] / z[valid_z]
        uv[valid_z, 0] = fx * x + cx
        uv[valid_z, 1] = fy * y + cy
    return xyz_cam, uv, valid_z


def overlay_projection(image_path: Path, out_path: Path, uv_points, width, height, limit=500):
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        return False, "image_read_failed"
    pts = uv_points[np.isfinite(uv_points).all(axis=1)]
    if len(pts) > limit:
        step = max(1, len(pts) // limit)
        pts = pts[::step][:limit]
    for u, v in pts:
        p = (int(round(u)), int(round(v)))
        if 0 <= p[0] < width and 0 <= p[1] < height:
            cv2.circle(image, p, 2, (0, 255, 0), -1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), image)
    return True, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-dir", required=True, type=Path)
    ap.add_argument("--gs-data", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--make-overlays", action="store_true")
    args = ap.parse_args()

    export_dir = args.export_dir
    gs_data = args.gs_data
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir = out_dir / "overlays"

    keyframes = load_jsonl(export_dir / "keyframes.jsonl")
    map_points_json = load_jsonl(export_dir / "map_points.jsonl")
    cameras = read_cameras_txt(gs_data / "sparse/0/cameras.txt")
    images = read_images_txt(gs_data / "sparse/0/images.txt")
    points = read_points3d_txt(gs_data / "sparse/0/points3D.txt")

    xyz_world = np.asarray([p["xyz"] for p in points], dtype=np.float64)
    width = cameras["width"]
    height = cameras["height"]
    fx, fy, cx, cy = cameras["fx"], cameras["fy"], cameras["cx"], cameras["cy"]

    image_rows = []
    total_points = len(points)
    behind_total = 0
    valid_proj_total = 0
    in_bounds_total = 0
    overlays_written = 0

    for idx, image_row in enumerate(images):
        xyz_cam, uv, valid_z = project_points(
            image_row["R"], image_row["t"], xyz_world, fx, fy, cx, cy
        )
        behind = int((~valid_z).sum())
        valid = int(valid_z.sum())
        in_bounds_mask = (
            valid_z
            & (uv[:, 0] >= 0.0)
            & (uv[:, 0] < width)
            & (uv[:, 1] >= 0.0)
            & (uv[:, 1] < height)
        )
        in_bounds = int(in_bounds_mask.sum())

        behind_total += behind
        valid_proj_total += valid
        in_bounds_total += in_bounds

        image_rows.append(
            {
                "image_id": image_row["image_id"],
                "image_name": image_row["image_name"],
                "behind_count": behind,
                "valid_projection_count": valid,
                "in_bounds_count": in_bounds,
                "valid_ratio": valid / total_points if total_points else 0.0,
                "in_bounds_ratio": in_bounds / total_points if total_points else 0.0,
            }
        )

        if args.make_overlays and overlays_written < 5:
            ok, _ = overlay_projection(
                gs_data / "images" / image_row["image_name"],
                overlays_dir / image_row["image_name"],
                uv[in_bounds_mask],
                width,
                height,
            )
            if ok:
                overlays_written += 1

    behind_ratio = behind_total / (len(images) * total_points) if images and total_points else 0.0
    valid_ratio = valid_proj_total / (len(images) * total_points) if images and total_points else 0.0
    in_bounds_ratio = in_bounds_total / (len(images) * total_points) if images and total_points else 0.0

    per_image_valid = [r["valid_ratio"] for r in image_rows]
    per_image_bounds = [r["in_bounds_ratio"] for r in image_rows]

    summary_lines = [
        f"keyframes_count: {len(keyframes)}",
        f"map_points_count: {len(map_points_json)}",
        f"rgb_images_count: {len(images)}",
        f"total_points3d: {total_points}",
        f"behind_camera_ratio_global: {behind_ratio:.9f}",
        f"valid_projection_ratio_global: {valid_ratio:.9f}",
        f"in_bounds_ratio_global: {in_bounds_ratio:.9f}",
        f"per_image_valid_ratio_min: {min(per_image_valid):.9f}" if per_image_valid else "per_image_valid_ratio_min: n/a",
        f"per_image_valid_ratio_median: {float(np.median(per_image_valid)):.9f}" if per_image_valid else "per_image_valid_ratio_median: n/a",
        f"per_image_valid_ratio_max: {max(per_image_valid):.9f}" if per_image_valid else "per_image_valid_ratio_max: n/a",
        f"per_image_in_bounds_ratio_min: {min(per_image_bounds):.9f}" if per_image_bounds else "per_image_in_bounds_ratio_min: n/a",
        f"per_image_in_bounds_ratio_median: {float(np.median(per_image_bounds)):.9f}" if per_image_bounds else "per_image_in_bounds_ratio_median: n/a",
        f"per_image_in_bounds_ratio_max: {max(per_image_bounds):.9f}" if per_image_bounds else "per_image_in_bounds_ratio_max: n/a",
        f"overlays_written: {overlays_written}",
        "note: this is a visibility/projection sanity check only; there is no RGB observation GT reprojection error here.",
    ]

    (out_dir / "rgb_projection_summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    with (out_dir / "rgb_projection_per_image.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image_id",
                "image_name",
                "behind_count",
                "valid_projection_count",
                "in_bounds_count",
                "valid_ratio",
                "in_bounds_ratio",
            ],
        )
        writer.writeheader()
        writer.writerows(image_rows)

    print("\n".join(summary_lines))


if __name__ == "__main__":
    main()
