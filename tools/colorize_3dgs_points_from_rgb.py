#!/usr/bin/env python3
import argparse
import csv
import math
import os
import shutil
from pathlib import Path

import cv2
import numpy as np


def read_export_summary(path: Path):
    out = {}
    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or ":" not in line:
                continue
            key, value = line.split(":", 1)
            out[key.strip()] = value.strip()
    return out


def read_cameras_txt(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                rows.append(line.split())
    if len(rows) != 1:
        raise RuntimeError(f"Expected one camera entry in {path}, got {len(rows)}")
    row = rows[0]
    return {
        "camera_id": int(row[0]),
        "model": row[1],
        "width": int(row[2]),
        "height": int(row[3]),
        "params": list(map(float, row[4:])),
    }


def quat_to_rot(qw, qx, qy, qz):
    norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if norm == 0.0:
        raise RuntimeError("Zero quaternion encountered")
    qw, qx, qy, qz = qw / norm, qx / norm, qy / norm, qz / norm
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
        if idx < len(lines):
            idx += 1
        rows.append(
            {
                "image_id": image_id,
                "image_name": image_name,
                "camera_id": camera_id,
                "qw": qw,
                "qx": qx,
                "qy": qy,
                "qz": qz,
                "tx": tx,
                "ty": ty,
                "tz": tz,
                "R": quat_to_rot(qw, qx, qy, qz),
                "t": np.array([tx, ty, tz], dtype=np.float64),
            }
        )
    return rows


def read_points3d_txt(path: Path):
    header_lines = []
    points = []
    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\n")
            stripped = line.strip()
            if not stripped:
                header_lines.append(line)
                continue
            if stripped.startswith("#"):
                header_lines.append(line)
                continue
            parts = stripped.split()
            point_id = int(parts[0])
            x, y, z = map(float, parts[1:4])
            r, g, b = map(int, parts[4:7])
            error = float(parts[7])
            track = parts[8:]
            points.append(
                {
                    "point3d_id": point_id,
                    "xyz": np.array([x, y, z], dtype=np.float64),
                    "rgb": [r, g, b],
                    "error": error,
                    "track": track,
                }
            )
    return header_lines, points


def write_points3d_txt(path: Path, header_lines, points):
    with path.open("w", encoding="utf-8") as f:
        if header_lines:
            for line in header_lines:
                f.write(f"{line}\n")
        else:
            f.write("# 3D point list with one line of data per point:\n")
            f.write("# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]\n")
        for p in points:
            x, y, z = p["xyz"]
            r, g, b = p["rgb"]
            base = (
                f"{p['point3d_id']} "
                f"{x:.12f} {y:.12f} {z:.12f} "
                f"{int(r)} {int(g)} {int(b)} {p['error']}"
            )
            if p["track"]:
                base += " " + " ".join(p["track"])
            f.write(base + "\n")


def project_points(R, t, xyz_world, fx, fy, cx, cy):
    xyz_cam = (R @ xyz_world.T).T + t
    z = xyz_cam[:, 2]
    valid_z = z > 1e-9
    uv = np.full((xyz_world.shape[0], 2), np.nan, dtype=np.float64)
    finite_mask = np.isfinite(xyz_cam).all(axis=1)
    good = valid_z & finite_mask
    if np.any(good):
        x = xyz_cam[good, 0] / z[good]
        y = xyz_cam[good, 1] / z[good]
        uv[good, 0] = fx * x + cx
        uv[good, 1] = fy * y + cy
    return xyz_cam, uv, valid_z, finite_mask


def symlink_or_copy_images(src: Path, dst: Path, mode: str):
    if mode == "symlink":
        os.symlink(src, dst, target_is_directory=True)
    elif mode == "copy":
        shutil.copytree(src, dst)
    else:
        raise RuntimeError(f"Unsupported image mode: {mode}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--color-aggregation", choices=["median", "mean"], default="median")
    ap.add_argument("--prune-invisible", action="store_true")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--copy-images", action="store_true")
    group.add_argument("--symlink-images", action="store_true")
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument("--sample-every", type=int, default=1)
    args = ap.parse_args()

    input_dir = args.input
    output_dir = args.output
    if output_dir.exists():
        raise RuntimeError(f"Output already exists: {output_dir}")

    export_summary_path = input_dir / "export_summary.txt"
    cameras_txt = input_dir / "sparse/0/cameras.txt"
    images_txt = input_dir / "sparse/0/images.txt"
    points_txt = input_dir / "sparse/0/points3D.txt"
    images_dir = input_dir / "images"

    for path in [export_summary_path, cameras_txt, images_txt, points_txt]:
        if not path.is_file():
            raise RuntimeError(f"Missing file: {path}")
    if not images_dir.is_dir():
        raise RuntimeError(f"Missing images directory: {images_dir}")

    export_summary = read_export_summary(export_summary_path)
    rgb_export_mode = export_summary.get("rgb_export_mode", "")
    if "undistorted linear pinhole image" not in rgb_export_mode:
        raise RuntimeError(
            f"Refusing to colorize: rgb_export_mode is '{rgb_export_mode}', expected undistorted linear pinhole image"
        )

    cam = read_cameras_txt(cameras_txt)
    if cam["model"] != "PINHOLE":
        raise RuntimeError(f"Refusing to colorize: camera model is {cam['model']}, expected PINHOLE")

    width = cam["width"]
    height = cam["height"]
    if len(cam["params"]) != 4:
        raise RuntimeError("Expected PINHOLE params fx fy cx cy")
    fx, fy, cx, cy = cam["params"]

    image_rows = read_images_txt(images_txt)
    if args.sample_every < 1:
        raise RuntimeError("--sample-every must be >= 1")
    if args.sample_every > 1:
        image_rows = image_rows[:: args.sample_every]
    if args.max_images and args.max_images > 0:
        image_rows = image_rows[: args.max_images]

    header_lines, points = read_points3d_txt(points_txt)
    xyz_world = np.asarray([p["xyz"] for p in points], dtype=np.float64)
    point_ids = [p["point3d_id"] for p in points]
    point_colors = [[] for _ in points]
    in_bounds_counts = np.zeros(len(points), dtype=np.int32)

    total_valid_projections = 0
    behind_camera_count = 0
    out_of_bounds_count = 0
    invalid_projection_count = 0

    for image_row in image_rows:
        image_path = images_dir / image_row["image_name"]
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Failed to read image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        xyz_cam, uv, valid_z, finite_mask = project_points(
            image_row["R"], image_row["t"], xyz_world, fx, fy, cx, cy
        )
        behind_camera_count += int((~valid_z & finite_mask).sum())
        invalid_mask = ~finite_mask | ~np.isfinite(uv).all(axis=1)
        invalid_projection_count += int(invalid_mask.sum())

        in_bounds_mask = (
            valid_z
            & finite_mask
            & np.isfinite(uv).all(axis=1)
            & (uv[:, 0] >= 0.0)
            & (uv[:, 0] < width)
            & (uv[:, 1] >= 0.0)
            & (uv[:, 1] < height)
        )
        out_of_bounds_mask = valid_z & finite_mask & np.isfinite(uv).all(axis=1) & ~in_bounds_mask
        out_of_bounds_count += int(out_of_bounds_mask.sum())

        idxs = np.flatnonzero(in_bounds_mask)
        total_valid_projections += int(len(idxs))
        if len(idxs) == 0:
            continue

        uu = np.rint(uv[idxs, 0]).astype(np.int64)
        vv = np.rint(uv[idxs, 1]).astype(np.int64)
        uu = np.clip(uu, 0, width - 1)
        vv = np.clip(vv, 0, height - 1)
        sampled = image[vv, uu]

        for local_i, point_idx in enumerate(idxs):
            point_colors[point_idx].append(sampled[local_i].astype(np.float64))
            in_bounds_counts[point_idx] += 1

    colored_points = 0
    unchanged_gray_points = 0
    pruned_points = 0
    aggregated_counts = []
    sample_colored = []
    output_points = []

    for idx, point in enumerate(points):
        colors = point_colors[idx]
        if colors:
            arr = np.vstack(colors)
            if args.color_aggregation == "median":
                rgb = np.median(arr, axis=0)
            else:
                rgb = np.mean(arr, axis=0)
            rgb = np.clip(np.rint(rgb), 0, 255).astype(np.int64).tolist()
            point["rgb"] = rgb
            colored_points += 1
            aggregated_counts.append(len(colors))
            if len(sample_colored) < 5:
                sample_colored.append((point["point3d_id"], tuple(rgb), len(colors)))
        else:
            if point["rgb"] == [128, 128, 128]:
                unchanged_gray_points += 1
            if args.prune_invisible:
                pruned_points += 1
                continue
        output_points.append(point)

    output_sparse = output_dir / "sparse" / "0"
    output_sparse.mkdir(parents=True, exist_ok=True)
    image_mode = "symlink" if not args.copy_images else "copy"
    symlink_or_copy_images(images_dir, output_dir / "images", image_mode)
    shutil.copy2(cameras_txt, output_sparse / "cameras.txt")
    shutil.copy2(images_txt, output_sparse / "images.txt")
    write_points3d_txt(output_sparse / "points3D.txt", header_lines, output_points)
    shutil.copy2(export_summary_path, output_dir / "export_summary.txt")
    shutil.copy2(input_dir / "rgb_match_summary.csv", output_dir / "rgb_match_summary.csv")

    mean_obs = float(np.mean(aggregated_counts)) if aggregated_counts else 0.0
    median_obs = float(np.median(aggregated_counts)) if aggregated_counts else 0.0
    one_obs = int(sum(v == 1 for v in aggregated_counts))

    summary_lines = [
        f"input GS_DATA: {input_dir}",
        f"output GS_DATA: {output_dir}",
        f"rgb_export_mode: {rgb_export_mode}",
        f"camera model used for projection: {cam['model']}",
        f"image resolution: {width}x{height}",
        f"image count: {len(image_rows)}",
        f"input points count: {len(points)}",
        f"output points count: {len(output_points)}",
        f"colored points count: {colored_points}",
        f"unchanged gray points count: {unchanged_gray_points}",
        f"pruned points count: {pruned_points}",
        f"total valid projections: {total_valid_projections}",
        f"mean observations per colored point: {mean_obs:.6f}",
        f"median observations per colored point: {median_obs:.6f}",
        f"points with only 1 observation: {one_obs}",
        f"behind-camera projection count: {behind_camera_count}",
        f"out-of-bounds projection count: {out_of_bounds_count}",
        f"invalid projection count: {invalid_projection_count}",
        f"color aggregation method: {args.color_aggregation}",
        f"whether images are copied or symlinked: {image_mode}",
        f"output cameras.txt path: {output_sparse / 'cameras.txt'}",
        f"output images.txt path: {output_sparse / 'images.txt'}",
        f"output points3D.txt path: {output_sparse / 'points3D.txt'}",
        f"sample_every: {args.sample_every}",
        f"max_images: {args.max_images}",
        "sample of first few colored points:",
    ]
    for pid, rgb, nobs in sample_colored:
        summary_lines.append(f"  point_id={pid} rgb={rgb} obs={nobs}")

    (output_dir / "colorize_summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print("\n".join(summary_lines))


if __name__ == "__main__":
    main()
