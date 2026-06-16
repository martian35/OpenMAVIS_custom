#!/usr/bin/env python3
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def read_kv_summary(path: Path):
    data = {}
    if not path.is_file():
        return data
    for line in path.read_text(encoding="utf-8").splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        data[k.strip()] = v.strip()
    return data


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
    model = row[1]
    if model != "PINHOLE":
        raise RuntimeError(f"Expected PINHOLE camera in {path}, got {model}")
    return {
        "camera_id": int(row[0]),
        "model": model,
        "width": int(row[2]),
        "height": int(row[3]),
        "fx": float(row[4]),
        "fy": float(row[5]),
        "cx": float(row[6]),
        "cy": float(row[7]),
        "raw_line": " ".join(row),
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
        image_name = parts[9]
        if idx < len(lines):
            idx += 1
        R = quat_to_rot(qw, qx, qy, qz)
        t = np.array([tx, ty, tz], dtype=np.float64)
        C = -(R.T @ t)
        rows.append(
            {
                "image_id": image_id,
                "image_name": image_name,
                "qw": qw,
                "qx": qx,
                "qy": qy,
                "qz": qz,
                "tx": tx,
                "ty": ty,
                "tz": tz,
                "R": R,
                "t": t,
                "C": C,
                "quat_norm": float(np.linalg.norm([qw, qx, qy, qz])),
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
            point_id = int(parts[0])
            xyz = np.array(list(map(float, parts[1:4])), dtype=np.float64)
            rgb = tuple(map(int, parts[4:7]))
            rows.append(
                {
                    "point3d_id": point_id,
                    "xyz": xyz,
                    "rgb": rgb,
                    "raw": line,
                }
            )
    return rows


def bbox(arr: np.ndarray):
    return np.min(arr, axis=0), np.max(arr, axis=0)


def load_rgb_match_rows(path: Path):
    rows = []
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows


def finite_bbox_lines(prefix: str, arr: np.ndarray):
    mn, mx = bbox(arr)
    return [
        f"{prefix}_bbox_min: {mn[0]:.9f},{mn[1]:.9f},{mn[2]:.9f}",
        f"{prefix}_bbox_max: {mx[0]:.9f},{mx[1]:.9f},{mx[2]:.9f}",
    ]


def project_visibility(images, points_xyz, cam):
    width = cam["width"]
    height = cam["height"]
    fx, fy, cx, cy = cam["fx"], cam["fy"], cam["cx"], cam["cy"]

    total_images = len(images)
    total_points = len(points_xyz)
    total_possible = total_images * total_points
    point_visible_counts = np.zeros(total_points, dtype=np.int32)
    image_rows = []

    behind_total = 0
    oob_total = 0
    valid_total = 0

    for image in images:
        xyz_cam = (image["R"] @ points_xyz.T).T + image["t"]
        z = xyz_cam[:, 2]
        behind_mask = z <= 1e-9
        behind = int(np.count_nonzero(behind_mask))
        good = ~behind_mask

        u = np.full(total_points, np.nan, dtype=np.float64)
        v = np.full(total_points, np.nan, dtype=np.float64)
        if np.any(good):
            u[good] = fx * (xyz_cam[good, 0] / z[good]) + cx
            v[good] = fy * (xyz_cam[good, 1] / z[good]) + cy

        finite = np.isfinite(u) & np.isfinite(v)
        inb = finite & good & (u >= 0.0) & (u < width) & (v >= 0.0) & (v < height)

        valid = int(np.count_nonzero(inb))
        oob = int(np.count_nonzero(good) - valid)
        behind_total += behind
        oob_total += oob
        valid_total += valid
        point_visible_counts += inb.astype(np.int32)

        image_rows.append(
            {
                "image_id": image["image_id"],
                "image_name": image["image_name"],
                "behind_count": behind,
                "out_of_bounds_count": oob,
                "visible_count": valid,
                "visible_ratio": valid / total_points if total_points else 0.0,
                "behind_ratio": behind / total_points if total_points else 0.0,
                "oob_ratio": oob / total_points if total_points else 0.0,
            }
        )

    point_rows = [
        {
            "point3d_id": int(i + 1),  # overwritten below when available
            "visible_image_count": int(c),
            "visible_ratio": c / total_images if total_images else 0.0,
        }
        for i, c in enumerate(point_visible_counts)
    ]

    stats = {
        "total_images": total_images,
        "total_points": total_points,
        "total_possible_projections": total_possible,
        "valid_inbound_projection_count": int(valid_total),
        "valid_inbound_projection_ratio": (valid_total / total_possible) if total_possible else float("nan"),
        "behind_camera_count": int(behind_total),
        "behind_camera_ratio": (behind_total / total_possible) if total_possible else float("nan"),
        "out_of_bounds_count": int(oob_total),
        "out_of_bounds_ratio": (oob_total / total_possible) if total_possible else float("nan"),
        "image_rows": image_rows,
        "point_visible_counts": point_visible_counts,
        "point_rows": point_rows,
    }
    return stats


def safe_mean(arr):
    return float(np.mean(arr)) if len(arr) else float("nan")


def safe_median(arr):
    return float(np.median(arr)) if len(arr) else float("nan")


def safe_min(arr):
    return float(np.min(arr)) if len(arr) else float("nan")


def safe_max(arr):
    return float(np.max(arr)) if len(arr) else float("nan")


def timestamp_range_from_rows(rows, keys):
    values = []
    for row in rows:
        for k in keys:
            if k in row and row[k] not in ("", None):
                values.append(float(row[k]))
                break
    if not values:
        return float("nan"), float("nan")
    return min(values), max(values)


def summarize_dataset(name, dataset_dir: Path, summary_path: Path | None, alignment_path: Path | None):
    cameras = read_cameras_txt(dataset_dir / "sparse/0/cameras.txt")
    images = read_images_txt(dataset_dir / "sparse/0/images.txt")
    points = read_points3d_txt(dataset_dir / "sparse/0/points3D.txt")
    image_count = len(list((dataset_dir / "images").glob("*.png")))

    points_xyz = np.asarray([p["xyz"] for p in points], dtype=np.float64)
    point_ids = [p["point3d_id"] for p in points]
    colors = [p["rgb"] for p in points]
    colors_unique = sorted(set(colors))
    camera_centers = np.asarray([im["C"] for im in images], dtype=np.float64)
    quat_norms = np.asarray([im["quat_norm"] for im in images], dtype=np.float64)
    rgb_match_rows = load_rgb_match_rows(dataset_dir / "rgb_match_summary.csv")
    base_summary = read_kv_summary(summary_path) if summary_path else {}
    alignment_summary = read_kv_summary(alignment_path) if alignment_path else {}

    vis = project_visibility(images, points_xyz, cameras)
    for row, point_id in zip(vis["point_rows"], point_ids):
        row["point3d_id"] = point_id

    per_image_visible = np.asarray([r["visible_count"] for r in vis["image_rows"]], dtype=np.float64)
    per_point_visible = vis["point_visible_counts"].astype(np.float64)
    zero_visible_images = [r for r in vis["image_rows"] if r["visible_count"] == 0]
    invisible_points = [r for r in vis["point_rows"] if r["visible_image_count"] == 0]
    low_images = sorted(vis["image_rows"], key=lambda r: (r["visible_count"], r["image_id"]))[:10]
    high_images = sorted(vis["image_rows"], key=lambda r: (-r["visible_count"], r["image_id"]))[:10]
    ts_min, ts_max = timestamp_range_from_rows(rgb_match_rows, ["rgb_timestamp", "kf_timestamp"])
    dt_mean = safe_mean(np.asarray([float(r["dt_ms"]) for r in rgb_match_rows], dtype=np.float64)) if rgb_match_rows else float("nan")
    dt_max = safe_max(np.asarray([float(r["dt_ms"]) for r in rgb_match_rows], dtype=np.float64)) if rgb_match_rows else float("nan")

    lines = [
        f"dataset_name: {name}",
        f"dataset_dir: {dataset_dir}",
        f"image_count_png: {image_count}",
        f"image_count_images_txt: {len(images)}",
        f"points3d_count: {len(points)}",
        f"camera_model: {cameras['model']}",
        f"image_resolution: {cameras['width']}x{cameras['height']}",
        f"camera_intrinsics: {cameras['raw_line']}",
        f"points3d_constant_color: {'yes' if len(colors_unique) == 1 else 'no'}",
        f"points3d_unique_color_count: {len(colors_unique)}",
        f"rgb_match_timestamp_min_s: {ts_min:.9f}",
        f"rgb_match_timestamp_max_s: {ts_max:.9f}",
        f"rgb_match_mean_dt_ms: {dt_mean:.9f}",
        f"rgb_match_max_dt_ms: {dt_max:.9f}",
        f"quaternion_norm_min: {safe_min(quat_norms):.12f}",
        f"quaternion_norm_max: {safe_max(quat_norms):.12f}",
        *finite_bbox_lines("camera_centers", camera_centers),
        *finite_bbox_lines("points3d", points_xyz),
        f"total_images: {vis['total_images']}",
        f"total_points: {vis['total_points']}",
        f"total_possible_projections: {vis['total_possible_projections']}",
        f"valid_inbound_projection_count: {vis['valid_inbound_projection_count']}",
        f"valid_inbound_projection_ratio: {vis['valid_inbound_projection_ratio']:.9f}",
        f"behind_camera_count: {vis['behind_camera_count']}",
        f"behind_camera_ratio: {vis['behind_camera_ratio']:.9f}",
        f"out_of_bounds_count: {vis['out_of_bounds_count']}",
        f"out_of_bounds_ratio: {vis['out_of_bounds_ratio']:.9f}",
        f"per_image_visible_mean: {safe_mean(per_image_visible):.6f}",
        f"per_image_visible_median: {safe_median(per_image_visible):.6f}",
        f"per_image_visible_min: {safe_min(per_image_visible):.6f}",
        f"per_image_visible_max: {safe_max(per_image_visible):.6f}",
        f"per_point_visible_mean: {safe_mean(per_point_visible):.6f}",
        f"per_point_visible_median: {safe_median(per_point_visible):.6f}",
        f"per_point_visible_min: {safe_min(per_point_visible):.6f}",
        f"per_point_visible_max: {safe_max(per_point_visible):.6f}",
        f"zero_visible_images: {len(zero_visible_images)}",
        f"invisible_points: {len(invisible_points)}",
    ]
    if base_summary:
        lines.append("")
        lines.append("base_summary:")
        for k in sorted(base_summary):
            lines.append(f"  {k}: {base_summary[k]}")
    if alignment_summary:
        lines.append("")
        lines.append("alignment_summary:")
        for k in sorted(alignment_summary):
            lines.append(f"  {k}: {alignment_summary[k]}")
    lines.append("")
    lines.append("lowest_visible_images:")
    for r in low_images:
        lines.append(
            f"  image_id={r['image_id']} image_name={r['image_name']} visible={r['visible_count']} ratio={r['visible_ratio']:.6f}"
        )
    lines.append("highest_visible_images:")
    for r in high_images:
        lines.append(
            f"  image_id={r['image_id']} image_name={r['image_name']} visible={r['visible_count']} ratio={r['visible_ratio']:.6f}"
        )

    return {
        "name": name,
        "cameras": cameras,
        "images": images,
        "points": points,
        "summary_lines": lines,
        "vis": vis,
        "base_summary": base_summary,
        "alignment_summary": alignment_summary,
        "rgb_match_rows": rgb_match_rows,
        "image_count": image_count,
        "ts_min": ts_min,
        "ts_max": ts_max,
        "camera_centers": camera_centers,
        "points_xyz": points_xyz,
        "quat_norms": quat_norms,
    }


def write_csv(path: Path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def find_training_outputs(seq: str, root: Path):
    matches = sorted([p for p in root.iterdir() if p.is_dir() and p.name.startswith(seq)])
    return matches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--keyframe-dataset", required=True, type=Path)
    ap.add_argument("--mps-dataset", type=Path)
    ap.add_argument("--analysis-dir", required=True, type=Path)
    ap.add_argument("--orb-export-dir", required=True, type=Path)
    ap.add_argument("--compare-mps-full", action="store_true")
    ap.add_argument("--training-output-root", type=Path)
    args = ap.parse_args()

    analysis_dir = args.analysis_dir
    analysis_dir.mkdir(parents=True, exist_ok=True)

    key_res = summarize_dataset(
        "keyframe",
        args.keyframe_dataset,
        args.keyframe_dataset / "export_summary.txt",
        None,
    )
    (analysis_dir / "keyframe_visibility_summary.txt").write_text(
        "\n".join(key_res["summary_lines"]) + "\n", encoding="utf-8"
    )
    write_csv(
        analysis_dir / "per_image_visibility_keyframe.csv",
        key_res["vis"]["image_rows"],
        ["image_id", "image_name", "behind_count", "out_of_bounds_count", "visible_count", "visible_ratio", "behind_ratio", "oob_ratio"],
    )
    write_csv(
        analysis_dir / "per_point_visibility_keyframe.csv",
        key_res["vis"]["point_rows"],
        ["point3d_id", "visible_image_count", "visible_ratio"],
    )

    comparison_lines = [
        f"sequence: {args.seq}",
        f"keyframe_dataset: {args.keyframe_dataset}",
        f"orb_export_dir: {args.orb_export_dir}",
    ]

    orb_keyframes = load_jsonl(args.orb_export_dir / "keyframes.jsonl")
    if orb_keyframes:
        orb_ts = np.asarray([float(k["timestamp"]) for k in orb_keyframes], dtype=np.float64)
        comparison_lines.extend(
            [
                f"orb_keyframe_timestamp_min_s: {np.min(orb_ts):.9f}",
                f"orb_keyframe_timestamp_max_s: {np.max(orb_ts):.9f}",
                f"orb_keyframe_count: {len(orb_ts)}",
            ]
        )

    if args.training_output_root:
        outs = find_training_outputs(args.seq, args.training_output_root)
        comparison_lines.append("training_outputs:")
        for p in outs:
            comparison_lines.append(f"  {p}")

    if args.compare_mps_full:
        if args.mps_dataset is None:
            raise RuntimeError("--compare-mps-full requires --mps-dataset")
        mps_res = summarize_dataset(
            "mps_full_100",
            args.mps_dataset,
            args.mps_dataset / "mps_full_summary.txt",
            args.mps_dataset / "mps_orb_alignment_summary.txt",
        )
        (analysis_dir / "mps_full_100_visibility_summary.txt").write_text(
            "\n".join(mps_res["summary_lines"]) + "\n", encoding="utf-8"
        )
        write_csv(
            analysis_dir / "per_image_visibility_mps_full_100.csv",
            mps_res["vis"]["image_rows"],
            ["image_id", "image_name", "behind_count", "out_of_bounds_count", "visible_count", "visible_ratio", "behind_ratio", "oob_ratio"],
        )
        write_csv(
            analysis_dir / "per_point_visibility_mps_full_100.csv",
            mps_res["vis"]["point_rows"],
            ["point3d_id", "visible_image_count", "visible_ratio"],
        )

        key_rows = key_res["rgb_match_rows"]
        mps_rows = mps_res["rgb_match_rows"]
        key_rgb_min, key_rgb_max = timestamp_range_from_rows(key_rows, ["rgb_timestamp"])
        mps_rgb_min, mps_rgb_max = timestamp_range_from_rows(mps_rows, ["rgb_timestamp"])
        overlap_min = max(key_rgb_min, mps_rgb_min)
        overlap_max = min(key_rgb_max, mps_rgb_max)
        overlap = max(0.0, overlap_max - overlap_min)

        key_first10 = safe_mean(np.asarray([r["visible_count"] for r in key_res["vis"]["image_rows"][:10]], dtype=np.float64))
        key_last10 = safe_mean(np.asarray([r["visible_count"] for r in key_res["vis"]["image_rows"][-10:]], dtype=np.float64))
        mps_first10 = safe_mean(np.asarray([r["visible_count"] for r in mps_res["vis"]["image_rows"][:10]], dtype=np.float64))
        mps_last10 = safe_mean(np.asarray([r["visible_count"] for r in mps_res["vis"]["image_rows"][-10:]], dtype=np.float64))

        comparison_lines.extend(
            [
                f"mps_dataset: {args.mps_dataset}",
                f"keyframe_image_count: {key_res['image_count']}",
                f"mps_image_count: {mps_res['image_count']}",
                f"keyframe_points_count: {len(key_res['points'])}",
                f"mps_points_count: {len(mps_res['points'])}",
                f"keyframe_valid_ratio: {key_res['vis']['valid_inbound_projection_ratio']:.9f}",
                f"mps_valid_ratio: {mps_res['vis']['valid_inbound_projection_ratio']:.9f}",
                f"keyframe_behind_ratio: {key_res['vis']['behind_camera_ratio']:.9f}",
                f"mps_behind_ratio: {mps_res['vis']['behind_camera_ratio']:.9f}",
                f"keyframe_zero_visible_images: {len([r for r in key_res['vis']['image_rows'] if r['visible_count']==0])}",
                f"mps_zero_visible_images: {len([r for r in mps_res['vis']['image_rows'] if r['visible_count']==0])}",
                f"keyframe_invisible_points: {len([r for r in key_res['vis']['point_rows'] if r['visible_image_count']==0])}",
                f"mps_invisible_points: {len([r for r in mps_res['vis']['point_rows'] if r['visible_image_count']==0])}",
                f"keyframe_rgb_timestamp_min_s: {key_rgb_min:.9f}",
                f"keyframe_rgb_timestamp_max_s: {key_rgb_max:.9f}",
                f"mps_rgb_timestamp_min_s: {mps_rgb_min:.9f}",
                f"mps_rgb_timestamp_max_s: {mps_rgb_max:.9f}",
                f"keyframe_mps_rgb_time_overlap_s: {overlap:.9f}",
                f"keyframe_first10_visible_mean: {key_first10:.6f}",
                f"keyframe_last10_visible_mean: {key_last10:.6f}",
                f"mps_first10_visible_mean: {mps_first10:.6f}",
                f"mps_last10_visible_mean: {mps_last10:.6f}",
            ]
        )

        align = mps_res["alignment_summary"]
        if align:
            comparison_lines.append("alignment_recap:")
            for k in ["matched_pose_count", "scale", "rmse_before_alignment", "rmse_after_alignment"]:
                if k in align:
                    comparison_lines.append(f"  {k}: {align[k]}")

        # Heuristic diagnosis.
        key_ratio = key_res["vis"]["valid_inbound_projection_ratio"]
        mps_ratio = mps_res["vis"]["valid_inbound_projection_ratio"]
        key_visible_mean = safe_mean(np.asarray([r["visible_count"] for r in key_res["vis"]["image_rows"]], dtype=np.float64))
        mps_visible_mean = safe_mean(np.asarray([r["visible_count"] for r in mps_res["vis"]["image_rows"]], dtype=np.float64))
        diagnosis = []
        if mps_ratio < key_ratio * 0.8:
            diagnosis.append("MPS full frames have materially lower in-bounds sparse-point coverage than keyframe frames.")
        if mps_visible_mean < key_visible_mean * 0.8:
            diagnosis.append("Per-image visible sparse-point count is materially lower in MPS full.")
        if float(align.get("rmse_after_alignment", "nan")) > 0.5:
            diagnosis.append("ORB-to-MPS alignment error is large enough to suspect coordinate mismatch.")
        else:
            diagnosis.append("ORB-to-MPS alignment RMSE is small; the dominant issue is more likely frame coverage than pure alignment failure.")
        if mps_first10 < mps_visible_mean * 0.7 or mps_last10 < mps_visible_mean * 0.7:
            diagnosis.append("MPS full selection likely includes start/end segments with weak sparse-point coverage.")
        comparison_lines.append("diagnosis:")
        for line in diagnosis:
            comparison_lines.append(f"  - {line}")

    (analysis_dir / "comparison_summary.txt").write_text(
        "\n".join(comparison_lines) + "\n", encoding="utf-8"
    )
    print((analysis_dir / "keyframe_visibility_summary.txt").read_text(encoding="utf-8"))
    if args.compare_mps_full:
        print((analysis_dir / "mps_full_100_visibility_summary.txt").read_text(encoding="utf-8"))
        print((analysis_dir / "comparison_summary.txt").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
