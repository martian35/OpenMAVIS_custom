#!/usr/bin/env python3
import argparse
import bisect
import csv
import json
import math
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
from projectaria_tools.core import calibration, data_provider
from scipy.spatial.transform import Rotation


RGB_LABEL_CANDIDATES = [
    "camera-rgb",
    "camera_rgb",
    "rgb",
    "camera-rgb-camera",
]

LEFT_LABEL_CANDIDATES = [
    "camera-slam-left",
    "camera-slam_left",
    "camera-left",
    "camera_left",
]


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def matrix_from_se3(se3) -> np.ndarray:
    return np.asarray(se3.to_matrix(), dtype=np.float64)


def make_linear_calibration(raw_calib, focal=None):
    width, height = [int(v) for v in raw_calib.get_image_size()]
    if focal is None:
        focal = float(raw_calib.get_focal_lengths()[0])
    center = raw_calib.get_principal_point()
    params = np.array(
        [float(focal), float(focal), float(center[0]), float(center[1])],
        dtype=np.float64,
    )
    return calibration.CameraCalibration(
        raw_calib.get_label() + "-linear",
        calibration.CameraModelType.LINEAR,
        params,
        raw_calib.get_transform_device_camera(),
        width,
        height,
        raw_calib.get_valid_radius(),
        raw_calib.get_max_solid_angle(),
        raw_calib.get_serial_number(),
    )


def choose_label(available_labels, candidates, label_kind):
    for cand in candidates:
        if cand in available_labels:
            return cand
    raise RuntimeError(
        f"Could not determine {label_kind} label. Available labels: {sorted(available_labels)}"
    )


def find_single_vrs(raw_dir: Path) -> Path:
    matches = sorted(raw_dir.glob("*.vrs"))
    if not matches:
        raise RuntimeError(f"No .vrs file found under {raw_dir}")
    if len(matches) > 1:
        names = [m.name for m in matches]
        raise RuntimeError(f"Multiple .vrs files found under {raw_dir}: {names}")
    return matches[0]


def nearest_index(sorted_values, target):
    idx = bisect.bisect_left(sorted_values, target)
    candidates = []
    if idx < len(sorted_values):
        candidates.append((abs(sorted_values[idx] - target), idx))
    if idx > 0:
        candidates.append((abs(sorted_values[idx - 1] - target), idx - 1))
    if not candidates:
        return None
    return min(candidates, key=lambda x: x[0])[1]


def load_rgb_timestamps(provider, stream_id):
    timestamps = []
    indices = []
    n = provider.get_num_data(stream_id)
    for i in range(n):
        _, rec = provider.get_image_data_by_index(stream_id, i)
        timestamps.append(int(rec.capture_timestamp_ns))
        indices.append(i)
    return timestamps, indices


def homogeneous_from_row_major(values):
    return np.array(values, dtype=np.float64).reshape(4, 4)


def normalize_timestamp_seconds(raw_ts: float) -> float:
    return raw_ts / 1e9 if raw_ts > 1e12 else raw_ts


def load_keyframe_pose_records(keyframes):
    records = []
    for kf in keyframes:
        ts_s = float(kf["timestamp"])
        records.append(
            {
                "source": "keyframe",
                "pose_id": int(kf["kf_id"]),
                "kf_id": int(kf["kf_id"]),
                "timestamp": ts_s,
                "timestamp_ns": int(round(ts_s * 1e9)),
                "Tcw": homogeneous_from_row_major(kf["Tcw"]),
                "valid": True,
            }
        )
    return records


def load_full_frames_raw_world_records(path: Path):
    records = []
    skipped_invalid = 0
    skipped_untracked = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                skipped_invalid += 1
                continue
            valid = bool(row.get("valid", False))
            if not valid:
                skipped_untracked += 1
                continue
            try:
                ts_s = float(row["timestamp"])
                Tcw = homogeneous_from_row_major(row["Tcw"])
                if not np.isfinite(Tcw).all():
                    skipped_invalid += 1
                    continue
                records.append(
                    {
                        "source": "full_frames_raw_world",
                        "pose_id": int(row.get("frame_id", len(records))),
                        "kf_id": int(row.get("reference_kf_id", -1)),
                        "timestamp": ts_s,
                        "timestamp_ns": int(round(ts_s * 1e9)),
                        "Tcw": Tcw,
                        "valid": True,
                    }
                )
            except Exception:
                skipped_invalid += 1
    records.sort(key=lambda row: (row["timestamp_ns"], row["pose_id"]))
    return records, skipped_invalid, skipped_untracked


def write_cameras_txt(path: Path, width: int, height: int, fx: float, fy: float, cx: float, cy: float):
    with path.open("w", encoding="utf-8") as f:
        f.write("# Camera list with one line of data per camera:\n")
        f.write("# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        f.write("# Number of cameras: 1\n")
        f.write(f"1 PINHOLE {width} {height} {fx:.9f} {fy:.9f} {cx:.9f} {cy:.9f}\n")


def write_images_txt(path: Path, image_rows):
    with path.open("w", encoding="utf-8") as f:
        f.write("# Image list with two lines of data per image:\n")
        f.write("# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, IMAGE_NAME\n")
        f.write("# POINTS2D[] as (X, Y, POINT3D_ID)\n")
        f.write(f"# Number of images: {len(image_rows)}\n")
        for row in image_rows:
            f.write(
                f"{row['image_id']} "
                f"{row['qw']:.12f} {row['qx']:.12f} {row['qy']:.12f} {row['qz']:.12f} "
                f"{row['tx']:.12f} {row['ty']:.12f} {row['tz']:.12f} "
                f"1 {row['image_name']}\n"
            )
            f.write("\n")


def write_points3d_txt(path: Path, map_points):
    with path.open("w", encoding="utf-8") as f:
        f.write("# 3D point list with one line of data per point:\n")
        f.write("# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]\n")
        f.write(f"# Number of points: {len(map_points)}\n")
        for mp in map_points:
            x, y, z = mp["xyz"]
            f.write(
                f"{int(mp['mp_id'])} "
                f"{float(x):.12f} {float(y):.12f} {float(z):.12f} "
                f"128 128 128 1.0\n"
            )


def save_rgb_image(image_np: np.ndarray, out_path: Path):
    if image_np.ndim == 3 and image_np.shape[2] == 3:
        image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(out_path), image_np)


def write_summary(path: Path, lines):
    with path.open("w", encoding="utf-8") as f:
        for line in lines:
            f.write(f"{line}\n")


def summarize_dt_ms(dt_ms_values):
    arr = np.asarray(dt_ms_values, dtype=np.float64)
    if arr.size == 0:
        return {
            "mean": float("nan"),
            "median": float("nan"),
            "p95": float("nan"),
            "max": float("nan"),
            "bins": {
                "le_5": 0,
                "gt_5_le_10": 0,
                "gt_10_le_20": 0,
                "gt_20_le_50": 0,
                "gt_50": 0,
            },
        }
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
        "bins": {
            "le_5": int(np.sum(arr <= 5.0)),
            "gt_5_le_10": int(np.sum((arr > 5.0) & (arr <= 10.0))),
            "gt_10_le_20": int(np.sum((arr > 10.0) & (arr <= 20.0))),
            "gt_20_le_50": int(np.sum((arr > 20.0) & (arr <= 50.0))),
            "gt_50": int(np.sum(arr > 50.0)),
        },
    }


def select_training_frames(
    train_image_mode,
    train_image_stride,
    keyframe_pose_records,
    full_pose_records,
    rgb_timestamps_ns,
    rgb_indices,
    pose_match_tolerance_ms,
):
    if train_image_stride < 1:
        raise RuntimeError("--train_image_stride must be >= 1")

    frames = []
    skipped_frames = []
    skipped_missing_pose = 0
    skipped_invalid_pose = 0
    skipped_pose_tolerance = 0

    if train_image_mode == "keyframe":
        # Preserve the historical behavior: one training image per ORB keyframe,
        # selected by nearest RGB timestamp.
        for pose in keyframe_pose_records:
            idx = nearest_index(rgb_timestamps_ns, pose["timestamp_ns"])
            if idx is None:
                skipped_missing_pose += 1
                continue
            if not np.isfinite(pose["Tcw"]).all():
                skipped_invalid_pose += 1
                continue
            rgb_ts_ns = rgb_timestamps_ns[idx]
            frames.append(
                {
                    "rgb_list_index": idx,
                    "rgb_data_idx": rgb_indices[idx],
                    "rgb_timestamp_ns": rgb_ts_ns,
                    "pose": pose,
                    "pose_dt_ms": abs(rgb_ts_ns - pose["timestamp_ns"]) * 1e-6,
                }
            )
    elif train_image_mode == "all":
        if not full_pose_records:
            raise RuntimeError("--train_image_mode all requires full_frames_raw_world.jsonl in the ORB export directory; f_*.txt is not valid because it uses a different world frame from keyframes.jsonl/map_points.jsonl")
        pose_timestamps_ns = [row["timestamp_ns"] for row in full_pose_records]
        for idx in range(0, len(rgb_timestamps_ns), train_image_stride):
            rgb_ts_ns = rgb_timestamps_ns[idx]
            pose_idx = nearest_index(pose_timestamps_ns, rgb_ts_ns)
            if pose_idx is None:
                skipped_missing_pose += 1
                skipped_frames.append(
                    {
                        "rgb_list_index": idx,
                        "rgb_data_idx": rgb_indices[idx],
                        "rgb_timestamp": rgb_ts_ns * 1e-9,
                        "pose_timestamp": "",
                        "pose_dt_ms": "",
                        "skip_reason": "missing_pose",
                        "train_image_mode": train_image_mode,
                    }
                )
                continue
            pose = full_pose_records[pose_idx]
            pose_dt_ms = abs(rgb_ts_ns - pose["timestamp_ns"]) * 1e-6
            if pose_dt_ms > pose_match_tolerance_ms:
                skipped_pose_tolerance += 1
                skipped_frames.append(
                    {
                        "rgb_list_index": idx,
                        "rgb_data_idx": rgb_indices[idx],
                        "rgb_timestamp": rgb_ts_ns * 1e-9,
                        "pose_timestamp": float(pose["timestamp"]),
                        "pose_dt_ms": pose_dt_ms,
                        "skip_reason": "pose_tolerance",
                        "train_image_mode": train_image_mode,
                    }
                )
                continue
            if not np.isfinite(pose["Tcw"]).all():
                skipped_invalid_pose += 1
                skipped_frames.append(
                    {
                        "rgb_list_index": idx,
                        "rgb_data_idx": rgb_indices[idx],
                        "rgb_timestamp": rgb_ts_ns * 1e-9,
                        "pose_timestamp": float(pose["timestamp"]),
                        "pose_dt_ms": pose_dt_ms,
                        "skip_reason": "invalid_pose",
                        "train_image_mode": train_image_mode,
                    }
                )
                continue
            frames.append(
                {
                    "rgb_list_index": idx,
                    "rgb_data_idx": rgb_indices[idx],
                    "rgb_timestamp_ns": rgb_ts_ns,
                    "pose": pose,
                    "pose_dt_ms": pose_dt_ms,
                }
            )
    else:
        raise RuntimeError(f"Unsupported train_image_mode: {train_image_mode}")

    stats = {
        "train_image_mode": train_image_mode,
        "train_image_stride": train_image_stride,
        "pose_match_tolerance_ms": pose_match_tolerance_ms,
        "total_rgb_image_count": len(rgb_timestamps_ns),
        "keyframe_count": len(keyframe_pose_records),
        "selected_training_image_count": len(frames),
        "skipped_missing_pose_count": skipped_missing_pose,
        "skipped_invalid_pose_count": skipped_invalid_pose,
        "skipped_pose_tolerance_count": skipped_pose_tolerance,
        "skipped_frames": skipped_frames,
    }
    return frames, stats


def build_training_cameras(
    frames,
    provider,
    rgb_stream_id,
    rgb_raw_calib,
    rgb_linear_calib,
    images_dir: Path,
    T_device_left,
    T_rgb_device,
    train_image_mode,
):
    image_rows = []
    match_rows = []
    dt_ms_values = []
    pose_finite = True
    quat_norm_values = []

    for image_id, frame in enumerate(frames, start=1):
        pose = frame["pose"]
        rgb_ts_ns = frame["rgb_timestamp_ns"]
        rgb_data_idx = frame["rgb_data_idx"]
        dt_ms = frame["pose_dt_ms"]
        dt_ms_values.append(dt_ms)

        image_name = f"rgb_{image_id - 1:06d}.png"
        image_path = images_dir / image_name

        rgb_img, _ = provider.get_image_data_by_index(rgb_stream_id, rgb_data_idx)
        rgb_np = rgb_img.to_numpy_array()
        rgb_linear = calibration.distort_by_calibration(rgb_np, rgb_linear_calib, rgb_raw_calib)
        save_rgb_image(rgb_linear, image_path)

        T_left_world = pose["Tcw"]  # world -> left
        # Project Aria returns T_device_camera as camera -> device.
        # Therefore world -> rgb is:
        #   T_rgb_world = T_rgb_device * T_device_left * T_left_world
        T_rgb_world = T_rgb_device @ T_device_left @ T_left_world

        R = T_rgb_world[:3, :3]
        t = T_rgb_world[:3, 3]
        quat_xyzw = Rotation.from_matrix(R).as_quat()
        qx, qy, qz, qw = [float(v) for v in quat_xyzw]
        quat_norm_values.append(float(np.linalg.norm([qw, qx, qy, qz])))
        if not (np.isfinite(R).all() and np.isfinite(t).all()):
            pose_finite = False

        image_rows.append(
            {
                "image_id": image_id,
                "image_name": image_name,
                "qw": qw,
                "qx": qx,
                "qy": qy,
                "qz": qz,
                "tx": float(t[0]),
                "ty": float(t[1]),
                "tz": float(t[2]),
            }
        )
        match_rows.append(
            {
                "image_id": image_id,
                "kf_id": int(pose["kf_id"]),
                # Keep this legacy column populated for downstream summaries.
                # In all-frame mode it means the matched full-trajectory pose timestamp.
                "kf_timestamp": float(pose["timestamp"]),
                "rgb_timestamp": rgb_ts_ns * 1e-9,
                "dt_ms": dt_ms,
                "image_name": image_name,
                "pose_source": pose["source"],
                "pose_id": int(pose["pose_id"]),
                "pose_timestamp": float(pose["timestamp"]),
                "pose_dt_ms": dt_ms,
                "train_image_mode": train_image_mode,
            }
        )

    stats = {
        "pose_finite": pose_finite,
        "quat_norm_values": quat_norm_values,
        "dt_ms_values": dt_ms_values,
    }
    return image_rows, match_rows, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-dir", required=True, type=Path)
    ap.add_argument("--dataset", required=True, type=Path)
    ap.add_argument("--raw-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--camera", default="rgb")
    ap.add_argument("--full-frames-jsonl", type=Path, default=None, help="Raw-world full-frame pose export. Defaults to <export-dir>/full_frames_raw_world.jsonl.")
    ap.add_argument("--train_image_mode", "--train-image-mode", choices=["keyframe", "all"], default="keyframe")
    ap.add_argument("--train_image_stride", "--train-image-stride", type=int, default=1)
    ap.add_argument("--pose_match_tolerance_ms", "--pose-match-tolerance-ms", type=float, default=20.0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    export_dir: Path = args.export_dir
    dataset_dir: Path = args.dataset
    raw_dir: Path = args.raw_dir
    out_dir: Path = args.out

    if out_dir.exists():
        if args.overwrite:
            shutil.rmtree(out_dir)
        else:
            raise RuntimeError(f"Output already exists: {out_dir}")

    images_dir = out_dir / "images"
    sparse_dir = out_dir / "sparse" / "0"
    images_dir.mkdir(parents=True, exist_ok=True)
    sparse_dir.mkdir(parents=True, exist_ok=True)

    keyframes = sorted(load_jsonl(export_dir / "keyframes.jsonl"), key=lambda x: (x["timestamp"], x["kf_id"]))
    keyframe_pose_records = load_keyframe_pose_records(keyframes)
    full_pose_records = []
    full_frames_skipped_invalid = 0
    full_frames_skipped_untracked = 0
    full_frames_jsonl = args.full_frames_jsonl if args.full_frames_jsonl is not None else (export_dir / "full_frames_raw_world.jsonl")
    if args.train_image_mode == "all":
        if not full_frames_jsonl.is_file():
            raise RuntimeError(
                f"--train_image_mode all requires {full_frames_jsonl}. "
                "Do not use f_*.txt here: SaveTrajectoryTUM() applies a different world-frame normalization than keyframes.jsonl/map_points.jsonl."
            )
        full_pose_records, full_frames_skipped_invalid, full_frames_skipped_untracked = load_full_frames_raw_world_records(full_frames_jsonl)
        if not full_pose_records:
            raise RuntimeError(
                f"--train_image_mode all found no valid tracked poses in {full_frames_jsonl}. "
                "Check the raw-world frame export before building the 3DGS dataset."
            )

    map_points = load_jsonl(export_dir / "map_points.jsonl")

    vrs_path = find_single_vrs(raw_dir)
    provider = data_provider.create_vrs_data_provider(str(vrs_path))
    device_calib = provider.get_device_calibration()
    available_labels = set(device_calib.get_camera_labels())

    rgb_label = choose_label(available_labels, RGB_LABEL_CANDIDATES, "RGB stream")
    left_label = choose_label(available_labels, LEFT_LABEL_CANDIDATES, "left SLAM stream")

    rgb_stream_id = provider.get_stream_id_from_label(rgb_label)
    rgb_raw_calib = device_calib.get_camera_calib(rgb_label)
    left_raw_calib = device_calib.get_camera_calib(left_label)
    rgb_linear_calib = make_linear_calibration(rgb_raw_calib, None)

    T_device_left = matrix_from_se3(left_raw_calib.get_transform_device_camera())  # left -> device
    T_device_rgb = matrix_from_se3(rgb_raw_calib.get_transform_device_camera())    # rgb -> device
    T_rgb_device = np.linalg.inv(T_device_rgb)                                     # device -> rgb

    rgb_timestamps_ns, rgb_indices = load_rgb_timestamps(provider, rgb_stream_id)

    width, height = [int(v) for v in rgb_linear_calib.get_image_size()]
    fx, fy = [float(v) for v in rgb_linear_calib.get_focal_lengths()]
    cx, cy = [float(v) for v in rgb_linear_calib.get_principal_point()]

    training_frames, selection_stats = select_training_frames(
        args.train_image_mode,
        args.train_image_stride,
        keyframe_pose_records,
        full_pose_records,
        rgb_timestamps_ns,
        rgb_indices,
        args.pose_match_tolerance_ms,
    )
    if not training_frames:
        raise RuntimeError("No training images selected")

    image_rows, match_rows, camera_stats = build_training_cameras(
        training_frames,
        provider,
        rgb_stream_id,
        rgb_raw_calib,
        rgb_linear_calib,
        images_dir,
        T_device_left,
        T_rgb_device,
        args.train_image_mode,
    )
    dt_ms_values = camera_stats["dt_ms_values"]
    pose_finite = camera_stats["pose_finite"]
    quat_norm_values = camera_stats["quat_norm_values"]

    write_cameras_txt(sparse_dir / "cameras.txt", width, height, fx, fy, cx, cy)
    write_images_txt(sparse_dir / "images.txt", image_rows)
    write_points3d_txt(sparse_dir / "points3D.txt", map_points)

    rgb_match_csv = out_dir / "rgb_match_summary.csv"
    with rgb_match_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image_id",
                "kf_id",
                "kf_timestamp",
                "rgb_timestamp",
                "dt_ms",
                "image_name",
                "pose_source",
                "pose_id",
                "pose_timestamp",
                "pose_dt_ms",
                "train_image_mode",
            ],
        )
        writer.writeheader()
        writer.writerows(match_rows)

    skipped_rgb_match_csv = out_dir / "rgb_match_skipped_summary.csv"
    with skipped_rgb_match_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "rgb_list_index",
                "rgb_data_idx",
                "rgb_timestamp",
                "pose_timestamp",
                "pose_dt_ms",
                "skip_reason",
                "train_image_mode",
            ],
        )
        writer.writeheader()
        writer.writerows(selection_stats["skipped_frames"])

    warnings = []
    dt_summary = summarize_dt_ms(dt_ms_values)
    mean_dt_ms = dt_summary["mean"]
    median_dt_ms = dt_summary["median"]
    p95_dt_ms = dt_summary["p95"]
    max_dt_ms = dt_summary["max"]
    if mean_dt_ms > 5.0:
        warnings.append(f"mean timestamp diff is high: {mean_dt_ms:.3f} ms")
    if args.train_image_mode == "all" and max_dt_ms > args.pose_match_tolerance_ms:
        warnings.append(
            f"max accepted timestamp diff exceeds tolerance: {max_dt_ms:.3f} ms > {args.pose_match_tolerance_ms:.3f} ms"
        )
    elif args.train_image_mode == "keyframe" and max_dt_ms > 20.0:
        warnings.append(f"max timestamp diff exceeds 20 ms: {max_dt_ms:.3f} ms")
    if selection_stats["skipped_missing_pose_count"] > 0:
        warnings.append(f"skipped images due to missing pose: {selection_stats['skipped_missing_pose_count']}")
    if selection_stats["skipped_invalid_pose_count"] > 0:
        warnings.append(f"skipped images due to invalid pose: {selection_stats['skipped_invalid_pose_count']}")
    if selection_stats["skipped_pose_tolerance_count"] > 0:
        warnings.append(f"skipped images due to pose tolerance: {selection_stats['skipped_pose_tolerance_count']}")

    points_finite = all(np.isfinite(np.asarray(mp["xyz"], dtype=np.float64)).all() for mp in map_points)
    image_files_exist = all((images_dir / row["image_name"]).is_file() for row in image_rows)

    summary_lines = [
        f"vrs_path: {vrs_path}",
        f"rgb_stream_label: {rgb_label}",
        f"left_stream_label: {left_label}",
        "calibration_source: Project Aria VRS device calibration",
        "rgb_export_mode: undistorted linear pinhole image",
        "camera_model_written: PINHOLE",
        "transform_note: T_rgb_world = inv(T_device_rgb) * T_device_left * T_left_world",
        "transform_note_projectaria: get_transform_device_camera() is used as camera->device",
        f"train_image_mode: {args.train_image_mode}",
        f"train_image_stride: {args.train_image_stride}",
        f"pose_match_tolerance_ms: {args.pose_match_tolerance_ms:.6f}",
        f"total_rgb_image_count: {selection_stats['total_rgb_image_count']}",
        f"keyframes_input: {len(keyframes)}",
        f"full_frames_raw_world_jsonl: {full_frames_jsonl if args.train_image_mode == 'all' else 'not_used'}",
        f"full_frames_raw_world_pose_count: {len(full_pose_records)}",
        f"full_frames_raw_world_skipped_invalid_count: {full_frames_skipped_invalid}",
        f"full_frames_raw_world_skipped_untracked_count: {full_frames_skipped_untracked}",
        f"selected_training_image_count: {selection_stats['selected_training_image_count']}",
        f"skipped_missing_pose_count: {selection_stats['skipped_missing_pose_count']}",
        f"skipped_invalid_pose_count: {selection_stats['skipped_invalid_pose_count']}",
        f"skipped_pose_tolerance_count: {selection_stats['skipped_pose_tolerance_count']}",
        f"rgb_images_exported: {len(image_rows)}",
        f"points3d_exported: {len(map_points)}",
        f"rgb_match_mean_dt_ms: {mean_dt_ms:.6f}",
        f"rgb_match_median_dt_ms: {median_dt_ms:.6f}",
        f"rgb_match_p95_dt_ms: {p95_dt_ms:.6f}",
        f"rgb_match_max_dt_ms: {max_dt_ms:.6f}",
        f"rgb_match_hist_dt_le_5_ms: {dt_summary['bins']['le_5']}",
        f"rgb_match_hist_dt_gt_5_le_10_ms: {dt_summary['bins']['gt_5_le_10']}",
        f"rgb_match_hist_dt_gt_10_le_20_ms: {dt_summary['bins']['gt_10_le_20']}",
        f"rgb_match_hist_dt_gt_20_le_50_ms: {dt_summary['bins']['gt_20_le_50']}",
        f"rgb_match_hist_dt_gt_50_ms: {dt_summary['bins']['gt_50']}",
        f"quaternion_norm_min: {min(quat_norm_values):.9f}",
        f"quaternion_norm_max: {max(quat_norm_values):.9f}",
        f"pose_finite: {pose_finite}",
        f"points_finite: {points_finite}",
        f"image_files_exist: {image_files_exist}",
        f"cameras_txt: {sparse_dir / 'cameras.txt'}",
        f"images_txt: {sparse_dir / 'images.txt'}",
        f"points3D_txt: {sparse_dir / 'points3D.txt'}",
        f"skipped_rgb_match_csv: {skipped_rgb_match_csv}",
        "points3D_color_mode: constant 128 128 128",
        "points3D_track_mode: empty track list",
    ]
    if warnings:
        summary_lines.append("warnings:")
        summary_lines.extend([f"- {w}" for w in warnings])

    write_summary(out_dir / "export_summary.txt", summary_lines)
    for line in summary_lines:
        print(line)

    colmap_bin_ok = "not_run"
    colmap_exe = shutil.which("colmap")
    if colmap_exe:
        sparse_bin_dir = out_dir / "sparse_bin" / "0"
        sparse_bin_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            colmap_exe,
            "model_converter",
            "--input_path",
            str(sparse_dir),
            "--output_path",
            str(sparse_bin_dir),
            "--output_type",
            "BIN",
        ]
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            colmap_bin_ok = "success"
        except subprocess.CalledProcessError as exc:
            colmap_bin_ok = f"failed: {exc.stderr.strip() or exc.stdout.strip()}"

    with (out_dir / "export_summary.txt").open("a", encoding="utf-8") as f:
        f.write(f"\ncolmap_model_converter: {colmap_bin_ok}\n")


if __name__ == "__main__":
    main()
