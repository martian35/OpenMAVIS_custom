#!/usr/bin/env python3
import argparse
import bisect
import csv
import json
import math
import shutil
import subprocess
from dataclasses import dataclass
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


@dataclass
class MpsPose:
    timestamp_s: float
    T_world_device: np.ndarray  # device -> world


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
        raise RuntimeError(f"Multiple .vrs files found under {raw_dir}: {[m.name for m in matches]}")
    return matches[0]


def find_single_pathmatch(raw_dir: Path, path_pattern: str) -> Path:
    matches = sorted([p for p in raw_dir.rglob("*") if p.is_file() and p.match(path_pattern)])
    if not matches:
        raise RuntimeError(f"No match for {path_pattern} under {raw_dir}")
    if len(matches) > 1:
        raise RuntimeError(f"Multiple matches for {path_pattern} under {raw_dir}: {[str(m) for m in matches]}")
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


def write_points3d_txt(path: Path, point_rows):
    with path.open("w", encoding="utf-8") as f:
        f.write("# 3D point list with one line of data per point:\n")
        f.write("# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]\n")
        f.write(f"# Number of points: {len(point_rows)}\n")
        for row in point_rows:
            x, y, z = row["xyz"]
            r, g, b = row.get("rgb", [128, 128, 128])
            err = row.get("error", 1.0)
            track = row.get("track", "")
            suffix = f" {track}" if track else ""
            f.write(
                f"{int(row['point3d_id'])} "
                f"{float(x):.12f} {float(y):.12f} {float(z):.12f} "
                f"{int(r)} {int(g)} {int(b)} {float(err):.12f}{suffix}\n"
            )


def save_rgb_image(image_np: np.ndarray, out_path: Path):
    if image_np.ndim == 3 and image_np.shape[2] == 3:
        image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(out_path), image_np)


def write_summary(path: Path, lines):
    with path.open("w", encoding="utf-8") as f:
        for line in lines:
            f.write(f"{line}\n")


def load_mps_closed_loop(csv_path: Path):
    poses = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ts_s = float(row["tracking_timestamp_us"]) * 1e-6
            tx = float(row["tx_world_device"])
            ty = float(row["ty_world_device"])
            tz = float(row["tz_world_device"])
            qx = float(row["qx_world_device"])
            qy = float(row["qy_world_device"])
            qz = float(row["qz_world_device"])
            qw = float(row["qw_world_device"])
            rot = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
            T_world_device = np.eye(4, dtype=np.float64)
            T_world_device[:3, :3] = rot
            T_world_device[:3, 3] = [tx, ty, tz]
            poses.append(MpsPose(timestamp_s=ts_s, T_world_device=T_world_device))
    poses.sort(key=lambda p: p.timestamp_s)
    return poses


def parse_orb_trajectory(traj_path: Path):
    rows = []
    with traj_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 8:
                continue
            ts = float(parts[0])
            tx, ty, tz = [float(v) for v in parts[1:4]]
            rows.append((ts, np.array([tx, ty, tz], dtype=np.float64)))
    rows.sort(key=lambda x: x[0])
    return rows


def fallback_orb_from_keyframes(export_dir: Path):
    keyframes = sorted(load_jsonl(export_dir / "keyframes.jsonl"), key=lambda x: (x["timestamp"], x["kf_id"]))
    rows = []
    for kf in keyframes:
        Twc = homogeneous_from_row_major(kf["Twc"])
        rows.append((float(kf["timestamp"]), np.asarray(Twc[:3, 3], dtype=np.float64)))
    return rows


def match_trajectory_positions(orb_rows, mps_poses, T_world_left_from_world_device, max_dt_s: float):
    mps_times = [p.timestamp_s for p in mps_poses]
    pairs_orb = []
    pairs_mps = []
    pair_rows = []
    for orb_ts, orb_xyz in orb_rows:
        idx = nearest_index(mps_times, orb_ts)
        if idx is None:
            continue
        mps_pose = mps_poses[idx]
        dt = abs(mps_pose.timestamp_s - orb_ts)
        if dt > max_dt_s:
            continue
        T_world_left = mps_pose.T_world_device @ T_world_left_from_world_device
        mps_left_xyz = np.asarray(T_world_left[:3, 3], dtype=np.float64)
        pairs_orb.append(orb_xyz)
        pairs_mps.append(mps_left_xyz)
        pair_rows.append((orb_ts, mps_pose.timestamp_s, dt, orb_xyz, mps_left_xyz))
    return np.asarray(pairs_orb), np.asarray(pairs_mps), pair_rows


def umeyama_align(src: np.ndarray, dst: np.ndarray):
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean
    cov = dst_c.T @ src_c / len(src)
    u, d, vt = np.linalg.svd(cov)
    s_mat = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s_mat[-1, -1] = -1
    rot = u @ s_mat @ vt
    var_src = np.mean(np.sum(src_c * src_c, axis=1))
    scale = float(np.sum(d * np.diag(s_mat)) / var_src)
    trans = dst_mean - scale * rot @ src_mean
    return scale, rot, trans


def rmse(a, b):
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))


def transform_points_sim3(points_xyz: np.ndarray, scale: float, rot: np.ndarray, trans: np.ndarray):
    return (scale * (rot @ points_xyz.T)).T + trans


def sample_rgb_frames(rgb_ts_ns, rgb_indices, start_ratio, end_ratio, frame_stride, max_frames):
    total = len(rgb_ts_ns)
    start_idx = int(math.floor(total * start_ratio))
    end_idx = int(math.ceil(total * end_ratio))
    start_idx = max(0, min(start_idx, total))
    end_idx = max(start_idx, min(end_idx, total))
    selected = list(range(start_idx, end_idx, max(1, frame_stride)))
    if max_frames is not None:
        selected = selected[:max_frames]
    return [(rgb_ts_ns[i], rgb_indices[i]) for i in selected]


def projection_sanity(T_rgb_world_list, points_xyz_mps, fx, fy, cx, cy, width, height):
    behind = 0
    oob = 0
    valid = 0
    total = 0
    for T_rgb_world in T_rgb_world_list:
        pts_h = np.concatenate([points_xyz_mps, np.ones((len(points_xyz_mps), 1), dtype=np.float64)], axis=1)
        pts_cam = (T_rgb_world @ pts_h.T).T[:, :3]
        z = pts_cam[:, 2]
        total += len(z)
        behind_mask = z <= 0
        behind += int(np.count_nonzero(behind_mask))
        good = ~behind_mask
        if np.any(good):
            x = pts_cam[good, 0] / z[good]
            y = pts_cam[good, 1] / z[good]
            u = fx * x + cx
            v = fy * y + cy
            finite = np.isfinite(u) & np.isfinite(v)
            inb = finite & (u >= 0.0) & (u < width) & (v >= 0.0) & (v < height)
            valid += int(np.count_nonzero(inb))
            oob += int(np.count_nonzero(good) - np.count_nonzero(inb))
    return {
        "total": total,
        "behind": behind,
        "oob": oob,
        "valid": valid,
        "behind_ratio": (behind / total) if total else float("nan"),
        "valid_ratio": (valid / total) if total else float("nan"),
    }


def bbox_lines(name, arr: np.ndarray):
    mins = np.min(arr, axis=0)
    maxs = np.max(arr, axis=0)
    return [
        f"{name}_bbox_min: {mins[0]:.6f},{mins[1]:.6f},{mins[2]:.6f}",
        f"{name}_bbox_max: {maxs[0]:.6f},{maxs[1]:.6f},{maxs[2]:.6f}",
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-dir", required=True, type=Path)
    ap.add_argument("--raw-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--orb-traj", required=True, type=Path)
    ap.add_argument("--mps-closed-loop", type=Path)
    ap.add_argument("--online-calibration", type=Path)
    ap.add_argument("--pose-source", default="mps_full", choices=["orb_keyframe", "mps_full"])
    ap.add_argument("--frame-source", default="mps_rgb", choices=["orb_keyframe_rgb", "mps_rgb"])
    ap.add_argument(
        "--seed-source",
        default="orb_points_aligned_to_mps",
        choices=["orb_points", "orb_points_aligned_to_mps", "random_camera_frustum", "none"],
    )
    ap.add_argument("--variant", default="mps_full_100")
    ap.add_argument("--frame-stride", type=int, default=10)
    ap.add_argument("--max-frames", type=int, default=100)
    ap.add_argument("--start-ratio", type=float, default=0.0)
    ap.add_argument("--end-ratio", type=float, default=1.0)
    ap.add_argument("--max-pose-dt-ms", type=float, default=5.0)
    ap.add_argument("--max-align-dt-ms", type=float, default=5.0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.pose_source != "mps_full" or args.frame_source != "mps_rgb":
        raise RuntimeError("This exporter currently implements only pose_source=mps_full and frame_source=mps_rgb")
    if args.seed_source in {"orb_points", "random_camera_frustum"}:
        raise RuntimeError(
            "This exporter intentionally refuses to mix unaligned ORB points with MPS poses. "
            "Use --seed-source orb_points_aligned_to_mps or --seed-source none."
        )

    export_dir: Path = args.export_dir
    raw_dir: Path = args.raw_dir
    out_dir: Path = args.out
    orb_traj_path: Path = args.orb_traj
    mps_csv: Path = args.mps_closed_loop or find_single_pathmatch(raw_dir, "*/slam/closed_loop_trajectory.csv")
    online_calib: Path = args.online_calibration or find_single_pathmatch(raw_dir, "*/slam/online_calibration.jsonl")

    if out_dir.exists():
        if args.overwrite:
            shutil.rmtree(out_dir)
        else:
            raise RuntimeError(f"Output already exists: {out_dir}")

    images_dir = out_dir / "images"
    sparse_dir = out_dir / "sparse" / "0"
    images_dir.mkdir(parents=True, exist_ok=True)
    sparse_dir.mkdir(parents=True, exist_ok=True)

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

    # Project Aria returns T_device_camera as camera -> device.
    T_device_left = matrix_from_se3(left_raw_calib.get_transform_device_camera())  # left -> device
    T_device_rgb = matrix_from_se3(rgb_raw_calib.get_transform_device_camera())  # rgb -> device
    T_world_left_from_world_device = T_device_left
    T_rgb_device = np.linalg.inv(T_device_rgb)  # device -> rgb

    width, height = [int(v) for v in rgb_linear_calib.get_image_size()]
    fx, fy = [float(v) for v in rgb_linear_calib.get_focal_lengths()]
    cx, cy = [float(v) for v in rgb_linear_calib.get_principal_point()]

    mps_poses = load_mps_closed_loop(mps_csv)
    if len(mps_poses) < 10:
        raise RuntimeError(f"Too few MPS poses in {mps_csv}: {len(mps_poses)}")

    if orb_traj_path.exists():
        orb_rows = parse_orb_trajectory(orb_traj_path)
    else:
        orb_rows = fallback_orb_from_keyframes(export_dir)
    if len(orb_rows) < 10:
        raise RuntimeError(f"Too few ORB trajectory rows for alignment: {len(orb_rows)}")

    orb_xyz, mps_left_xyz, pair_rows = match_trajectory_positions(
        orb_rows, mps_poses, T_world_left_from_world_device, args.max_align_dt_ms * 1e-3
    )
    if len(pair_rows) < 20:
        raise RuntimeError(
            f"Too few ORB/MPS matches for alignment: {len(pair_rows)} "
            f"(max_align_dt_ms={args.max_align_dt_ms})"
        )

    before_rmse = rmse(orb_xyz, mps_left_xyz)
    scale, rot, trans = umeyama_align(orb_xyz, mps_left_xyz)
    orb_xyz_aligned = transform_points_sim3(orb_xyz, scale, rot, trans)
    after_rmse = rmse(orb_xyz_aligned, mps_left_xyz)
    if not (np.isfinite(scale) and np.isfinite(rot).all() and np.isfinite(trans).all()):
        raise RuntimeError("ORB/MPS alignment produced non-finite transform")
    if scale <= 0:
        raise RuntimeError(f"Invalid alignment scale: {scale}")

    rgb_timestamps_ns, rgb_indices = load_rgb_timestamps(provider, rgb_stream_id)
    selected_frames = sample_rgb_frames(
        rgb_timestamps_ns,
        rgb_indices,
        args.start_ratio,
        args.end_ratio,
        args.frame_stride,
        args.max_frames,
    )
    if not selected_frames:
        raise RuntimeError("No RGB frames selected after stride/max_frames filtering")

    mps_times = [p.timestamp_s for p in mps_poses]
    image_rows = []
    match_rows = []
    dt_ms_values = []
    quat_norm_values = []
    pose_finite = True
    camera_centers = []
    T_rgb_world_list = []

    accepted_image_id = 0
    for rgb_ts_ns, rgb_data_idx in selected_frames:
        rgb_ts_s = rgb_ts_ns * 1e-9
        idx = nearest_index(mps_times, rgb_ts_s)
        if idx is None:
            continue
        mps_pose = mps_poses[idx]
        dt_ms = abs(mps_pose.timestamp_s - rgb_ts_s) * 1e3
        if dt_ms > args.max_pose_dt_ms:
            continue

        accepted_image_id += 1

        image_name = f"rgb_{accepted_image_id - 1:06d}.png"
        image_path = images_dir / image_name

        rgb_img, _ = provider.get_image_data_by_index(rgb_stream_id, rgb_data_idx)
        rgb_np = rgb_img.to_numpy_array()
        rgb_linear = calibration.distort_by_calibration(rgb_np, rgb_linear_calib, rgb_raw_calib)
        save_rgb_image(rgb_linear, image_path)

        # MPS CSV stores T_world_device (device -> world).
        # COLMAP images.txt requires T_rgb_world (world -> rgb camera).
        T_world_device = mps_pose.T_world_device
        T_rgb_world = T_rgb_device @ np.linalg.inv(T_world_device)
        T_world_rgb = np.linalg.inv(T_rgb_world)

        R = T_rgb_world[:3, :3]
        t = T_rgb_world[:3, 3]
        quat_xyzw = Rotation.from_matrix(R).as_quat()
        qx, qy, qz, qw = [float(v) for v in quat_xyzw]
        quat_norm_values.append(float(np.linalg.norm([qw, qx, qy, qz])))
        if not (np.isfinite(R).all() and np.isfinite(t).all()):
            pose_finite = False
        camera_centers.append(np.asarray(T_world_rgb[:3, 3], dtype=np.float64))
        T_rgb_world_list.append(T_rgb_world)

        image_rows.append(
            {
                "image_id": accepted_image_id,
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
                "image_id": accepted_image_id,
                "rgb_timestamp": rgb_ts_s,
                "mps_pose_timestamp": mps_pose.timestamp_s,
                "dt_ms": dt_ms,
                "image_name": image_name,
            }
        )
        dt_ms_values.append(dt_ms)

    if not image_rows:
        raise RuntimeError(
            "No RGB frames remained after MPS timestamp matching. "
            f"Try increasing --max-pose-dt-ms above {args.max_pose_dt_ms}."
        )

    if args.seed_source == "none":
        point_rows = []
        transformed_points_xyz = np.zeros((0, 3), dtype=np.float64)
    elif args.seed_source == "orb_points_aligned_to_mps":
        transformed_points_xyz = transform_points_sim3(
            np.asarray([mp["xyz"] for mp in map_points], dtype=np.float64), scale, rot, trans
        )
        point_rows = []
        for mp, xyz_aligned in zip(map_points, transformed_points_xyz):
            point_rows.append(
                {
                    "point3d_id": int(mp["mp_id"]),
                    "xyz": xyz_aligned.tolist(),
                    "rgb": [128, 128, 128],
                    "error": 1.0,
                    "track": "",
                }
            )
    else:
        raise RuntimeError(f"Unsupported seed source: {args.seed_source}")

    write_cameras_txt(sparse_dir / "cameras.txt", width, height, fx, fy, cx, cy)
    write_images_txt(sparse_dir / "images.txt", image_rows)
    write_points3d_txt(sparse_dir / "points3D.txt", point_rows)

    with (out_dir / "rgb_match_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image_id", "rgb_timestamp", "mps_pose_timestamp", "dt_ms", "image_name"],
        )
        writer.writeheader()
        writer.writerows(match_rows)

    mean_dt_ms = float(np.mean(dt_ms_values)) if dt_ms_values else float("nan")
    max_dt_ms = float(np.max(dt_ms_values)) if dt_ms_values else float("nan")
    points_finite = bool(len(transformed_points_xyz) == 0 or np.isfinite(transformed_points_xyz).all())
    image_files_exist = all((images_dir / row["image_name"]).is_file() for row in image_rows)
    camera_centers_np = np.asarray(camera_centers, dtype=np.float64)
    sanity = projection_sanity(T_rgb_world_list, transformed_points_xyz, fx, fy, cx, cy, width, height)

    export_lines = [
        f"sequence: {raw_dir.name}",
        f"pose_source: {args.pose_source}",
        f"frame_source: {args.frame_source}",
        f"seed_source: {args.seed_source}",
        f"variant: {args.variant}",
        f"vrs_path: {vrs_path}",
        f"mps_closed_loop_path: {mps_csv}",
        f"online_calibration_path: {online_calib}",
        f"rgb_stream_label: {rgb_label}",
        f"left_stream_label: {left_label}",
        "calibration_source: Project Aria VRS device calibration",
        "rgb_export_mode: undistorted linear pinhole image",
        "camera_model_written: PINHOLE",
        "transform_note_projectaria: get_transform_device_camera() is used as camera->device",
        "transform_note_pose: T_rgb_world = inv(T_device_rgb) * inv(T_world_device)",
        "transform_note_alignment: p_mps = scale * R * p_orb + t",
        f"mps_trajectory_count: {len(mps_poses)}",
        f"rgb_frame_count_before_sampling: {len(rgb_timestamps_ns)}",
        f"rgb_frame_count_after_sampling: {len(selected_frames)}",
        f"rgb_images_exported: {len(image_rows)}",
        f"image_resolution: {width}x{height}",
        f"mean_pose_timestamp_dt_ms: {mean_dt_ms:.6f}",
        f"max_pose_timestamp_dt_ms: {max_dt_ms:.6f}",
        f"points3d_count: {len(point_rows)}",
        f"points_finite: {points_finite}",
        f"pose_finite: {pose_finite}",
        f"quaternion_norm_min: {min(quat_norm_values):.9f}",
        f"quaternion_norm_max: {max(quat_norm_values):.9f}",
        f"image_files_exist: {image_files_exist}",
        f"projection_total: {sanity['total']}",
        f"projection_behind_count: {sanity['behind']}",
        f"projection_oob_count: {sanity['oob']}",
        f"projection_valid_count: {sanity['valid']}",
        f"projection_behind_ratio: {sanity['behind_ratio']:.9f}",
        f"projection_valid_ratio: {sanity['valid_ratio']:.9f}",
        f"cameras_txt: {sparse_dir / 'cameras.txt'}",
        f"images_txt: {sparse_dir / 'images.txt'}",
        f"points3D_txt: {sparse_dir / 'points3D.txt'}",
        "points3D_color_mode: constant 128 128 128",
        "points3D_track_mode: empty track list",
    ]
    if len(camera_centers_np) > 0:
        export_lines.extend(bbox_lines("camera_centers", camera_centers_np))
    if len(transformed_points_xyz) > 0:
        export_lines.extend(bbox_lines("points3d", transformed_points_xyz))

    alignment_lines = [
        f"sequence: {raw_dir.name}",
        "alignment_type: Umeyama Sim3",
        f"matched_pose_count: {len(pair_rows)}",
        f"max_align_dt_ms: {args.max_align_dt_ms:.6f}",
        f"scale: {scale:.12f}",
        "rotation_row_major: "
        + ",".join(f"{v:.12f}" for v in rot.reshape(-1)),
        f"translation: {trans[0]:.12f},{trans[1]:.12f},{trans[2]:.12f}",
        f"rmse_before_alignment: {before_rmse:.9f}",
        f"rmse_after_alignment: {after_rmse:.9f}",
        "note: src=ORB left-camera centers in ORB world, dst=MPS left-camera centers in MPS world",
    ]

    write_summary(out_dir / "export_summary.txt", export_lines)
    write_summary(out_dir / "mps_full_summary.txt", export_lines)
    write_summary(out_dir / "mps_orb_alignment_summary.txt", alignment_lines)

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
    with (out_dir / "mps_full_summary.txt").open("a", encoding="utf-8") as f:
        f.write(f"\ncolmap_model_converter: {colmap_bin_ok}\n")


if __name__ == "__main__":
    main()
