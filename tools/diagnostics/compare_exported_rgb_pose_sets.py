#!/usr/bin/env python3
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


def parse_images_txt(path: Path):
    rows = {}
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
        qw, qx, qy, qz = map(float, parts[1:5])
        tx, ty, tz = map(float, parts[5:8])
        camera_id = int(parts[8])
        image_name = parts[9]
        rows[image_name] = {
            "image_id": image_id,
            "qvec": np.array([qw, qx, qy, qz], dtype=np.float64),
            "tvec": np.array([tx, ty, tz], dtype=np.float64),
            "camera_id": camera_id,
            "image_name": image_name,
        }
        if i < len(lines):
            i += 1
    return rows


def load_csv_rows(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def normalize_quat_wxyz(q):
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q)
    if n == 0 or not np.isfinite(n):
        raise ValueError("invalid quaternion")
    return q / n


def quat_wxyz_to_rot(q):
    qw, qx, qy, qz = normalize_quat_wxyz(q)
    return np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def quat_xyzw_to_rot(q):
    qx, qy, qz, qw = q
    return quat_wxyz_to_rot([qw, qx, qy, qz])


def make_T_from_images_row(row):
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_wxyz_to_rot(row["qvec"])
    T[:3, 3] = row["tvec"]
    return T


def make_T_from_tum_parts(parts):
    tx, ty, tz = map(float, parts[1:4])
    qx, qy, qz, qw = map(float, parts[4:8])
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_xyzw_to_rot([qx, qy, qz, qw])
    T[:3, 3] = [tx, ty, tz]
    return T


def camera_center_from_Tcw(Tcw):
    R = Tcw[:3, :3]
    t = Tcw[:3, 3]
    return -R.T @ t


def rotation_diff_deg(Ra, Rb):
    R = Ra @ Rb.T
    val = (np.trace(R) - 1.0) / 2.0
    val = float(np.clip(val, -1.0, 1.0))
    return math.degrees(math.acos(val))


def summarize(vals):
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return {"mean": float("nan"), "median": float("nan"), "max": float("nan")}
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "max": float(np.max(arr)),
    }


def compare_image_pose_sets(images_a, images_b, match_rows_a, match_rows_b):
    names_a = set(images_a.keys())
    names_b = set(images_b.keys())
    overlap = sorted(names_a & names_b)

    ts_by_name_a = {r["image_name"]: r for r in match_rows_a}
    ts_by_name_b = {r["image_name"]: r for r in match_rows_b}

    rows = []
    for name in overlap:
        Ta = make_T_from_images_row(images_a[name])
        Tb = make_T_from_images_row(images_b[name])
        Ra = Ta[:3, :3]
        Rb = Tb[:3, :3]
        Ca = camera_center_from_Tcw(Ta)
        Cb = camera_center_from_Tcw(Tb)
        rot_deg = rotation_diff_deg(Ra, Rb)
        center_diff = float(np.linalg.norm(Ca - Cb))
        row = {
            "image_name": name,
            "rot_deg": rot_deg,
            "center_diff": center_diff,
            "a_rgb_ts": ts_by_name_a.get(name, {}).get("rgb_timestamp", ""),
            "b_rgb_ts": ts_by_name_b.get(name, {}).get("rgb_timestamp", ""),
            "a_pose_ts": ts_by_name_a.get(name, {}).get("pose_timestamp", ts_by_name_a.get(name, {}).get("kf_timestamp", "")),
            "b_pose_ts": ts_by_name_b.get(name, {}).get("pose_timestamp", ts_by_name_b.get(name, {}).get("kf_timestamp", "")),
        }
        rows.append(row)
    rows.sort(key=lambda r: (r["rot_deg"], r["center_diff"]), reverse=True)
    return overlap, rows


def load_full_traj(path: Path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 8:
            continue
        ts = float(parts[0])
        if ts > 1e12:
            ts *= 1e-9
        rows.append((ts, parts))
    rows.sort(key=lambda x: x[0])
    return rows


def nearest_index(sorted_ts, target):
    import bisect

    idx = bisect.bisect_left(sorted_ts, target)
    cand = []
    if idx < len(sorted_ts):
        cand.append((abs(sorted_ts[idx] - target), idx))
    if idx > 0:
        cand.append((abs(sorted_ts[idx - 1] - target), idx - 1))
    if not cand:
        return None
    return min(cand, key=lambda x: x[0])[1]


def compare_keyframes_vs_fulltraj(keyframes_jsonl: Path, full_traj_path: Path):
    keyframes = sorted(load_jsonl(keyframes_jsonl), key=lambda x: (x["timestamp"], x["kf_id"]))
    full_rows = load_full_traj(full_traj_path)
    full_ts = [ts for ts, _ in full_rows]

    def run_case(invert_full: bool):
        rows = []
        for kf in keyframes:
            ts = float(kf["timestamp"])
            idx = nearest_index(full_ts, ts)
            if idx is None:
                continue
            full_ts_match, parts = full_rows[idx]
            T_raw = make_T_from_tum_parts(parts)
            T_full = np.linalg.inv(T_raw) if invert_full else T_raw
            T_kf = np.asarray(kf["Tcw"], dtype=np.float64).reshape(4, 4)
            rot_deg = rotation_diff_deg(T_kf[:3, :3], T_full[:3, :3])
            center_diff = float(np.linalg.norm(camera_center_from_Tcw(T_kf) - camera_center_from_Tcw(T_full)))
            rows.append(
                {
                    "kf_id": int(kf["kf_id"]),
                    "kf_ts": ts,
                    "traj_ts": full_ts_match,
                    "dt_ms": abs(full_ts_match - ts) * 1000.0,
                    "rot_deg": rot_deg,
                    "center_diff": center_diff,
                }
            )
        return rows

    rows_inv = run_case(True)
    rows_noinv = run_case(False)
    return rows_inv, rows_noinv


def compare_keyframes_vs_fullframes_jsonl(keyframes_jsonl: Path, full_frames_jsonl: Path):
    keyframes = sorted(load_jsonl(keyframes_jsonl), key=lambda x: (x["timestamp"], x["kf_id"]))
    full_frames = [row for row in load_jsonl(full_frames_jsonl) if row.get("valid", False)]
    full_frames.sort(key=lambda x: (float(x["timestamp"]), int(x.get("frame_id", 0))))
    full_ts = [float(row["timestamp"]) for row in full_frames]

    rows = []
    for kf in keyframes:
        ts = float(kf["timestamp"])
        idx = nearest_index(full_ts, ts)
        if idx is None:
            continue
        ff = full_frames[idx]
        T_kf = np.asarray(kf["Tcw"], dtype=np.float64).reshape(4, 4)
        T_full = np.asarray(ff["Tcw"], dtype=np.float64).reshape(4, 4)
        rot_deg = rotation_diff_deg(T_kf[:3, :3], T_full[:3, :3])
        center_diff = float(np.linalg.norm(camera_center_from_Tcw(T_kf) - camera_center_from_Tcw(T_full)))
        rows.append(
            {
                "kf_id": int(kf["kf_id"]),
                "kf_ts": ts,
                "full_frame_id": int(ff.get("frame_id", -1)),
                "full_ts": float(ff["timestamp"]),
                "dt_ms": abs(float(ff["timestamp"]) - ts) * 1000.0,
                "rot_deg": rot_deg,
                "center_diff": center_diff,
            }
        )
    return rows


def fmt_stats(prefix, rows, key):
    stats = summarize([r[key] for r in rows])
    return f"{prefix}: mean={stats['mean']:.9f}, median={stats['median']:.9f}, max={stats['max']:.9f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-a", required=True, type=Path)
    ap.add_argument("--dataset-b", required=True, type=Path)
    ap.add_argument("--keyframes-jsonl", required=True, type=Path)
    ap.add_argument("--full-frames-jsonl", type=Path, default=None)
    ap.add_argument("--full-traj", type=Path, default=None)
    args = ap.parse_args()

    images_a = parse_images_txt(args.dataset_a / "sparse/0/images.txt")
    images_b = parse_images_txt(args.dataset_b / "sparse/0/images.txt")
    match_rows_a = load_csv_rows(args.dataset_a / "rgb_match_summary.csv")
    match_rows_b = load_csv_rows(args.dataset_b / "rgb_match_summary.csv")

    overlap, pose_rows = compare_image_pose_sets(images_a, images_b, match_rows_a, match_rows_b)

    print("== Dataset overlap ==")
    print(f"dataset_a image count: {len(images_a)}")
    print(f"dataset_b image count: {len(images_b)}")
    print(f"overlapping filenames: {len(overlap)}")
    if overlap:
        print(f"first overlap names: {overlap[:10]}")

    if pose_rows:
        print("\n== Pose comparison for overlapping filenames ==")
        print(fmt_stats("rotation difference deg", pose_rows, "rot_deg"))
        print(fmt_stats("camera center difference", pose_rows, "center_diff"))
        print("\nWorst 10 mismatches:")
        for row in pose_rows[:10]:
            print(
                f"  {row['image_name']}: rot_deg={row['rot_deg']:.9f}, center_diff={row['center_diff']:.9f}, "
                f"a_rgb_ts={row['a_rgb_ts']}, b_rgb_ts={row['b_rgb_ts']}, a_pose_ts={row['a_pose_ts']}, b_pose_ts={row['b_pose_ts']}"
            )

    if args.full_frames_jsonl is not None:
        rows_full_frames = compare_keyframes_vs_fullframes_jsonl(args.keyframes_jsonl, args.full_frames_jsonl)
        print("\n== keyframes.jsonl vs full_frames_raw_world.jsonl ==")
        print(fmt_stats("  rotation difference deg", rows_full_frames, "rot_deg"))
        print(fmt_stats("  camera center difference", rows_full_frames, "center_diff"))
        print(fmt_stats("  timestamp dt ms", rows_full_frames, "dt_ms"))
        print("  worst 10 raw-world frame mismatches:")
        for row in sorted(rows_full_frames, key=lambda r: (r["rot_deg"], r["center_diff"]), reverse=True)[:10]:
            print(f"    kf_id={row['kf_id']} full_frame_id={row['full_frame_id']} dt_ms={row['dt_ms']:.6f} rot_deg={row['rot_deg']:.9f} center_diff={row['center_diff']:.9f}")

    if args.full_traj is not None:
        rows_inv, rows_noinv = compare_keyframes_vs_fulltraj(args.keyframes_jsonl, args.full_traj)
        print("\n== keyframes.jsonl vs full trajectory ==")
        print("Interpretation A: f_*.txt is Twc, invert to Tcw")
        print(fmt_stats("  rotation difference deg", rows_inv, "rot_deg"))
        print(fmt_stats("  camera center difference", rows_inv, "center_diff"))
        print(fmt_stats("  timestamp dt ms", rows_inv, "dt_ms"))
        print("Interpretation B: f_*.txt is already Tcw, do not invert")
        print(fmt_stats("  rotation difference deg", rows_noinv, "rot_deg"))
        print(fmt_stats("  camera center difference", rows_noinv, "center_diff"))
        print(fmt_stats("  timestamp dt ms", rows_noinv, "dt_ms"))

        inv_rot = summarize([r["rot_deg"] for r in rows_inv])["median"]
        noinv_rot = summarize([r["rot_deg"] for r in rows_noinv])["median"]
        inv_ctr = summarize([r["center_diff"] for r in rows_inv])["median"]
        noinv_ctr = summarize([r["center_diff"] for r in rows_noinv])["median"]

        print("\n== Diagnosis ==")
        if inv_rot < noinv_rot and inv_ctr < noinv_ctr:
            print("Interpretation A matches keyframes better: f_*.txt behaves like Twc and should be inverted.")
        elif noinv_rot < inv_rot and noinv_ctr < inv_ctr:
            print("Interpretation B matches keyframes better: f_*.txt behaves like Tcw and should NOT be inverted.")
            print("Likely issue: tools/export_openmavis_rgb_3dgs_dataset.py -> load_tum_pose_records() inverts the trajectory unconditionally.")
        else:
            print("Neither interpretation clearly matches. This suggests an additional convention or association problem beyond a simple inverse.")


if __name__ == "__main__":
    main()
