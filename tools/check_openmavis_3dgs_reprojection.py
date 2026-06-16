#!/usr/bin/env python3
import argparse
import bisect
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def load_yaml(path: Path):
    class OpenCVSafeLoader(yaml.SafeLoader):
        pass

    def opencv_matrix_constructor(loader, node):
        return loader.construct_mapping(node, deep=True)

    OpenCVSafeLoader.add_constructor(
        "tag:yaml.org,2002:opencv-matrix", opencv_matrix_constructor
    )

    with path.open("r", encoding="utf-8") as f:
        text = f.read()
    # OpenCV YAML header is not valid YAML for safe_load.
    if text.startswith("%YAML:1.0"):
        text = "\n".join(text.splitlines()[1:])
    return yaml.load(text, Loader=OpenCVSafeLoader)


def parse_camera_params(yaml_path: Path, camera_name: str):
    data = load_yaml(yaml_path)
    camera_type = str(data["Camera.type"])
    if camera_type != "Fisheye624":
        raise RuntimeError(f"Expected Camera.type Fisheye624, got {camera_type}")

    if camera_name == "cam0":
        prefix = "Camera1"
        camera_slot = 0
    elif camera_name == "cam1":
        prefix = "Camera2"
        camera_slot = 1
    else:
        raise RuntimeError(f"Unsupported camera name: {camera_name}")

    params = np.array(
        [
            float(data[f"{prefix}.fx"]),
            float(data[f"{prefix}.fy"]),
            float(data[f"{prefix}.cx"]),
            float(data[f"{prefix}.cy"]),
            float(data[f"{prefix}.k1"]),
            float(data[f"{prefix}.k2"]),
            float(data[f"{prefix}.k3"]),
            float(data[f"{prefix}.k4"]),
            float(data[f"{prefix}.k5"]),
            float(data[f"{prefix}.k6"]),
            float(data[f"{prefix}.p1"]),
            float(data[f"{prefix}.p2"]),
            float(data[f"{prefix}.s1"]),
            float(data[f"{prefix}.s2"]),
            float(data[f"{prefix}.s3"]),
            float(data[f"{prefix}.s4"]),
        ],
        dtype=np.float64,
    )
    width = int(data["Camera.width"])
    height = int(data["Camera.height"])
    return camera_type, camera_slot, width, height, params


def fisheye624_project(xyz_cam: np.ndarray, params: np.ndarray):
    x, y, z = float(xyz_cam[0]), float(xyz_cam[1]), float(xyz_cam[2])
    x2_plus_y2 = x * x + y * y
    r_3d = math.sqrt(x2_plus_y2)
    theta = math.atan2(r_3d, z)

    theta2 = theta * theta
    theta3 = theta * theta2
    theta5 = theta3 * theta2
    theta7 = theta5 * theta2
    theta9 = theta7 * theta2
    theta11 = theta9 * theta2
    theta13 = theta11 * theta2

    r = (
        theta
        + params[4] * theta3
        + params[5] * theta5
        + params[6] * theta7
        + params[7] * theta9
        + params[8] * theta11
        + params[9] * theta13
    )

    x_d = 0.0
    y_d = 0.0
    if r_3d > 1e-8:
        x_d = r * x / r_3d
        y_d = r * y / r_3d

    r2 = x_d * x_d + y_d * y_d
    p1 = params[10]
    p2 = params[11]
    dx_tang = p1 * (r2 + 2.0 * x_d * x_d) + 2.0 * p2 * x_d * y_d
    dy_tang = p2 * (r2 + 2.0 * y_d * y_d) + 2.0 * p1 * x_d * y_d

    x_dist = x_d + dx_tang
    y_dist = y_d + dy_tang

    s1 = params[12]
    s2 = params[13]
    s3 = params[14]
    s4 = params[15]
    r4 = r2 * r2

    x_dist += s1 * r2 + s2 * r4
    y_dist += s3 * r2 + s4 * r4

    u = params[0] * x_dist + params[2]
    v = params[1] * y_dist + params[3]
    return np.array([u, v], dtype=np.float64)


def matrix_from_row_major(values):
    mat = np.array(values, dtype=np.float64).reshape(4, 4)
    return mat


def sec_from_ns_like(ts_ns: int) -> float:
    return float(ts_ns) * 1e-9


def image_timestamp_lookup(dataset_dir: Path):
    ts_path = dataset_dir / "timestamps.txt"
    ts_values_ns = []
    with ts_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                ts_values_ns.append(int(line))
    ts_values_s = [sec_from_ns_like(v) for v in ts_values_ns]
    return ts_values_ns, ts_values_s


def nearest_image_timestamp_ns(kf_ts_s: float, ts_ns_list, ts_s_list):
    idx = bisect.bisect_left(ts_s_list, kf_ts_s)
    candidates = []
    if idx < len(ts_s_list):
        candidates.append((abs(ts_s_list[idx] - kf_ts_s), idx))
    if idx > 0:
        candidates.append((abs(ts_s_list[idx - 1] - kf_ts_s), idx - 1))
    if not candidates:
        return None
    _, best_idx = min(candidates, key=lambda x: x[0])
    return ts_ns_list[best_idx]


def write_overlay(
    out_path: Path,
    image_path: Path,
    rows,
    width: int,
    height: int,
    sample_limit: int = 500,
):
    if cv2 is None:
        return "cv2_missing"
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        return "image_read_failed"

    rows = sorted(rows, key=lambda r: r["error_px"])
    if len(rows) > sample_limit:
        step = max(1, len(rows) // sample_limit)
        rows = rows[::step][:sample_limit]

    for row in rows:
        uo, vo = row["u_obs"], row["v_obs"]
        up, vp = row["u_pred"], row["v_pred"]
        p_obs = (int(round(uo)), int(round(vo)))
        p_pred = (int(round(up)), int(round(vp)))
        if not (0 <= p_obs[0] < width and 0 <= p_obs[1] < height):
            continue
        cv2.circle(image, p_obs, 2, (0, 255, 0), -1)
        cv2.drawMarker(
            image,
            p_pred,
            (0, 0, 255),
            markerType=cv2.MARKER_CROSS,
            markerSize=8,
            thickness=1,
        )
        cv2.line(image, p_obs, p_pred, (255, 255, 0), 1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), image)
    return "ok"


def safe_stat(values, fn, default=float("nan")):
    if not values:
        return default
    return float(fn(values))


def percentile(values, p):
    if not values:
        return float("nan")
    return float(np.percentile(np.asarray(values, dtype=np.float64), p))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--export-dir", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--camera", default="cam0", choices=["cam0", "cam1"])
    parser.add_argument("--make-overlays", action="store_true")
    args = parser.parse_args()

    export_dir = Path(args.export_dir)
    dataset_dir = Path(args.dataset)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    keyframes = load_jsonl(export_dir / "keyframes.jsonl")
    map_points = load_jsonl(export_dir / "map_points.jsonl")
    observations = load_jsonl(export_dir / "observations.jsonl")
    camera_type, target_slot, width, height, cam_params = parse_camera_params(
        dataset_dir / "Aria.yaml", args.camera
    )

    kf_by_id = {int(k["kf_id"]): k for k in keyframes}
    mp_by_id = {int(m["mp_id"]): m for m in map_points}

    keyframes_total = len(keyframes)
    map_points_total = len(map_points)
    observations_total = len(observations)
    observations_skipped_no_uv = 0
    observations_skipped_non_left_camera = 0
    valid_projections = 0
    behind_camera_count = 0
    per_obs_rows = []
    errors_by_kf = defaultdict(list)
    overlay_rows_by_kf = defaultdict(list)

    for obs in observations:
        uv = obs.get("uv")
        if uv is None:
            observations_skipped_no_uv += 1
            continue

        camera_slot = obs.get("camera_slot")
        if camera_slot != target_slot:
            observations_skipped_non_left_camera += 1
            continue

        mp = mp_by_id.get(int(obs["mp_id"]))
        kf = kf_by_id.get(int(obs["kf_id"]))
        if mp is None or kf is None:
            continue

        Tcw = matrix_from_row_major(kf["Tcw"])
        Xw = np.array([mp["xyz"][0], mp["xyz"][1], mp["xyz"][2], 1.0], dtype=np.float64)
        Xc = Tcw @ Xw
        depth = float(Xc[2])
        if depth <= 0.0:
            behind_camera_count += 1
            continue

        uv_pred = fisheye624_project(Xc[:3], cam_params)
        uv_obs = np.array([float(uv[0]), float(uv[1])], dtype=np.float64)
        err = float(np.linalg.norm(uv_pred - uv_obs))

        row = {
            "mp_id": int(obs["mp_id"]),
            "kf_id": int(obs["kf_id"]),
            "timestamp": float(kf["timestamp"]),
            "camera_slot": int(camera_slot),
            "u_obs": float(uv_obs[0]),
            "v_obs": float(uv_obs[1]),
            "u_pred": float(uv_pred[0]),
            "v_pred": float(uv_pred[1]),
            "error_px": err,
            "depth": depth,
            "keypoint_idx": int(obs.get("keypoint_idx", -1)),
        }
        per_obs_rows.append(row)
        valid_projections += 1
        errors_by_kf[row["kf_id"]].append(err)
        overlay_rows_by_kf[row["kf_id"]].append(row)

    per_obs_csv = out_dir / "per_observation_errors.csv"
    with per_obs_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "mp_id",
                "kf_id",
                "timestamp",
                "camera_slot",
                "u_obs",
                "v_obs",
                "u_pred",
                "v_pred",
                "error_px",
                "depth",
                "keypoint_idx",
            ],
        )
        writer.writeheader()
        writer.writerows(per_obs_rows)

    per_kf_rows = []
    per_kf_medians = []
    for kf_id, errs in sorted(errors_by_kf.items()):
        row = {
            "kf_id": int(kf_id),
            "timestamp": float(kf_by_id[kf_id]["timestamp"]),
            "count": len(errs),
            "median_error_px": safe_stat(errs, statistics.median),
            "mean_error_px": safe_stat(errs, statistics.mean),
            "p90_error_px": percentile(errs, 90),
            "max_error_px": max(errs),
        }
        per_kf_rows.append(row)
        per_kf_medians.append(row["median_error_px"])

    per_kf_csv = out_dir / "per_keyframe_errors.csv"
    with per_kf_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "kf_id",
                "timestamp",
                "count",
                "median_error_px",
                "mean_error_px",
                "p90_error_px",
                "max_error_px",
            ],
        )
        writer.writeheader()
        writer.writerows(per_kf_rows)

    observations_used = observations_total - observations_skipped_no_uv - observations_skipped_non_left_camera
    behind_camera_ratio = float(behind_camera_count / observations_used) if observations_used else float("nan")
    all_errors = [row["error_px"] for row in per_obs_rows]

    summary = {
        "camera_type": camera_type,
        "camera_name": args.camera,
        "camera_slot_used": target_slot,
        "keyframes_total": keyframes_total,
        "map_points_total": map_points_total,
        "observations_total": observations_total,
        "observations_used": observations_used,
        "observations_skipped_no_uv": observations_skipped_no_uv,
        "observations_skipped_non_left_camera": observations_skipped_non_left_camera,
        "valid_projections": valid_projections,
        "behind_camera_count": behind_camera_count,
        "behind_camera_ratio": behind_camera_ratio,
        "median_reprojection_error_px": safe_stat(all_errors, statistics.median),
        "mean_reprojection_error_px": safe_stat(all_errors, statistics.mean),
        "p90_reprojection_error_px": percentile(all_errors, 90),
        "p95_reprojection_error_px": percentile(all_errors, 95),
        "max_reprojection_error_px": safe_stat(all_errors, max),
        "per_keyframe_median_min_px": safe_stat(per_kf_medians, min),
        "per_keyframe_median_median_px": safe_stat(per_kf_medians, statistics.median),
        "per_keyframe_median_max_px": safe_stat(per_kf_medians, max),
    }
    summary["pass"] = bool(
        summary["median_reprojection_error_px"] <= 3.0
        and summary["p90_reprojection_error_px"] <= 8.0
        and summary["behind_camera_ratio"] <= 0.01
    )

    overlay_status = {"enabled": bool(args.make_overlays), "created": 0, "warnings": []}
    if args.make_overlays:
        if cv2 is None:
            overlay_status["warnings"].append("cv2 not available; overlays skipped")
        else:
            ts_ns_list, ts_s_list = image_timestamp_lookup(dataset_dir)
            overlays_dir = out_dir / "overlays"
            top_kfs = sorted(per_kf_rows, key=lambda r: r["count"], reverse=True)[:5]
            for row in top_kfs:
                kf_ts_s = float(row["timestamp"])
                image_ts_ns = nearest_image_timestamp_ns(kf_ts_s, ts_ns_list, ts_s_list)
                if image_ts_ns is None:
                    overlay_status["warnings"].append(f"kf {row['kf_id']}: no image timestamp match")
                    continue
                image_path = dataset_dir / "mav0" / args.camera / "data" / f"{image_ts_ns}.png"
                out_path = overlays_dir / f"kf_{row['kf_id']}_{image_ts_ns}.png"
                status = write_overlay(
                    out_path,
                    image_path,
                    overlay_rows_by_kf[row["kf_id"]],
                    width,
                    height,
                )
                if status == "ok":
                    overlay_status["created"] += 1
                else:
                    overlay_status["warnings"].append(f"kf {row['kf_id']}: {status}")

    summary["overlay_status"] = overlay_status

    summary_json = out_dir / "summary.json"
    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    summary_txt = out_dir / "summary.txt"
    with summary_txt.open("w", encoding="utf-8") as f:
        for key, value in summary.items():
            if isinstance(value, dict):
                f.write(f"{key}: {json.dumps(value, ensure_ascii=True)}\n")
            else:
                f.write(f"{key}: {value}\n")


if __name__ == "__main__":
    main()
