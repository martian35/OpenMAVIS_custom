#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def q_to_r(qx, qy, qz, qw):
    q = np.array([qx, qy, qz, qw], dtype=float)
    q /= np.linalg.norm(q)
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def r_to_q(r):
    t = np.trace(r)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        qw = 0.25 * s
        qx = (r[2, 1] - r[1, 2]) / s
        qy = (r[0, 2] - r[2, 0]) / s
        qz = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
        qw = (r[2, 1] - r[1, 2]) / s
        qx = 0.25 * s
        qy = (r[0, 1] + r[1, 0]) / s
        qz = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
        qw = (r[0, 2] - r[2, 0]) / s
        qx = (r[0, 1] + r[1, 0]) / s
        qy = 0.25 * s
        qz = (r[1, 2] + r[2, 1]) / s
    else:
        s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
        qw = (r[1, 0] - r[0, 1]) / s
        qx = (r[0, 2] + r[2, 0]) / s
        qy = (r[1, 2] + r[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qx, qy, qz, qw], dtype=float)
    q /= np.linalg.norm(q)
    return q


def make_t(t, q):
    out = np.eye(4)
    out[:3, :3] = q_to_r(*q)
    out[:3, 3] = np.asarray(t, dtype=float)
    return out


def tum_line(ts, T):
    qx, qy, qz, qw = r_to_q(T[:3, :3])
    tx, ty, tz = T[:3, 3]
    return f"{ts:.9f} {tx:.9f} {ty:.9f} {tz:.9f} {qx:.9f} {qy:.9f} {qz:.9f} {qw:.9f}\n"


def convert_orb(orb_path, out_path):
    n = 0
    with open(orb_path, encoding="utf-8") as src, open(out_path, "w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip() or line.startswith("#"):
                continue
            p = line.split()
            if len(p) < 8:
                continue
            raw_ts = float(p[0])
            ts = raw_ts / 1e9 if raw_ts > 1e12 else raw_ts
            dst.write(f"{ts:.9f} {' '.join(p[1:8])}\n")
            n += 1
    return n


def load_t_device_imu(calib_jsonl, imu_label):
    first = Path(calib_jsonl).read_text(encoding="utf-8").splitlines()[0]
    data = json.loads(first)
    for imu in data["ImuCalibrations"]:
        if imu["Label"] == imu_label:
            t = imu["T_Device_Imu"]["Translation"]
            qw, xyz = imu["T_Device_Imu"]["UnitQuaternion"]
            qx, qy, qz = xyz
            return make_t(t, (qx, qy, qz, qw))
    raise RuntimeError(f"{imu_label} not found in {calib_jsonl}")


def convert_mps(mps_csv, calib_jsonl, out_path, imu_label, device_frame=False):
    T_device_imu = np.eye(4) if device_frame else load_t_device_imu(calib_jsonl, imu_label)
    n = 0
    with open(mps_csv, encoding="utf-8") as src, open(out_path, "w", encoding="utf-8") as dst:
        for row in csv.DictReader(src):
            ts = float(row["tracking_timestamp_us"]) / 1e6
            t = [float(row["tx_world_device"]), float(row["ty_world_device"]), float(row["tz_world_device"])]
            q = (
                float(row["qx_world_device"]),
                float(row["qy_world_device"]),
                float(row["qz_world_device"]),
                float(row["qw_world_device"]),
            )
            T_world_device = make_t(t, q)
            dst.write(tum_line(ts, T_world_device @ T_device_imu))
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orb", required=True, type=Path, help="ORB-SLAM3 f_*.txt")
    ap.add_argument("--mps", required=True, type=Path, help="MPS closed_loop_trajectory.csv")
    ap.add_argument("--calib", required=True, type=Path, help="MPS online_calibration.jsonl")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--imu-label", default="imu-left", choices=["imu-left", "imu-right"])
    ap.add_argument("--mps-device-frame", action="store_true")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    orb_tum = args.out / "orb.tum"
    mps_tum = args.out / ("mps_device.tum" if args.mps_device_frame else "mps_imu.tum")

    n_orb = convert_orb(args.orb, orb_tum)
    n_mps = convert_mps(args.mps, args.calib, mps_tum, args.imu_label, args.mps_device_frame)

    print(f"Wrote {n_orb} ORB poses: {orb_tum}")
    print(f"Wrote {n_mps} MPS poses: {mps_tum}")
    print("\nRun:")
    print(f"evo_ape tum {mps_tum} {orb_tum} --align --correct_scale --plot --save_results {args.out / 'ape.zip'}")
    print(f"evo_rpe tum {mps_tum} {orb_tum} --align --correct_scale --delta 1 --delta_unit m --plot --save_results {args.out / 'rpe.zip'}")
    print(f"evo_traj tum {mps_tum} {orb_tum} --ref {mps_tum} --align --correct_scale --plot --save_plot {args.out / 'traj.pdf'}")


if __name__ == "__main__":
    main()
