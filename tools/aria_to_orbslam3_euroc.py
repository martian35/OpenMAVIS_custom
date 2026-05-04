import argparse
import csv
import json
import math
import os
import shutil
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from projectaria_tools.core import calibration, data_provider
from projectaria_tools.core.sensor_data import SensorDataType


class Rectification:
    def __init__(self, left_map1, left_map2, right_map1, right_map2):
        self.left_map1 = left_map1
        self.left_map2 = left_map2
        self.right_map1 = right_map1
        self.right_map2 = right_map2


def matrix_from_se3(se3) -> np.ndarray:
    return se3.to_matrix()


def format_opencv_matrix(mat: np.ndarray) -> str:
    rows, cols = mat.shape
    data_str = ", ".join(f"{v:.12g}" for v in mat.flatten())
    return f"  rows: {rows}\n  cols: {cols}\n  dt: f\n  data: [{data_str}]"


def make_linear_calibration(raw_calib, focal: Optional[float]):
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


def fit_kb8_params_to_fisheye624(raw_calib):
    width, height = [int(v) for v in raw_calib.get_image_size()]
    focal = raw_calib.get_focal_lengths()
    center = raw_calib.get_principal_point()
    fx = float(focal[0])
    fy = float(focal[1])
    cx = float(center[0])
    cy = float(center[1])

    rows = []
    values = []
    margin = 8.0
    for y in np.linspace(margin, height - 1 - margin, 33):
        for x in np.linspace(margin, width - 1 - margin, 43):
            ray = raw_calib.unproject(np.array([x, y], dtype=np.float64))
            if ray is None:
                continue

            ray = np.asarray(ray, dtype=np.float64)
            xy = math.hypot(float(ray[0]), float(ray[1]))
            theta = math.atan2(xy, float(ray[2]))
            if theta < 1e-6:
                continue

            rx = (float(x) - cx) / fx
            ry = (float(y) - cy) / fy
            observed_r = math.hypot(rx, ry)
            if not math.isfinite(observed_r):
                continue

            theta2 = theta * theta
            theta3 = theta * theta2
            theta5 = theta3 * theta2
            theta7 = theta5 * theta2
            theta9 = theta7 * theta2
            rows.append([theta3, theta5, theta7, theta9])
            values.append(observed_r - theta)

    if len(rows) < 20:
        raise RuntimeError(
            f"Not enough valid samples to fit KB8 parameters for {raw_calib.get_label()}"
        )

    coeffs, *_ = np.linalg.lstsq(np.asarray(rows), np.asarray(values), rcond=None)
    k1, k2, k3, k4 = [float(v) for v in coeffs]
    return fx, fy, cx, cy, k1, k2, k3, k4


def make_kb8_calibration(raw_calib, focal: Optional[float]):
    width, height = [int(v) for v in raw_calib.get_image_size()]
    fx, fy, cx, cy, k1, k2, k3, k4 = fit_kb8_params_to_fisheye624(raw_calib)

    if focal is not None:
        scale_x = float(focal) / fx
        scale_y = float(focal) / fy
        fx = float(focal)
        fy = float(focal)
        cx *= scale_x
        cy *= scale_y

    params = np.array(
        [
            fx,
            fy,
            cx,
            cy,
            k1,
            k2,
            k3,
            k4,
        ],
        dtype=np.float64,
    )
    return calibration.CameraCalibration(
        raw_calib.get_label() + "-kb8",
        calibration.CameraModelType.KANNALA_BRANDT_K3,
        params,
        raw_calib.get_transform_device_camera(),
        width,
        height,
        raw_calib.get_valid_radius(),
        raw_calib.get_max_solid_angle(),
        raw_calib.get_serial_number(),
    )


def undistort_to_linear(image: np.ndarray, raw_calib, linear_calib) -> np.ndarray:
    return calibration.undistort_by_calibration(image, linear_calib, raw_calib)


def redistort_to_kb8(image: np.ndarray, raw_calib, kb8_calib) -> np.ndarray:
    return calibration.distort_by_calibration(image, kb8_calib, raw_calib)


def make_rectification(left_calib, right_calib, imu_calib) -> Rectification:
    width, height = [int(v) for v in left_calib.get_image_size()]
    t_device_left = matrix_from_se3(left_calib.get_transform_device_camera())
    t_device_right = matrix_from_se3(right_calib.get_transform_device_camera())

    t_left_right = np.linalg.inv(t_device_left) @ t_device_right
    R = t_left_right[:3, :3]
    T = t_left_right[:3, 3]

    f_left = left_calib.get_focal_lengths()[0]
    c_left = left_calib.get_principal_point()
    K_left = np.array(
        [[f_left, 0, c_left[0]], [0, f_left, c_left[1]], [0, 0, 1]], dtype=np.float64
    )

    f_right = right_calib.get_focal_lengths()[0]
    c_right = right_calib.get_principal_point()
    K_right = np.array(
        [[f_right, 0, c_right[0]], [0, f_right, c_right[1]], [0, 0, 1]], dtype=np.float64
    )

    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        K_left, None, K_right, None, (width, height), R, T, alpha=0
    )

    left_map1, left_map2 = cv2.initUndistortRectifyMap(
        K_left, None, R1, P1, (width, height), cv2.CV_32FC1
    )
    right_map1, right_map2 = cv2.initUndistortRectifyMap(
        K_right, None, R2, P2, (width, height), cv2.CV_32FC1
    )

    return Rectification(left_map1, left_map2, right_map1, right_map2)


def process_vrs(
    vrs_path: Path,
    output_dir: Path,
    left_label: str,
    right_label: str,
    imu_label: str,
    overwrite: bool,
    keep_raw_fisheye: bool,
    rectification: Optional[Rectification],
    left_kb8_calib=None,
    right_kb8_calib=None,
) -> list[int]:
    provider = data_provider.create_vrs_data_provider(str(vrs_path))
    left_stream_id = provider.get_stream_id_from_label(left_label)
    right_stream_id = provider.get_stream_id_from_label(right_label)
    imu_stream_id = provider.get_stream_id_from_label(imu_label)

    left_raw_calib = provider.get_device_calibration().get_camera_calib(left_label)
    right_raw_calib = provider.get_device_calibration().get_camera_calib(right_label)
    left_linear_calib = make_linear_calibration(left_raw_calib, None)
    right_linear_calib = make_linear_calibration(right_raw_calib, None)

    left_dir = output_dir / "mav0" / "cam0" / "data"
    right_dir = output_dir / "mav0" / "cam1" / "data"
    imu_file = output_dir / "mav0" / "imu0" / "data.csv"
    timestamps_file = output_dir / "timestamps.txt"

    if output_dir.exists() and overwrite:
        shutil.rmtree(output_dir)
    left_dir.mkdir(parents=True, exist_ok=True)
    right_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "mav0" / "imu0").mkdir(parents=True, exist_ok=True)

    print(f"Extracting images to {output_dir}...")
    timestamps = []

    n = min(provider.get_num_data(left_stream_id), provider.get_num_data(right_stream_id))
    for i in range(n):
        left_img, left_record = provider.get_image_data_by_index(left_stream_id, i)
        right_img, right_record = provider.get_image_data_by_index(right_stream_id, i)
        l_ts = int(left_record.capture_timestamp_ns)
        r_ts = int(right_record.capture_timestamp_ns)

        if abs(l_ts - r_ts) > 10000000:  # 10ms threshold
            continue

        left_np = left_img.to_numpy_array()
        right_np = right_img.to_numpy_array()

        if rectification:
            left_np = cv2.remap(
                left_np, rectification.left_map1, rectification.left_map2, cv2.INTER_LINEAR
            )
            right_np = cv2.remap(
                right_np, rectification.right_map1, rectification.right_map2, cv2.INTER_LINEAR
            )
        else:
            if left_kb8_calib is not None and right_kb8_calib is not None:
                left_np = redistort_to_kb8(left_np, left_raw_calib, left_kb8_calib)
                right_np = redistort_to_kb8(right_np, right_raw_calib, right_kb8_calib)
            elif not keep_raw_fisheye:
                left_np = undistort_to_linear(left_np, left_raw_calib, left_linear_calib)
                right_np = undistort_to_linear(right_np, right_raw_calib, right_linear_calib)

        cv2.imwrite(str(left_dir / f"{l_ts}.png"), left_np)
        cv2.imwrite(str(right_dir / f"{l_ts}.png"), right_np)
        timestamps.append(l_ts)
        if len(timestamps) % 100 == 0:
            print(f"  wrote {len(timestamps)}/{n} stereo pairs")

    with timestamps_file.open("w") as f:
        for ts in timestamps:
            f.write(f"{ts}\n")

    print(f"Extracting IMU data to {imu_file}...")
    with imu_file.open("w") as f:
        f.write("#timestamp [ns],w_x [rad s^-1],w_y [rad s^-1],w_z [rad s^-1],a_x [m s^-2],a_y [m s^-2],a_z [m s^-2]\n")
        for i in range(provider.get_num_data(imu_stream_id)):
            imu_data = provider.get_imu_data_by_index(imu_stream_id, i)
            ts = int(imu_data.capture_timestamp_ns)
            acc = imu_data.accel_msec2
            gyro = imu_data.gyro_radsec
            f.write(f"{ts},{gyro[0]},{gyro[1]},{gyro[2]},{acc[0]},{acc[1]},{acc[2]}\n")

    return timestamps


def fisheye624_as_kb8_params(cam_calib) -> tuple[float, float, float, float, float, float, float, float]:
    params = [float(v) for v in cam_calib.get_projection_params()]
    if len(params) < 7:
        raise RuntimeError(f"Expected at least 7 params for FISHEYE624 approximation")
    focal, cx, cy = params[0], params[1], params[2]
    k1, k2, k3, k4 = params[3], params[4], params[5], params[6]
    return focal, focal, cx, cy, k1, k2, k3, k4


def camera_calib_as_kb8_params(cam_calib) -> tuple[float, float, float, float, float, float, float, float]:
    params = [float(v) for v in cam_calib.get_projection_params()]
    fx, fy, cx, cy = params[:4]
    ks = params[4:8] + [0.0] * max(0, 4 - len(params[4:8]))
    return fx, fy, cx, cy, ks[0], ks[1], ks[2], ks[3]


def fisheye624_params(cam_calib) -> list[float]:
    params = [float(v) for v in cam_calib.get_projection_params()]
    if len(params) < 15:
        params = params + [0.0] * (15 - len(params))
    params = params[:15]
    focal, cx, cy = params[:3]
    return [focal, focal, cx, cy] + params[3:]


def write_stereo_aria_fisheye624_yaml(
    yaml_path: Path,
    left_calib,
    right_calib,
    imu_calib,
    fps: float,
    viewer: bool,
    noise_gyro: float,
    noise_acc: float,
    gyro_walk: float,
    acc_walk: float,
    imu_frequency: float,
    n_features: int,
    scale_factor: float,
    n_levels: int,
    ini_fast: int,
    min_fast: int,
) -> None:
    width, height = [int(v) for v in left_calib.get_image_size()]
    lp = fisheye624_params(left_calib)
    rp = fisheye624_params(right_calib)

    t_device_left = matrix_from_se3(left_calib.get_transform_device_camera())
    t_device_right = matrix_from_se3(right_calib.get_transform_device_camera())
    t_device_imu = matrix_from_se3(imu_calib.get_transform_device_imu())
    t_left_right = np.linalg.inv(t_device_left) @ t_device_right
    t_imu_left = np.linalg.inv(t_device_imu) @ t_device_left

    yaml_text = f"""%YAML:1.0

# Auto-generated for Fisheye624 support.

File.version: "1.0"
loopClosing: 0

Camera.type: "Fisheye624"

Camera1.fx: {lp[0]:.9g}
Camera1.fy: {lp[1]:.9g}
Camera1.cx: {lp[2]:.9g}
Camera1.cy: {lp[3]:.9g}
Camera1.k1: {lp[4]:.9f}
Camera1.k2: {lp[5]:.9f}
Camera1.k3: {lp[6]:.9f}
Camera1.k4: {lp[7]:.9f}
Camera1.k5: {lp[8]:.9f}
Camera1.k6: {lp[9]:.9f}
Camera1.p1: {lp[10]:.9f}
Camera1.p2: {lp[11]:.9f}
Camera1.s1: {lp[12]:.9f}
Camera1.s2: {lp[13]:.9f}
Camera1.s3: {lp[14]:.9f}
Camera1.s4: {lp[15]:.9f}

Camera2.fx: {rp[0]:.9g}
Camera2.fy: {rp[1]:.9g}
Camera2.cx: {rp[2]:.9g}
Camera2.cy: {rp[3]:.9g}
Camera2.k1: {rp[4]:.9f}
Camera2.k2: {rp[5]:.9f}
Camera2.k3: {rp[6]:.9f}
Camera2.k4: {rp[7]:.9f}
Camera2.k5: {rp[8]:.9f}
Camera2.k6: {rp[9]:.9f}
Camera2.p1: {rp[10]:.9f}
Camera2.p2: {rp[11]:.9f}
Camera2.s1: {rp[12]:.9f}
Camera2.s2: {rp[13]:.9f}
Camera2.s3: {rp[14]:.9f}
Camera2.s4: {rp[15]:.9f}

Stereo.T_c1_c2: !!opencv-matrix
{format_opencv_matrix(t_left_right)}
Camera1.overlappingBegin: 0
Camera1.overlappingEnd: {width - 1}

Camera2.overlappingBegin: 0
Camera2.overlappingEnd: {width - 1}

Camera.width: {width}
Camera.height: {height}
Camera.fps: {float(fps):.9g}
Camera.RGB: 1

Stereo.ThDepth: 60.0

IMU.T_b_c1: !!opencv-matrix
{format_opencv_matrix(t_imu_left)}
IMU.NoiseGyro: {noise_gyro:.9g}
IMU.NoiseAcc: {noise_acc:.9g}
IMU.GyroWalk: {gyro_walk:.9g}
IMU.AccWalk: {acc_walk:.9g}
IMU.Frequency: {float(imu_frequency):.1f}

ORBextractor.nFeatures: {n_features}
ORBextractor.scaleFactor: {scale_factor:.9g}
ORBextractor.nLevels: {n_levels}
ORBextractor.iniThFAST: {ini_fast}
ORBextractor.minThFAST: {min_fast}

Viewer.UseViewer: {1 if viewer else 0}
Viewer.KeyFrameSize: 0.05
Viewer.KeyFrameLineWidth: 1.0
Viewer.GraphLineWidth: 0.9
Viewer.PointSize: 2.0
Viewer.CameraSize: 0.08
Viewer.CameraLineWidth: 3.0
Viewer.ViewpointX: 0.0
Viewer.ViewpointY: -0.7
Viewer.ViewpointZ: -1.8
Viewer.ViewpointF: 500.0
Viewer.imageViewScale: 1.0
"""
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(yaml_text, encoding="utf-8")
    print(f"  wrote YAML: {yaml_path}")


def write_stereo_kb8_yaml(
    yaml_path: Path,
    left_calib,
    right_calib,
    imu_calib,
    fps: float,
    viewer: bool,
    noise_gyro: float,
    noise_acc: float,
    gyro_walk: float,
    acc_walk: float,
    imu_frequency: float,
    n_features: int,
    scale_factor: float,
    n_levels: int,
    ini_fast: int,
    min_fast: int,
) -> None:
    width, height = [int(v) for v in left_calib.get_image_size()]
    lfx, lfy, lcx, lcy, lk1, lk2, lk3, lk4 = camera_calib_as_kb8_params(left_calib)
    rfx, rfy, rcx, rcy, rk1, rk2, rk3, rk4 = camera_calib_as_kb8_params(right_calib)

    t_device_left = matrix_from_se3(left_calib.get_transform_device_camera())
    t_device_right = matrix_from_se3(right_calib.get_transform_device_camera())
    t_device_imu = matrix_from_se3(imu_calib.get_transform_device_imu())
    t_left_right = np.linalg.inv(t_device_left) @ t_device_right
    t_imu_left = np.linalg.inv(t_device_imu) @ t_device_left

    yaml_text = f"""%YAML:1.0

# Auto-generated by tools/aria_to_orbslam3_euroc.py.

File.version: "1.0"
loopClosing: 0

Camera.type: "KannalaBrandt8"

Camera1.fx: {lfx:.9g}
Camera1.fy: {lfy:.9g}
Camera1.cx: {lcx:.9g}
Camera1.cy: {lcy:.9g}
Camera1.k1: {lk1:.9f}
Camera1.k2: {lk2:.9f}
Camera1.k3: {lk3:.9f}
Camera1.k4: {lk4:.9f}

Camera2.fx: {rfx:.9g}
Camera2.fy: {rfy:.9g}
Camera2.cx: {rcx:.9g}
Camera2.cy: {rcy:.9g}
Camera2.k1: {rk1:.9f}
Camera2.k2: {rk2:.9f}
Camera2.k3: {rk3:.9f}
Camera2.k4: {rk4:.9f}

Stereo.T_c1_c2: !!opencv-matrix
{format_opencv_matrix(t_left_right)}
Camera1.overlappingBegin: 0
Camera1.overlappingEnd: {width - 1}

Camera2.overlappingBegin: 0
Camera2.overlappingEnd: {width - 1}

Camera.width: {width}
Camera.height: {height}
Camera.fps: {float(fps):.9g}
Camera.RGB: 1

Stereo.ThDepth: 60.0

IMU.T_b_c1: !!opencv-matrix
{format_opencv_matrix(t_imu_left)}
IMU.NoiseGyro: {noise_gyro:.9g}
IMU.NoiseAcc: {noise_acc:.9g}
IMU.GyroWalk: {gyro_walk:.9g}
IMU.AccWalk: {acc_walk:.9g}
IMU.Frequency: {float(imu_frequency):.1f}

ORBextractor.nFeatures: {n_features}
ORBextractor.scaleFactor: {scale_factor:.9g}
ORBextractor.nLevels: {n_levels}
ORBextractor.iniThFAST: {ini_fast}
ORBextractor.minThFAST: {min_fast}

Viewer.UseViewer: {1 if viewer else 0}
Viewer.KeyFrameSize: 0.05
Viewer.KeyFrameLineWidth: 1.0
Viewer.GraphLineWidth: 0.9
Viewer.PointSize: 2.0
Viewer.CameraSize: 0.08
Viewer.CameraLineWidth: 3.0
Viewer.ViewpointX: 0.0
Viewer.ViewpointY: -0.7
Viewer.ViewpointZ: -1.8
Viewer.ViewpointF: 500.0
Viewer.imageViewScale: 1.0
"""
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(yaml_text, encoding="utf-8")
    print(f"  wrote YAML: {yaml_path}")


def write_mono_yaml(
    yaml_path: Path,
    calib,
    imu_calib,
    fps: float,
    viewer: bool,
    noise_gyro: float,
    noise_acc: float,
    gyro_walk: float,
    acc_walk: float,
    imu_frequency: float,
    n_features: int,
    scale_factor: float,
    n_levels: int,
    ini_fast: int,
    min_fast: int,
) -> None:
    width, height = [int(v) for v in calib.get_image_size()]
    fx, fy, cx, cy = [float(v) for v in calib.get_projection_params()[:4]]

    t_device_imu = matrix_from_se3(imu_calib.get_transform_device_imu())
    t_device_cam = matrix_from_se3(calib.get_transform_device_camera())
    t_imu_cam = np.linalg.inv(t_device_imu) @ t_device_cam

    yaml_text = f"""%YAML:1.0

# Auto-generated by tools/aria_to_orbslam3_euroc.py.

File.version: "1.0"
loopClosing: 0

Camera.type: "Pinhole"

Camera1.fx: {fx:.9g}
Camera1.fy: {fy:.9g}
Camera1.cx: {cx:.9g}
Camera1.cy: {cy:.9g}

Camera.width: {width}
Camera.height: {height}
Camera.fps: {float(fps):.9g}
Camera.RGB: 1

IMU.T_b_c1: !!opencv-matrix
{format_opencv_matrix(t_imu_cam)}
IMU.NoiseGyro: {noise_gyro:.9g}
IMU.NoiseAcc: {noise_acc:.9g}
IMU.GyroWalk: {gyro_walk:.9g}
IMU.AccWalk: {acc_walk:.9g}
IMU.Frequency: {float(imu_frequency):.1f}

ORBextractor.nFeatures: {n_features}
ORBextractor.scaleFactor: {scale_factor:.9g}
ORBextractor.nLevels: {n_levels}
ORBextractor.iniThFAST: {ini_fast}
ORBextractor.minThFAST: {min_fast}

Viewer.UseViewer: {1 if viewer else 0}
Viewer.KeyFrameSize: 0.05
Viewer.KeyFrameLineWidth: 1.0
Viewer.GraphLineWidth: 0.9
Viewer.PointSize: 2.0
Viewer.CameraSize: 0.08
Viewer.CameraLineWidth: 3.0
Viewer.ViewpointX: 0.0
Viewer.ViewpointY: -0.7
Viewer.ViewpointZ: -1.8
Viewer.ViewpointF: 500.0
Viewer.imageViewScale: 1.0
"""
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(yaml_text, encoding="utf-8")
    print(f"  wrote YAML: {yaml_path}")


def write_stereo_yaml(
    yaml_path: Path,
    left_calib,
    right_calib,
    imu_calib,
    fps: float,
    viewer: bool,
    noise_gyro: float,
    noise_acc: float,
    gyro_walk: float,
    acc_walk: float,
    imu_frequency: float,
    n_features: int,
    scale_factor: float,
    n_levels: int,
    ini_fast: int,
    min_fast: int,
) -> None:
    width, height = [int(v) for v in left_calib.get_image_size()]
    lfx, lfy, lcx, lcy = [float(v) for v in left_calib.get_projection_params()[:4]]
    rfx, rfy, rcx, rcy = [float(v) for v in right_calib.get_projection_params()[:4]]

    t_device_left = matrix_from_se3(left_calib.get_transform_device_camera())
    t_device_right = matrix_from_se3(right_calib.get_transform_device_camera())
    t_device_imu = matrix_from_se3(imu_calib.get_transform_device_imu())

    t_left_right = np.linalg.inv(t_device_left) @ t_device_right
    t_imu_left = np.linalg.inv(t_device_imu) @ t_device_left

    yaml_text = f"""%YAML:1.0

# Auto-generated by tools/aria_to_orbslam3_euroc.py.

File.version: "1.0"
loopClosing: 0

Camera.type: "Rectified"

Camera1.fx: {lfx:.9g}
Camera1.fy: {lfy:.9g}
Camera1.cx: {lcx:.9g}
Camera1.cy: {lcy:.9g}

Camera2.fx: {rfx:.9g}
Camera2.fy: {rfy:.9g}
Camera2.cx: {rcx:.9g}
Camera2.cy: {rcy:.9g}

Stereo.b: {np.linalg.norm(t_left_right[:3, 3]):.9g}
Stereo.T_c1_c2: !!opencv-matrix
{format_opencv_matrix(t_left_right)}

Camera.width: {width}
Camera.height: {height}
Camera.fps: {float(fps):.9g}
Camera.RGB: 1

Stereo.ThDepth: 60.0

IMU.T_b_c1: !!opencv-matrix
{format_opencv_matrix(t_imu_left)}
IMU.NoiseGyro: {noise_gyro:.9g}
IMU.NoiseAcc: {noise_acc:.9g}
IMU.GyroWalk: {gyro_walk:.9g}
IMU.AccWalk: {acc_walk:.9g}
IMU.Frequency: {float(imu_frequency):.1f}

ORBextractor.nFeatures: {n_features}
ORBextractor.scaleFactor: {scale_factor:.9g}
ORBextractor.nLevels: {n_levels}
ORBextractor.iniThFAST: {ini_fast}
ORBextractor.minThFAST: {min_fast}

Viewer.UseViewer: {1 if viewer else 0}
Viewer.KeyFrameSize: 0.05
Viewer.KeyFrameLineWidth: 1.0
Viewer.GraphLineWidth: 0.9
Viewer.PointSize: 2.0
Viewer.CameraSize: 0.08
Viewer.CameraLineWidth: 3.0
Viewer.ViewpointX: 0.0
Viewer.ViewpointY: -0.7
Viewer.ViewpointZ: -1.8
Viewer.ViewpointF: 500.0
Viewer.imageViewScale: 1.0
"""
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(yaml_text, encoding="utf-8")
    print(f"  wrote YAML: {yaml_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Convert Aria VRS to ORB-SLAM3 EuRoC layout with IMU data."
    )
    parser.add_argument("--input", type=Path, required=True, help="Input VRS file")
    parser.add_argument("--output", type=Path, required=True, help="Output directory")
    parser.add_argument(
        "--mode",
        default="stereo-inertial",
        choices=[
            "stereo-inertial",
            "mono-inertial",
            "stereo-fisheye-inertial",
            "stereo-kb8-inertial",
            "stereo-aria-fisheye",
        ],
        help="Output layout/YAML for ORB-SLAM3.",
    )
    parser.add_argument("--left", default="camera-601-1", help="Left camera label")
    parser.add_argument("--right", default="camera-601-2", help="Right camera label")
    parser.add_argument("--imu", default="imu-right", help="IMU label")
    parser.add_argument("--viewer", type=int, default=1, help="Use viewer in YAML")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output")
    parser.add_argument("--n_features", type=int, default=1500)
    parser.add_argument("--scale_factor", type=float, default=1.2)
    parser.add_argument("--n_levels", type=int, default=8)
    parser.add_argument("--ini_fast", type=int, default=20)
    parser.add_argument("--min_fast", type=int, default=7)
    parser.add_argument("--noise_gyro", type=float, default=0.0001)
    parser.add_argument("--noise_acc", type=float, default=0.01)
    parser.add_argument("--gyro_walk", type=float, default=1e-05)
    parser.add_argument("--acc_walk", type=float, default=0.001)

    args = parser.parse_args()

    provider = data_provider.create_vrs_data_provider(str(args.input))
    left_raw_calib = provider.get_device_calibration().get_camera_calib(args.left)
    right_raw_calib = provider.get_device_calibration().get_camera_calib(args.right)
    imu_calib = provider.get_device_calibration().get_imu_calib(args.imu)

    rectification = None
    left_kb8_calib = None
    right_kb8_calib = None

    if args.mode == "stereo-inertial":
        rectification = make_rectification(left_raw_calib, right_raw_calib, imu_calib)
    elif args.mode == "stereo-kb8-inertial":
        left_kb8_calib = make_kb8_calibration(left_raw_calib, None)
        right_kb8_calib = make_kb8_calibration(right_raw_calib, None)

    timestamps = process_vrs(
        args.input,
        args.output,
        args.left,
        args.right,
        args.imu,
        args.overwrite,
        args.mode in ["stereo-fisheye-inertial", "stereo-aria-fisheye"],
        rectification,
        left_kb8_calib,
        right_kb8_calib,
    )

    fps = 1e9 / np.median(np.diff(timestamps))
    imu_stream_id = provider.get_stream_id_from_label(args.imu)
    imu_count = min(provider.get_num_data(imu_stream_id), 100)
    imu_ts = [
        int(provider.get_imu_data_by_index(imu_stream_id, i).capture_timestamp_ns)
        for i in range(imu_count)
    ]
    imu_frequency = 1e9 / np.median(np.diff(imu_ts))

    yaml_path = args.output / "Aria.yaml"
    if args.mode == "mono-inertial":
        write_mono_yaml(
            yaml_path,
            left_raw_calib,
            imu_calib,
            fps,
            bool(args.viewer),
            args.noise_gyro,
            args.noise_acc,
            args.gyro_walk,
            args.acc_walk,
            imu_frequency,
            args.n_features,
            args.scale_factor,
            args.n_levels,
            args.ini_fast,
            args.min_fast,
        )
    elif args.mode == "stereo-inertial":
        write_stereo_yaml(
            yaml_path,
            left_raw_calib,
            right_raw_calib,
            imu_calib,
            fps,
            bool(args.viewer),
            args.noise_gyro,
            args.noise_acc,
            args.gyro_walk,
            args.acc_walk,
            imu_frequency,
            args.n_features,
            args.scale_factor,
            args.n_levels,
            args.ini_fast,
            args.min_fast,
        )
    elif args.mode == "stereo-fisheye-inertial" or args.mode == "stereo-kb8-inertial":
        write_stereo_kb8_yaml(
            yaml_path,
            left_kb8_calib if left_kb8_calib else left_raw_calib,
            right_kb8_calib if right_kb8_calib else right_raw_calib,
            imu_calib,
            fps,
            bool(args.viewer),
            args.noise_gyro,
            args.noise_acc,
            args.gyro_walk,
            args.acc_walk,
            imu_frequency,
            args.n_features,
            args.scale_factor,
            args.n_levels,
            args.ini_fast,
            args.min_fast,
        )
    elif args.mode == "stereo-aria-fisheye":
        write_stereo_aria_fisheye624_yaml(
            yaml_path,
            left_raw_calib,
            right_raw_calib,
            imu_calib,
            fps,
            bool(args.viewer),
            args.noise_gyro,
            args.noise_acc,
            args.gyro_walk,
            args.acc_walk,
            imu_frequency,
            args.n_features,
            args.scale_factor,
            args.n_levels,
            args.ini_fast,
            args.min_fast,
        )

    manifest = {
        "vrs_path": str(args.input),
        "output_dir": str(args.output),
        "yaml_path": str(yaml_path),
        "timestamps_path": str(args.output / "timestamps.txt"),
        "mode": args.mode,
        "entry_point": "aria_stereo_aria_fisheye" if args.mode == "stereo-aria-fisheye" else "aria_stereo_inertial"
    }
    with (args.output / "conversion_manifest.json").open("w") as f:
        json.dump(manifest, f, indent=2)


if __name__ == "__main__":
    main()
