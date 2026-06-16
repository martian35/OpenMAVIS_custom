#!/usr/bin/env python3
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median


def resolve_output_and_sparse(path_str: str):
    path = Path(path_str).expanduser().resolve()
    if (path / "cameras.txt").is_file() and (path / "images.txt").is_file():
        sparse_dir = path
        output_dir = path.parent.parent if path.name == "0" and path.parent.name == "sparse" else None
        return output_dir, sparse_dir
    if (path / "sparse" / "0" / "images.txt").is_file():
        return path, path / "sparse" / "0"
    if (path / "sparse_slam_cam" / "0" / "images.txt").is_file():
        return path, path / "sparse_slam_cam" / "0"
    raise FileNotFoundError(f"Could not resolve model from: {path}")


def resolve_related_orb_export(output_dir: Path):
    if not output_dir:
        return None
    direct = output_dir / "keyframes.jsonl"
    if direct.is_file():
        return output_dir
    if output_dir.parts[-3:-1] == ("orb_gs_bridge", "3dgs_data"):
        seq_name = output_dir.name
        candidates = [seq_name]
        for suffix in ("_colored", "_mps_full_100", "_mps_full_500"):
            if seq_name.endswith(suffix):
                candidates.append(seq_name[: -len(suffix)])
        runs_root = output_dir.parent.parent / "runs"
        for cand in candidates:
            orb_export = runs_root / cand / "orb_export"
            if (orb_export / "keyframes.jsonl").is_file():
                return orb_export
    return None


def parse_cameras_txt(path: Path):
    cams = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            cams[int(parts[0])] = {
                "model": parts[1],
                "width": int(parts[2]),
                "height": int(parts[3]),
                "params": [float(v) for v in parts[4:]],
            }
    return cams


def parse_images_txt(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 10:
                continue
            rows.append(
                {
                    "image_id": int(parts[0]),
                    "qvec": tuple(float(v) for v in parts[1:5]),
                    "tvec": tuple(float(v) for v in parts[5:8]),
                    "camera_id": int(parts[8]),
                    "image_name": parts[9],
                }
            )
    return rows


def load_keyframes_jsonl(output_dir: Path):
    output_dir = resolve_related_orb_export(output_dir)
    if not output_dir:
        return []
    path = output_dir / "keyframes.jsonl"
    if not path.is_file():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_rgb_match_summary(output_dir: Path):
    if not output_dir:
        return []
    path = output_dir / "rgb_match_summary.csv"
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def qvec_to_rotmat(qw, qx, qy, qz):
    norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if norm == 0:
        return None
    qw, qx, qy, qz = [v / norm for v in (qw, qx, qy, qz)]
    return [
        [
            1 - 2 * (qy * qy + qz * qz),
            2 * (qx * qy - qz * qw),
            2 * (qx * qz + qy * qw),
        ],
        [
            2 * (qx * qy + qz * qw),
            1 - 2 * (qx * qx + qz * qz),
            2 * (qy * qz - qx * qw),
        ],
        [
            2 * (qx * qz - qy * qw),
            2 * (qy * qz + qx * qw),
            1 - 2 * (qx * qx + qy * qy),
        ],
    ]


def transpose3(r):
    return [[r[j][i] for j in range(3)] for i in range(3)]


def matmul3(a, b):
    out = [[0.0] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            out[i][j] = sum(a[i][k] * b[k][j] for k in range(3))
    return out


def matvec3(r, t):
    return (
        r[0][0] * t[0] + r[0][1] * t[1] + r[0][2] * t[2],
        r[1][0] * t[0] + r[1][1] * t[1] + r[1][2] * t[2],
        r[2][0] * t[0] + r[2][1] * t[1] + r[2][2] * t[2],
    )


def fro_identity_error(r):
    ident = matmul3(transpose3(r), r)
    return math.sqrt(sum((ident[i][j] - (1.0 if i == j else 0.0)) ** 2 for i in range(3) for j in range(3)))


def vec_norm(v):
    return math.sqrt(sum(x * x for x in v))


def read_tcw_twc_pairs(output_dir: Path):
    rows = load_keyframes_jsonl(output_dir)
    if not rows:
        return []
    pairs = []
    for row in rows:
        tcw = row.get("Tcw")
        twc = row.get("Twc")
        if tcw and twc:
            pairs.append((tcw, twc))
    return pairs


def normalize_matrix4(m):
    if not m:
        return None
    if isinstance(m[0], list):
        return m
    if len(m) == 16:
        return [m[0:4], m[4:8], m[8:12], m[12:16]]
    return None


def inverse_sanity_from_keyframes(output_dir: Path):
    pairs = read_tcw_twc_pairs(output_dir)
    if not pairs:
        return None
    trans_errors = []
    rot_errors = []
    for tcw, twc in pairs:
        r_cw = normalize_matrix4(tcw)
        r_wc = normalize_matrix4(twc)
        if r_cw is None or r_wc is None:
            continue
        rot_cw = [row[:3] for row in r_cw[:3]]
        rot_wc = [row[:3] for row in r_wc[:3]]
        t_cw = (r_cw[0][3], r_cw[1][3], r_cw[2][3])
        t_wc = (r_wc[0][3], r_wc[1][3], r_wc[2][3])
        prod = matmul3(rot_cw, rot_wc)
        rot_err = math.sqrt(sum((prod[i][j] - (1.0 if i == j else 0.0)) ** 2 for i in range(3) for j in range(3)))
        t_check = matvec3(rot_cw, t_wc)
        trans_err = vec_norm((t_check[0] + t_cw[0], t_check[1] + t_cw[1], t_check[2] + t_cw[2]))
        rot_errors.append(rot_err)
        trans_errors.append(trans_err)
    if not rot_errors:
        return None
    return {
        "count": len(pairs),
        "rot_err_min": min(rot_errors),
        "rot_err_mean": mean(rot_errors),
        "rot_err_max": max(rot_errors),
        "trans_err_min": min(trans_errors),
        "trans_err_mean": mean(trans_errors),
        "trans_err_max": max(trans_errors),
    }


def inspect(path_str: str):
    output_dir, sparse_dir = resolve_output_and_sparse(path_str)
    cameras = parse_cameras_txt(sparse_dir / "cameras.txt") if (sparse_dir / "cameras.txt").is_file() else {}
    images = parse_images_txt(sparse_dir / "images.txt")

    qnorms = [vec_norm(img["qvec"]) for img in images]
    orth_errs = []
    valid_pose = 0
    for img in images:
        r = qvec_to_rotmat(*img["qvec"])
        if r is None:
            continue
        orth_errs.append(fro_identity_error(r))
        valid_pose += 1

    inv = inverse_sanity_from_keyframes(output_dir)
    rgb_rows = load_rgb_match_summary(output_dir)
    image_count = len(images)
    match_rate = (len({r.get('image_name') for r in rgb_rows if r.get('image_name')}) / image_count) if rgb_rows and image_count else float("nan")

    cam = next(iter(cameras.values()), None)
    fx = fy = cx = cy = float("nan")
    if cam and len(cam["params"]) >= 4:
        fx, fy, cx, cy = cam["params"][:4]

    print(f"[model] {path_str}")
    print(f"  sparse_dir: {sparse_dir}")
    print(f"  output_dir: {output_dir if output_dir else 'n/a'}")
    print(f"  number of cameras: {len(cameras)}")
    print(f"  number of images: {image_count}")
    print(f"  number of valid poses: {valid_pose}")
    print(f"  image resolution: {cam['width']}x{cam['height']}" if cam else "  image resolution: n/a")
    print(f"  camera model: {cam['model']}" if cam else "  camera model: n/a")
    print(f"  fx, fy, cx, cy: {fx:.9f}, {fy:.9f}, {cx:.9f}, {cy:.9f}")
    print(
        "  quaternion norm min/mean/max: "
        f"{min(qnorms) if qnorms else float('nan'):.9f}, "
        f"{mean(qnorms) if qnorms else float('nan'):.9f}, "
        f"{max(qnorms) if qnorms else float('nan'):.9f}"
    )
    print(
        "  rotation orthonormality error min/mean/max: "
        f"{min(orth_errs) if orth_errs else float('nan'):.9e}, "
        f"{mean(orth_errs) if orth_errs else float('nan'):.9e}, "
        f"{max(orth_errs) if orth_errs else float('nan'):.9e}"
    )
    print(f"  filename timestamp <-> pose timestamp matching rate: {match_rate:.3%}" if rgb_rows else "  filename timestamp <-> pose timestamp matching rate: unavailable")
    if inv:
        print(
            "  Tcw/Twc inverse sanity rotation err min/mean/max: "
            f"{inv['rot_err_min']:.9e}, {inv['rot_err_mean']:.9e}, {inv['rot_err_max']:.9e}"
        )
        print(
            "  Tcw/Twc inverse sanity translation err min/mean/max: "
            f"{inv['trans_err_min']:.9e}, {inv['trans_err_mean']:.9e}, {inv['trans_err_max']:.9e}"
        )
    else:
        print("  Tcw/Twc inverse sanity check: unavailable")


def main():
    parser = argparse.ArgumentParser(description="Check pose convention and inverse sanity for one or two models.")
    parser.add_argument("paths", nargs="+", help="One or two sparse/0 directories or output directories")
    args = parser.parse_args()
    for idx, path_str in enumerate(args.paths):
        if idx:
            print()
        inspect(path_str)


if __name__ == "__main__":
    main()
