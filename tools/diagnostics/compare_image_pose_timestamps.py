#!/usr/bin/env python3
import argparse
import csv
import json
import re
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


def parse_timestamp_ns_from_name(name: str):
    stem = Path(name).stem
    if stem.isdigit():
        return int(stem)
    match = re.search(r"(\d{9,})", stem)
    if match:
        return int(match.group(1))
    return None


def parse_images_txt(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 10:
                rows.append({"image_id": int(parts[0]), "image_name": parts[9]})
    return rows


def load_rgb_match_summary(output_dir: Path):
    path = output_dir / "rgb_match_summary.csv" if output_dir else None
    if not path or not path.is_file():
        return []
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_keyframes_jsonl(output_dir: Path):
    output_dir = resolve_related_orb_export(output_dir)
    path = output_dir / "keyframes.jsonl" if output_dir else None
    if not path or not path.is_file():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def inspect(path_str: str):
    output_dir, sparse_dir = resolve_output_and_sparse(path_str)
    images = parse_images_txt(sparse_dir / "images.txt")
    filename_ts = [parse_timestamp_ns_from_name(row["image_name"]) for row in images]
    parsed = [ts for ts in filename_ts if ts is not None]

    rgb_rows = load_rgb_match_summary(output_dir)
    keyframes = load_keyframes_jsonl(output_dir)

    print(f"[model] {path_str}")
    print(f"  sparse_dir: {sparse_dir}")
    print(f"  output_dir: {output_dir if output_dir else 'n/a'}")
    print(f"  number of images: {len(images)}")
    print(f"  filename timestamp parseable: {len(parsed)}/{len(images)}")

    if rgb_rows:
        dts = [float(r["dt_ms"]) for r in rgb_rows if r.get("dt_ms")]
        matched = len({r.get("image_name") for r in rgb_rows if r.get("image_name")})
        print("  pose timestamp source: rgb_match_summary.csv")
        print(f"  filename timestamp <-> pose timestamp matching rate: {matched / len(images):.3%} ({matched}/{len(images)})")
        print(f"  match dt ms min/mean/median/max: {min(dts):.6f}, {mean(dts):.6f}, {median(dts):.6f}, {max(dts):.6f}")
        return

    if keyframes:
        keyframe_ts = []
        for row in keyframes:
            ts_ns = row.get("timestamp_ns")
            if ts_ns is None and "timestamp" in row:
                ts_ns = int(round(float(row["timestamp"]) * 1e9))
            if ts_ns is not None:
                keyframe_ts.append(int(ts_ns))

        if parsed and keyframe_ts:
            keyframe_set = set(keyframe_ts)
            exact = sum(1 for ts in parsed if ts in keyframe_set)
            print("  pose timestamp source: keyframes.jsonl")
            print(f"  filename timestamp <-> pose timestamp matching rate: {exact / len(images):.3%} ({exact}/{len(images)})")
        else:
            print("  pose timestamp source: keyframes.jsonl")
            print("  filename timestamp <-> pose timestamp matching rate: unavailable")
        return

    print("  pose timestamp source: unavailable")
    print("  filename timestamp <-> pose timestamp matching rate: unavailable")


def main():
    parser = argparse.ArgumentParser(description="Compare image filename timestamps and pose timestamps.")
    parser.add_argument("paths", nargs="+", help="One or two sparse/0 directories or output directories")
    args = parser.parse_args()
    for idx, path_str in enumerate(args.paths):
        if idx:
            print()
        inspect(path_str)


if __name__ == "__main__":
    main()
