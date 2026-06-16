#!/usr/bin/env python3
#
# Deprecated: use tools/aria_evo_prepare.py through
# scripts/aria_pipeline/30_prepare_evo_aria.sh
from __future__ import annotations

import argparse
import csv
import bisect
import statistics
from pathlib import Path
from typing import Iterable


def find_single(root: Path, pattern: str) -> Path:
    matches = sorted(root.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No match for {pattern} under {root}")
    if len(matches) > 1:
        joined = "\n".join(str(p) for p in matches)
        raise RuntimeError(f"Multiple matches for {pattern} under {root}:\n{joined}")
    return matches[0]


def detect_scale(values: list[float]) -> tuple[str, float]:
    if not values:
        raise RuntimeError("No timestamps to detect scale")
    vmax = max(values)
    if vmax > 1e17:
        return "ns", 1e-9
    if vmax > 1e14:
        return "us", 1e-6
    if vmax > 1e11:
        return "ms", 1e-3
    return "s", 1.0


def read_openmavis_tum(src: Path) -> tuple[list[str], list[float]]:
    lines = []
    ts_values = []
    with src.open() as f:
      for raw in f:
        line = raw.strip()
        if not line or line.startswith("#"):
          continue
        parts = line.split()
        if len(parts) != 8:
          raise RuntimeError(f"Unexpected ORB trajectory format in {src}: {line}")
        ts_values.append(float(parts[0]))
        lines.append(parts)
    scale_name, scale = detect_scale(ts_values)
    out_lines = []
    scaled_ts = []
    for parts in lines:
        ts = float(parts[0]) * scale
        scaled_ts.append(ts)
        out_lines.append(" ".join([f"{ts:.9f}"] + parts[1:]))
    return out_lines, scaled_ts


def resolve_header(name: str, fieldnames: Iterable[str]) -> str:
    fieldset = set(fieldnames)
    if name in fieldset:
        return name
    raise RuntimeError(f"Required column '{name}' not found. Columns: {sorted(fieldset)}")


def select_mps_timestamp_column(cols: list[str]) -> tuple[str, float, str]:
    priority = [
        ("tracking_timestamp_us", 1e-6, "us_to_s"),
        ("tracking_timestamp_ns", 1e-9, "ns_to_s"),
        ("timestamp_us", 1e-6, "us_to_s"),
        ("timestamp_ns", 1e-9, "ns_to_s"),
        ("utc_timestamp_ns", 1e-9, "ns_to_s"),
    ]
    for name, scale, label in priority:
        if name in cols:
            return name, scale, label
    for name in cols:
        if name.endswith("_s") or name == "timestamp_s":
            return name, 1.0, "identity"
    raise RuntimeError(f"No supported timestamp column in MPS CSV. Columns: {cols}")


def read_mps_csv(src: Path) -> tuple[list[str], list[float], str, str, tuple[float, float]]:
    with src.open() as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise RuntimeError(f"No header found in {src}")
        cols = reader.fieldnames
        ts_col, scale, scale_label = select_mps_timestamp_column(cols)
        tx = resolve_header("tx_world_device", cols)
        ty = resolve_header("ty_world_device", cols)
        tz = resolve_header("tz_world_device", cols)
        qx = resolve_header("qx_world_device", cols)
        qy = resolve_header("qy_world_device", cols)
        qz = resolve_header("qz_world_device", cols)
        qw = resolve_header("qw_world_device", cols)

        rows = list(reader)
        ts_raw = [float(r[ts_col]) for r in rows]
        lines = []
        scaled_ts = []
        for r in rows:
            ts = float(r[ts_col]) * scale
            scaled_ts.append(ts)
            lines.append(
                f"{ts:.9f} {float(r[tx]):.9f} {float(r[ty]):.9f} {float(r[tz]):.9f} "
                f"{float(r[qx]):.9f} {float(r[qy]):.9f} {float(r[qz]):.9f} {float(r[qw]):.9f}"
            )
    return lines, scaled_ts, ts_col, scale_label, (min(ts_raw), max(ts_raw))


def write_tum(dst: Path, lines: list[str]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("# timestamp tx ty tz qx qy qz qw\n" + "\n".join(lines) + "\n")


def nearest_diffs(reference: list[float], query: list[float]) -> list[float]:
    if not reference or not query:
        return []
    ref = sorted(reference)
    diffs = []
    for t in query:
        i = bisect.bisect_left(ref, t)
        cand = []
        if i < len(ref):
            cand.append(abs(ref[i] - t))
        if i > 0:
            cand.append(abs(ref[i - 1] - t))
        if cand:
            diffs.append(min(cand))
    return diffs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--repo-root", required=True, type=Path)
    ap.add_argument("--aria-root", required=True, type=Path)
    ap.add_argument("--result-dir", required=True, type=Path)
    args = ap.parse_args()

    seq = args.seq
    repo_root = args.repo_root
    aria_root = args.aria_root
    result_root = args.result_dir
    raw_dir = aria_root / seq
    evo_dir = result_root / "evo"
    evo_dir.mkdir(parents=True, exist_ok=True)
    openmavis_dir = result_root / "openmavis"

    est_f_src = openmavis_dir / f"f_aria_{seq}.txt"
    est_kf_src = openmavis_dir / f"kf_aria_{seq}.txt"
    if not est_f_src.exists():
        est_f_src = repo_root / f"f_aria_{seq}.txt"
    if not est_kf_src.exists():
        est_kf_src = repo_root / f"kf_aria_{seq}.txt"
    if not est_f_src.exists():
        raise FileNotFoundError(f"Estimated trajectory not found for {seq}")

    gt_csv = find_single(raw_dir, "**/slam/closed_loop_trajectory.csv")

    est_f_lines, est_f_ts = read_openmavis_tum(est_f_src)
    est_kf_lines, est_kf_ts = ([], [])
    if est_kf_src.exists():
        est_kf_lines, est_kf_ts = read_openmavis_tum(est_kf_src)
    gt_lines, gt_ts, mps_ts_col, mps_scale_label, raw_mps_range = read_mps_csv(gt_csv)

    est_f_out = evo_dir / "estimated_f.tum"
    est_kf_out = evo_dir / "estimated_kf.tum"
    gt_out = evo_dir / "groundtruth_mps.tum"
    write_tum(est_f_out, est_f_lines)
    if est_kf_lines:
        write_tum(est_kf_out, est_kf_lines)
    write_tum(gt_out, gt_lines)

    overlap_start = max(min(est_f_ts), min(gt_ts))
    overlap_end = min(max(est_f_ts), max(gt_ts))
    est_f_diffs = nearest_diffs(gt_ts, est_f_ts)
    est_kf_diffs = nearest_diffs(gt_ts, est_kf_ts)
    summary = evo_dir / "conversion_summary.txt"
    summary.write_text(
        "\n".join(
            [
                f"seq: {seq}",
                f"estimated_f_src: {est_f_src}",
                f"estimated_kf_src: {est_kf_src if est_kf_lines else 'missing'}",
                f"groundtruth_csv: {gt_csv}",
                f"selected_mps_timestamp_column: {mps_ts_col}",
                f"selected_mps_timestamp_scale: {mps_scale_label}",
                f"estimated_f_count: {len(est_f_lines)}",
                f"estimated_kf_count: {len(est_kf_lines)}",
                f"groundtruth_count: {len(gt_lines)}",
                f"raw_mps_timestamp_range: {raw_mps_range[0]:.9f} .. {raw_mps_range[1]:.9f}",
                f"groundtruth_seconds_range: {min(gt_ts):.9f} .. {max(gt_ts):.9f}",
                f"estimated_f_range: {min(est_f_ts):.9f} .. {max(est_f_ts):.9f}",
                f"estimated_kf_range: {min(est_kf_ts):.9f} .. {max(est_kf_ts):.9f}" if est_kf_ts else "estimated_kf_range: missing",
                f"timestamp_overlap_range: {overlap_start:.9f} .. {overlap_end:.9f}",
                f"timestamp_overlap_duration_sec: {max(0.0, overlap_end - overlap_start):.9f}",
                f"estimated_f_vs_gt_nearest_median_diff_sec: {statistics.median(est_f_diffs):.9f}" if est_f_diffs else "estimated_f_vs_gt_nearest_median_diff_sec: n/a",
                f"estimated_f_matches_under_0.01s: {sum(d <= 0.01 for d in est_f_diffs)}" if est_f_diffs else "estimated_f_matches_under_0.01s: 0",
                f"estimated_kf_vs_gt_nearest_median_diff_sec: {statistics.median(est_kf_diffs):.9f}" if est_kf_diffs else "estimated_kf_vs_gt_nearest_median_diff_sec: n/a",
                f"estimated_kf_matches_under_0.01s: {sum(d <= 0.01 for d in est_kf_diffs)}" if est_kf_diffs else "estimated_kf_matches_under_0.01s: 0",
            ]
        )
        + "\n"
    )
    print(f"Wrote {est_f_out}")
    if est_kf_lines:
        print(f"Wrote {est_kf_out}")
    print(f"Wrote {gt_out}")
    print(f"Wrote {summary}")


if __name__ == "__main__":
    main()
