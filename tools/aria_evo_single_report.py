#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import re
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages


STAT_KEYS = ["max", "mean", "median", "min", "rmse", "sse", "std"]


def run(cmd: list[str]) -> str:
    print(" ".join(cmd))
    result = subprocess.run(cmd, text=True, capture_output=True, check=True)
    return result.stdout + (("\n[stderr]\n" + result.stderr) if result.stderr else "")


def run_metric(kind: str, relation: str, ref: Path, est: Path, t_max_diff: float) -> str:
    cmd = [
        kind,
        "tum",
        str(ref),
        str(est),
        "--align",
        "--correct_scale",
        "--t_max_diff",
        str(t_max_diff),
        "-r",
        relation,
        "--no_warnings",
    ]
    if kind == "evo_rpe":
        cmd += ["--delta", "1", "--delta_unit", "m"]
    return run(cmd)


def parse_stats(text: str) -> dict[str, float]:
    stats: dict[str, float] = {}
    for line in text.splitlines():
        match = re.match(r"\s*(max|mean|median|min|rmse|sse|std)\s+([-+0-9.eE]+)\s*$", line)
        if match:
            stats[match.group(1)] = float(match.group(2))
    return stats


def load_tum(path: Path) -> np.ndarray:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            p = line.split()
            if len(p) >= 4:
                rows.append([float(p[0]), float(p[1]), float(p[2]), float(p[3])])
    return np.asarray(rows, dtype=float)


def associate_by_time(ref: np.ndarray, est: np.ndarray, max_diff: float) -> tuple[np.ndarray, np.ndarray]:
    pairs_ref = []
    pairs_est = []
    j = 0
    for e in est:
        while j + 1 < len(ref) and ref[j + 1, 0] <= e[0]:
            j += 1
        candidates = [j]
        if j + 1 < len(ref):
            candidates.append(j + 1)
        best = min(candidates, key=lambda idx: abs(ref[idx, 0] - e[0]))
        if abs(ref[best, 0] - e[0]) <= max_diff:
            pairs_ref.append(ref[best])
            pairs_est.append(e)
    return np.asarray(pairs_ref), np.asarray(pairs_est)


def umeyama_align(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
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


def align_points(est_xyz: np.ndarray, ref_xyz: np.ndarray) -> np.ndarray:
    scale, rot, trans = umeyama_align(est_xyz, ref_xyz)
    return (scale * (rot @ est_xyz.T)).T + trans


def plot_table_page(pdf: PdfPages, title: str, rows: list[dict[str, object]]) -> None:
    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    ax.axis("off")
    ax.set_title(title, fontsize=16, pad=18)
    columns = ["metric", "unit", "rmse", "mean", "median", "std", "min", "max"]
    table_data = []
    for row in rows:
        table_data.append(
            [
                row["metric"],
                row["unit"],
                *[f"{row.get(k, float('nan')):.6g}" for k in ["rmse", "mean", "median", "std", "min", "max"]],
            ]
        )
    table = ax.table(cellText=table_data, colLabels=columns, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.45)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def plot_trajectory_page(pdf: PdfPages, ref: np.ndarray, est: np.ndarray, title: str, max_diff: float) -> None:
    ref_a, est_a = associate_by_time(ref, est, max_diff)
    est_aligned = align_points(est_a[:, 1:4], ref_a[:, 1:4])
    ref_xyz = ref_a[:, 1:4]

    fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27))
    fig.suptitle(title, fontsize=16)

    axes[0, 0].plot(ref_xyz[:, 0], ref_xyz[:, 1], label="MPS", linewidth=1.4)
    axes[0, 0].plot(est_aligned[:, 0], est_aligned[:, 1], label="ORB aligned", linewidth=1.0)
    axes[0, 0].set_title("XY trajectory")
    axes[0, 0].set_xlabel("x [m]")
    axes[0, 0].set_ylabel("y [m]")
    axes[0, 0].axis("equal")
    axes[0, 0].legend()

    t = est_a[:, 0] - est_a[0, 0]
    for idx, label in enumerate(["x", "y", "z"]):
        axes[0, 1].plot(t, ref_xyz[:, idx], label=f"MPS {label}", linewidth=1.0)
        axes[0, 1].plot(t, est_aligned[:, idx], "--", label=f"ORB {label}", linewidth=0.8)
    axes[0, 1].set_title("XYZ over time")
    axes[0, 1].set_xlabel("time [s]")
    axes[0, 1].set_ylabel("position [m]")
    axes[0, 1].legend(fontsize=7, ncols=2)

    err = np.linalg.norm(est_aligned - ref_xyz, axis=1)
    axes[1, 0].plot(t, err, linewidth=1.0)
    axes[1, 0].set_title("Aligned translation error")
    axes[1, 0].set_xlabel("time [s]")
    axes[1, 0].set_ylabel("error [m]")

    axes[1, 1].hist(err, bins=50)
    axes[1, 1].set_title("Translation error histogram")
    axes[1, 1].set_xlabel("error [m]")
    axes[1, 1].set_ylabel("count")

    fig.tight_layout()
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def clean_old_outputs(out: Path, pdf_name: str) -> None:
    keep = {pdf_name, "metrics.txt", "metrics.csv", "orb.tum", "mps_imu.tum", "mps_device.tum"}
    for path in out.iterdir():
        if path.name in keep:
            continue
        if path.suffix in {".pdf", ".zip", ".txt", ".csv"}:
            path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, type=Path, help="evaluation folder containing mps_imu.tum and orb.tum")
    parser.add_argument("--title", default=None)
    parser.add_argument("--pdf-name", default="report.pdf", help="output PDF filename inside --dir")
    parser.add_argument("--t-max-diff", type=float, default=0.02)
    parser.add_argument("--clean-old", action="store_true", help="remove old per-metric pdf/txt/zip files")
    args = parser.parse_args()

    out = args.dir
    ref = out / "mps_imu.tum"
    est = out / "orb.tum"
    if not ref.exists() or not est.exists():
        raise FileNotFoundError(f"Expected {ref} and {est}")
    pdf_path = out / args.pdf_name
    if args.clean_old:
        clean_old_outputs(out, args.pdf_name)

    metric_specs = [
        ("APE translation", "evo_ape", "trans_part", "m"),
        ("APE rotation", "evo_ape", "angle_deg", "deg"),
        ("APE full pose", "evo_ape", "full", "mixed"),
        ("RPE translation 1m", "evo_rpe", "trans_part", "m"),
        ("RPE rotation 1m", "evo_rpe", "angle_deg", "deg"),
    ]

    rows = []
    raw_blocks = []
    for name, cmd, relation, unit in metric_specs:
        text = run_metric(cmd, relation, ref, est, args.t_max_diff)
        stats = parse_stats(text)
        rows.append({"metric": name, "unit": unit, **stats})
        raw_blocks.append(f"### {name}\n{text.strip()}\n")

    (out / "metrics.txt").write_text("\n\n".join(raw_blocks) + "\n", encoding="utf-8")
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "unit", *STAT_KEYS])
        writer.writeheader()
        writer.writerows(rows)

    title = args.title or out.name
    with PdfPages(pdf_path) as pdf:
        plot_table_page(pdf, f"{title} metrics", rows)
        plot_trajectory_page(pdf, load_tum(ref), load_tum(est), f"{title} trajectory", args.t_max_diff)

    print(f"Wrote {pdf_path}")
    print(f"Wrote {out / 'metrics.txt'}")
    print(f"Wrote {out / 'metrics.csv'}")


if __name__ == "__main__":
    main()
