#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


def run(cmd: list[str], logfile: Path | None = None) -> str:
    print(" ".join(cmd))
    result = subprocess.run(cmd, text=True, capture_output=True, check=True)
    text = result.stdout
    if result.stderr:
        text += "\n[stderr]\n" + result.stderr
    if logfile is not None:
        logfile.write_text(text, encoding="utf-8")
    return text


def metric_commands(out: Path, ref: Path, est: Path, t_max_diff: float) -> list[tuple[str, list[str]]]:
    base_ape = [
        "evo_ape",
        "tum",
        str(ref),
        str(est),
        "--align",
        "--correct_scale",
        "--t_max_diff",
        str(t_max_diff),
        "--no_warnings",
    ]
    base_rpe = [
        "evo_rpe",
        "tum",
        str(ref),
        str(est),
        "--align",
        "--correct_scale",
        "--t_max_diff",
        str(t_max_diff),
        "--delta",
        "1",
        "--delta_unit",
        "m",
        "--no_warnings",
    ]
    return [
        (
            "ape_trans",
            base_ape
            + [
                "-r",
                "trans_part",
                "--save_results",
                str(out / "ape_trans.zip"),
                "--save_plot",
                str(out / "ape_trans.pdf"),
            ],
        ),
        (
            "ape_rot_deg",
            base_ape
            + [
                "-r",
                "angle_deg",
                "--save_results",
                str(out / "ape_rot_deg.zip"),
                "--save_plot",
                str(out / "ape_rot_deg.pdf"),
            ],
        ),
        (
            "ape_full",
            base_ape
            + [
                "-r",
                "full",
                "--save_results",
                str(out / "ape_full.zip"),
                "--save_plot",
                str(out / "ape_full.pdf"),
            ],
        ),
        (
            "rpe_trans_1m",
            base_rpe
            + [
                "-r",
                "trans_part",
                "--save_results",
                str(out / "rpe_trans_1m.zip"),
                "--save_plot",
                str(out / "rpe_trans_1m.pdf"),
            ],
        ),
        (
            "rpe_rot_deg_1m",
            base_rpe
            + [
                "-r",
                "angle_deg",
                "--save_results",
                str(out / "rpe_rot_deg_1m.zip"),
                "--save_plot",
                str(out / "rpe_rot_deg_1m.pdf"),
            ],
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, type=Path, help="evaluation folder containing mps_imu.tum and orb.tum")
    parser.add_argument("--t-max-diff", type=float, default=0.02)
    args = parser.parse_args()

    out = args.dir
    ref = out / "mps_imu.tum"
    est = out / "orb.tum"
    if not ref.exists() or not est.exists():
        raise FileNotFoundError(f"Expected {ref} and {est}")

    logs = []
    result_zips = []
    for name, cmd in metric_commands(out, ref, est, args.t_max_diff):
        log = out / f"{name}.txt"
        logs.append(log)
        result_zips.append(out / f"{name}.zip")
        run(cmd, log)

    run(
        [
            "evo_traj",
            "tum",
            str(ref),
            str(est),
            "--ref",
            str(ref),
            "--align",
            "--correct_scale",
            "--t_max_diff",
            str(args.t_max_diff),
            "--plot_mode",
            "xyz",
            "--save_plot",
            str(out / "traj_xyz.pdf"),
            "--no_warnings",
        ],
        out / "traj_xyz.txt",
    )
    run(
        [
            "evo_traj",
            "tum",
            str(ref),
            str(est),
            "--ref",
            str(ref),
            "--align",
            "--correct_scale",
            "--t_max_diff",
            str(args.t_max_diff),
            "--plot_mode",
            "xy",
            "--save_plot",
            str(out / "traj_xy.pdf"),
            "--no_warnings",
        ],
        out / "traj_xy.txt",
    )

    run(
        [
            "evo_res",
            *[str(p) for p in result_zips if p.exists()],
            "--use_filenames",
            "--save_table",
            str(out / "metrics_table.csv"),
            "--save_plot",
            str(out / "metrics_boxplot.pdf"),
            "--no_warnings",
        ],
        out / "metrics_table.txt",
    )

    summary = out / "report_files.txt"
    summary.write_text(
        "\n".join(
            [
                "Generated evo report files:",
                *(str(p) for p in sorted(out.glob("*.txt"))),
                *(str(p) for p in sorted(out.glob("*.pdf"))),
                *(str(p) for p in sorted(out.glob("*.zip"))),
                str(out / "metrics_table.csv"),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Report written under {out}")


if __name__ == "__main__":
    main()
