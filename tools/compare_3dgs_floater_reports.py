#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path


def flatten_report(path: Path):
    obj = json.loads(path.read_text())
    nearest = obj.get("nearest_initial_point_distance", {}) or {}
    nearest_stats = nearest.get("stats", {}) if isinstance(nearest, dict) else {}
    return {
        "report_path": str(path),
        "exp_name": path.parent.name,
        "gaussian_count": obj.get("gaussian_count"),
        "low_opacity_count": obj.get("low_opacity_count"),
        "low_opacity_ratio": obj.get("low_opacity_ratio"),
        "large_scale_count": obj.get("large_scale_count"),
        "large_scale_ratio": obj.get("large_scale_ratio"),
        "opacity_median": (obj.get("opacity_sigmoid_stats") or {}).get("median"),
        "scale_median": (obj.get("scale_max_axis_stats") or {}).get("median"),
        "nearest_orb_median": nearest_stats.get("median"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reports", nargs="+", type=Path)
    ap.add_argument("--csv-out", required=True, type=Path)
    ap.add_argument("--md-out", required=True, type=Path)
    args = ap.parse_args()

    rows = [flatten_report(p) for p in args.reports]
    args.csv_out.parent.mkdir(parents=True, exist_ok=True)
    with args.csv_out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    headers = list(rows[0].keys())
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
      lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    args.md_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"csv: {args.csv_out}")
    print(f"md : {args.md_out}")


if __name__ == "__main__":
    main()
