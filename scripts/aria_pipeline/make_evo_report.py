#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import html
import shutil
import subprocess
from pathlib import Path


def read_text(path: Path) -> str:
    if not path.exists():
        return f"[missing] {path}\n"
    return path.read_text(errors="ignore")


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def table_html(rows: list[dict[str, str]]) -> str:
    if not rows:
        return "<p>evo_summary.csv not found.</p>"
    headers = list(rows[0].keys())
    out = ["<table>", "<thead><tr>"]
    out.extend(f"<th>{html.escape(h)}</th>" for h in headers)
    out.append("</tr></thead><tbody>")
    for row in rows:
        out.append("<tr>")
        out.extend(f"<td>{html.escape(str(row.get(h, '')))}</td>" for h in headers)
        out.append("</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def image_sections(evo_dir: Path, names: list[str]) -> str:
    chunks = []
    for name in names:
        path = evo_dir / name
        if path.exists():
            chunks.append(
                f"<div class='plot'><h3>{html.escape(name)}</h3><img src='../evo/{html.escape(name)}' alt='{html.escape(name)}'></div>"
            )
    return "\n".join(chunks) if chunks else "<p>No matching plots found.</p>"


def maybe_make_pdf(html_path: Path, pdf_path: Path) -> str:
    try:
        from weasyprint import HTML  # type: ignore

        HTML(filename=str(html_path)).write_pdf(str(pdf_path))
        return f"Generated PDF with weasyprint: {pdf_path}"
    except Exception:
        pass

    wkhtmltopdf = shutil.which("wkhtmltopdf")
    if wkhtmltopdf:
        try:
            subprocess.run([wkhtmltopdf, str(html_path), str(pdf_path)], check=True)
            return f"Generated PDF with wkhtmltopdf: {pdf_path}"
        except subprocess.CalledProcessError as exc:
            return f"[WARN] wkhtmltopdf failed: {exc}"

    return "[WARN] No PDF backend found (weasyprint or wkhtmltopdf). HTML only."


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--repo-root", required=True, type=Path)
    ap.add_argument("--result-dir", required=True, type=Path)
    args = ap.parse_args()

    seq = args.seq
    result_dir = args.result_dir
    evo_dir = result_dir / "evo"
    openmavis_dir = result_dir / "openmavis"
    report_dir = result_dir / "report"
    report_dir.mkdir(parents=True, exist_ok=True)

    run_summary = read_text(openmavis_dir / "run_summary.txt")
    conversion_summary = read_text(evo_dir / "conversion_summary.txt")
    evo_summary_rows = read_csv_rows(evo_dir / "evo_summary.csv")

    traj_plots = [
        "trajectory_plot_f_xy.png", "trajectory_plot_f_xz.png", "trajectory_plot_f_yz.png", "trajectory_plot_f_xyz.png",
        "trajectory_plot_kf_xy.png", "trajectory_plot_kf_xz.png", "trajectory_plot_kf_yz.png", "trajectory_plot_kf_xyz.png",
    ]
    metric_plots = [
        "ape_translation_f_map.png", "ape_rotation_f_map.png", "rpe_translation_f_map.png", "rpe_rotation_f_map.png",
        "ape_translation_kf_map.png", "ape_rotation_kf_map.png", "rpe_translation_kf_map.png", "rpe_rotation_kf_map.png",
    ]
    evo_texts = sorted(
        p.name for p in evo_dir.glob("*.txt")
        if p.name not in {"conversion_summary.txt"}
    )

    html_body = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Aria {html.escape(seq)} evo report</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; line-height: 1.4; }}
    h1, h2, h3 {{ margin-top: 1.4em; }}
    pre {{ background: #f5f5f5; padding: 12px; overflow-x: auto; white-space: pre-wrap; }}
    table {{ border-collapse: collapse; width: 100%; }}
    th, td {{ border: 1px solid #ccc; padding: 6px 8px; font-size: 14px; }}
    th {{ background: #eee; }}
    img {{ max-width: 100%; border: 1px solid #ddd; margin: 8px 0; }}
    .plot {{ margin-bottom: 24px; }}
  </style>
</head>
<body>
  <h1>Aria evo report: {html.escape(seq)}</h1>

  <h2>OpenMAVIS summary</h2>
  <pre>{html.escape(run_summary)}</pre>

  <h2>Conversion summary</h2>
  <pre>{html.escape(conversion_summary)}</pre>

  <h2>evo summary</h2>
  {table_html(evo_summary_rows)}

  <h2>Trajectory comparison plots</h2>
  {image_sections(evo_dir, traj_plots)}

  <h2>APE / RPE plots</h2>
  {image_sections(evo_dir, metric_plots)}

  <h2>Raw evo outputs</h2>
  {"".join(f"<details><summary>{html.escape(name)}</summary><pre>{html.escape(read_text(evo_dir / name))}</pre></details>" for name in evo_texts)}
</body>
</html>
"""

    html_path = report_dir / f"aria_{seq}_evo_report.html"
    pdf_path = report_dir / f"aria_{seq}_evo_report.pdf"
    html_path.write_text(html_body, encoding="utf-8")
    print(f"Wrote {html_path}")
    print(maybe_make_pdf(html_path, pdf_path))


if __name__ == "__main__":
    main()
