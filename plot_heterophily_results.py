"""Generate an SVG plot comparing depth vs accuracy from heterophily summaries."""

import argparse
import csv
import os
from typing import Dict, List

COLORS = {
    "Test@Full": "#1f77b4",
    "Test@Resampled": "#ff7f0e",
}


def read_summary(path: str) -> Dict[str, List[float]]:
    depths: List[int] = []
    full_mean: List[float] = []
    full_std: List[float] = []
    rs_mean: List[float] = []
    rs_std: List[float] = []
    with open(path, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            depths.append(int(row["layers"]))
            full_mean.append(float(row["test_full_mean"]))
            full_std.append(float(row["test_full_std"]))
            rs_mean.append(float(row["test_resampled_mean"]))
            rs_std.append(float(row["test_resampled_std"]))
    return {
        "depths": depths,
        "full_mean": full_mean,
        "full_std": full_std,
        "rs_mean": rs_mean,
        "rs_std": rs_std,
    }


def format_points(depths: List[int], values: List[float], x0: float, y0: float, width: float, height: float) -> List[tuple]:
    if len(depths) == 1:
        xs = [x0 + width / 2.0]
    else:
        step = width / float(len(depths) - 1)
        xs = [x0 + idx * step for idx in range(len(depths))]
    ys = [y0 - v * height for v in values]
    return list(zip(xs, ys))


def polyline(points: List[tuple]) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in points)


def error_bars(points: List[tuple], stds: List[float], height: float) -> List[str]:
    elements = []
    for (x, y), std in zip(points, stds):
        offset = std * height
        top = y - offset
        bot = y + offset
        elements.append(
            f'<line x1="{x:.2f}" y1="{top:.2f}" x2="{x:.2f}" y2="{bot:.2f}" stroke="#555" stroke-width="1" />'
        )
        elements.append(
            f'<line x1="{x-4:.2f}" y1="{top:.2f}" x2="{x+4:.2f}" y2="{top:.2f}" stroke="#555" stroke-width="1" />'
        )
        elements.append(
            f'<line x1="{x-4:.2f}" y1="{bot:.2f}" x2="{x+4:.2f}" y2="{bot:.2f}" stroke="#555" stroke-width="1" />'
        )
    return elements


def main() -> None:
    parser = argparse.ArgumentParser(description="Create SVG plot from heterophily results")
    parser.add_argument("--summary-root", default="heterophily_results")
    parser.add_argument("--output", default="heterophily_results/depth_vs_accuracy.svg")
    args = parser.parse_args()

    summaries = {}
    for subdir in sorted(os.listdir(args.summary_root)):
        summary_path = os.path.join(args.summary_root, subdir, f"summary_{subdir}.csv")
        if os.path.exists(summary_path):
            summaries[subdir.capitalize()] = read_summary(summary_path)

    if not summaries:
        raise FileNotFoundError("No summary files found. Run compare_heterophily.py first.")

    panel_width = 400
    panel_height = 280
    margin = 50
    padding = 40

    num = len(summaries)
    width = num * (panel_width + padding) + padding
    height = panel_height + 2 * padding

    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:Arial,Helvetica,sans-serif;font-size:14px;}</style>'
    ]

    for idx, (dataset, stats) in enumerate(summaries.items()):
        offset_x = padding + idx * (panel_width + padding)
        offset_y = padding
        x0 = offset_x + margin
        y0 = offset_y + panel_height - margin
        plot_width = panel_width - 2 * margin
        plot_height = panel_height - 2 * margin

        svg_parts.append(f'<g transform="translate({offset_x},{offset_y})">')
        svg_parts.append(f'<rect x="0" y="0" width="{panel_width}" height="{panel_height}" fill="none" stroke="#ccc" />')
        svg_parts.append(f'<text x="{margin}" y="20">{dataset}</text>')
        # axes
        svg_parts.append(f'<line x1="{margin}" y1="{panel_height - margin}" x2="{panel_width - margin}" y2="{panel_height - margin}" stroke="#000" stroke-width="2" />')
        svg_parts.append(f'<line x1="{margin}" y1="{margin}" x2="{margin}" y2="{panel_height - margin}" stroke="#000" stroke-width="2" />')

        depths = stats["depths"]
        for i, depth in enumerate(depths):
            if len(depths) == 1:
                x = margin + plot_width / 2.0
            else:
                x = margin + i * (plot_width / float(len(depths) - 1))
            svg_parts.append(f'<line x1="{x:.2f}" y1="{panel_height - margin}" x2="{x:.2f}" y2="{panel_height - margin + 6}" stroke="#000" stroke-width="1" />')
            svg_parts.append(f'<text x="{x-10:.2f}" y="{panel_height - margin + 24}" >{depth}</text>')

        for frac in [0.2, 0.4, 0.6, 0.8, 1.0]:
            y = panel_height - margin - frac * plot_height
            svg_parts.append(f'<line x1="{margin - 6}" y1="{y:.2f}" x2="{margin}" y2="{y:.2f}" stroke="#000" stroke-width="1" />')
            svg_parts.append(f'<text x="{margin - 38}" y="{y + 5:.2f}">{frac:.1f}</text>')
            svg_parts.append(f'<line x1="{margin}" y1="{y:.2f}" x2="{panel_width - margin}" y2="{y:.2f}" stroke="#e0e0e0" stroke-width="1" />')

        full_points = format_points(depths, stats["full_mean"], x0, y0, plot_width, plot_height)
        rs_points = format_points(depths, stats["rs_mean"], x0, y0, plot_width, plot_height)

        svg_parts.extend(error_bars(full_points, stats["full_std"], plot_height))
        svg_parts.extend(error_bars(rs_points, stats["rs_std"], plot_height))

        full_poly = polyline(full_points)
        rs_poly = polyline(rs_points)
        svg_parts.append(f'<polyline points="{full_poly}" fill="none" stroke="{COLORS["Test@Full"]}" stroke-width="3" />')
        svg_parts.append(f'<polyline points="{rs_poly}" fill="none" stroke="{COLORS["Test@Resampled"]}" stroke-width="3" />')
        for x, y in full_points:
            svg_parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4" fill="{COLORS["Test@Full"]}" />')
        for x, y in rs_points:
            svg_parts.append(f'<rect x="{x-4:.2f}" y="{y-4:.2f}" width="8" height="8" fill="{COLORS["Test@Resampled"]}" />')

        legend_y = margin - 10
        legend_x = margin + 10
        for label, color in COLORS.items():
            svg_parts.append(f'<rect x="{legend_x}" y="{legend_y}" width="14" height="14" fill="{color}" />')
            svg_parts.append(f'<text x="{legend_x + 20}" y="{legend_y + 12}">{label}</text>')
            legend_y += 20

        svg_parts.append(f'<text x="{(panel_width - margin) / 2:.2f}" y="{panel_height - 10}" text-anchor="middle">Layers</text>')
        svg_parts.append(f'<text x="10" y="{panel_height / 2:.2f}" transform="rotate(-90 10,{panel_height / 2:.2f})" text-anchor="middle">Accuracy</text>')
        svg_parts.append('</g>')

    svg_parts.append('</svg>')
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fh:
        fh.write("\n".join(svg_parts))
    print(f"Saved plot to {args.output}")


if __name__ == "__main__":
    main()
