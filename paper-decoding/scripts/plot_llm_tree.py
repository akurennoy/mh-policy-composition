#!/usr/bin/env python3
"""Plot archived continuation-tree KLs in the manuscript's figure style."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image

from plot_finite_budget import (
    DOT, GRAY, INK, SIR_DASH, WEIGHT_COLORS, add_band, add_line,
    geometry_checks, pdf_checks, style, tidy,
)

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent.parent / "results/llm-tree/summary.json"
FIGSIZE = (5.5, 2.18)
BUDGETS = (1, 2, 3, 5, 9)
RESOLUTION = 1e-10
FIELDS = ("context", "weight", "M", "method", "kl", "lower", "upper",
          "display_kl", "display_lower", "display_upper", "below_resolution")


def build(output_dir):
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads(SOURCE.read_text())
    assert summary["complete"] and summary["questions"] == 50
    records, curves, bands, intervals = [], [], [], []
    color = WEIGHT_COLORS[0.5]
    with matplotlib.rc_context(style()):
        fig = plt.figure(figsize=FIGSIZE, dpi=100)
        for context, left, title in (("original", 0.55, "Original context"),
                                     ("midpoint", 3.30, "Midpoint context")):
            ax = fig.add_axes([left / FIGSIZE[0], 0.55 / FIGSIZE[1],
                               2.05 / FIGSIZE[0], 1.35 / FIGSIZE[1]])
            rows = sorted((row for row in summary["rows"]
                           if (row["top_k"], row["horizon"], row["weight"], row["context"])
                           == (8, 4, 0.5, context)), key=lambda row: row["M"])
            x = np.array([row["M"] for row in rows])
            np.testing.assert_array_equal(x, BUDGETS)
            for method, column in (("q", "baseline_kl"), ("sir", "sir_kl"), ("mh", "mh_kl")):
                mean = np.array([row[column] for row in rows])
                shown = np.maximum(mean, RESOLUTION)
                unresolved = mean < RESOLUTION
                key = f"{context}/{method}"
                if method == "q":
                    np.testing.assert_array_equal(mean, np.full(len(x), mean[0]))
                    add_line(ax, curves, key, x, shown, color=GRAY, linestyle=DOT,
                             marker="None", zorder=3)
                    add_line(ax, curves, key + "/initial", x[:1], shown[:1],
                             color=INK, marker="X", markersize=5.0, markeredgecolor="white",
                             markeredgewidth=0.5, linestyle="none", zorder=8)
                    lower = upper = shown_lower = shown_upper = [""] * len(x)
                else:
                    lower = np.array([row[column + "_lower"] for row in rows])
                    upper = np.array([row[column + "_upper"] for row in rows])
                    shown_lower = np.maximum(lower, RESOLUTION)
                    shown_upper = np.maximum(upper, RESOLUTION)
                    add_band(ax, bands, key, x, shown_lower, shown_upper,
                             facecolor=color if method == "mh" else "none",
                             edgecolor="none" if method == "mh" else color,
                             hatch=None if method == "mh" else "////",
                             alpha=0.12 if method == "mh" else 0.3,
                             linewidth=0, zorder=1)
                    add_line(ax, curves, key, x, shown, color=color,
                             linestyle="-" if method == "mh" else SIR_DASH,
                             marker="s", markerfacecolor=color if method == "mh" else "white",
                             markevery=np.flatnonzero(~unresolved & (x > 1)).tolist(),
                             zorder=6 if method == "mh" else 5)
                    if unresolved.any():
                        add_line(ax, curves, key + "/unresolved", x[unresolved], shown[unresolved],
                                 color=color, marker="v", linestyle="none",
                                 markerfacecolor=color if method == "mh" else "white", zorder=7)
                    intervals.extend((ax, budget, low, high, key)
                                     for budget, low, high in zip(x, shown_lower, shown_upper))
                for index, budget in enumerate(x):
                    records.append({
                        "context": context, "weight": 0.5, "M": int(budget), "method": method,
                        "kl": mean[index], "lower": lower[index], "upper": upper[index],
                        "display_kl": shown[index], "display_lower": shown_lower[index],
                        "display_upper": shown_upper[index], "below_resolution": bool(unresolved[index]),
                    })
            ax.set_yscale("log")
            ax.set(xlim=(0.65, 9.35), ylim=(4e-11, 1e-2), xlabel=r"Candidate budget $M$")
            ax.set_xticks(BUDGETS)
            ax.set_yticks([1e-2, 1e-4, 1e-6, 1e-8, 1e-10])
            if context == "original":
                ax.set_ylabel("KL to tree target (nats)", labelpad=3)
            tidy(ax)
            fig.text((left + 1.025) / FIGSIZE[0], 2.03 / FIGSIZE[1], title,
                     fontsize=8.2, ha="center", va="center")
        handles = [
            Line2D([], [], color=color, marker="s", label="MH"),
            Line2D([], [], color=color, marker="s", markerfacecolor="white",
                   linestyle=SIR_DASH, label="ordinary SIR"),
            Line2D([], [], color=GRAY, linestyle=DOT, marker="X", markersize=5.0,
                   markerfacecolor=INK, markeredgecolor="white", markeredgewidth=0.5,
                   label="local decoder"),
            Line2D([], [], color=color, marker="v", linestyle="none", label=r"below $10^{-10}$"),
        ]
        legend = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.015),
                            ncol=4, borderpad=0, columnspacing=1.4)
        checks = geometry_checks(fig, curves, bands, [legend])
        checks["no_panel_titles"] = False
        checks["axes_limits"] = [[list(ax.get_xlim()), list(ax.get_ylim())] for ax in fig.axes]
        checks["clipped_intervals"] = [key for ax, x, low, high, key in intervals
                                       if not all(ax.bbox.contains(*ax.transData.transform((x, y)))
                                                  for y in (low, high))]
        path = output_dir / "llm-tree-kl.pdf"
        fig.savefig(path, metadata={"Title": "Continuation-tree KL comparison", "CreationDate": None})
        fig.savefig(output_dir / "llm-tree-kl.png", dpi=300)
        plt.close(fig)
    with Image.open(output_dir / "llm-tree-kl.png") as image:
        image.convert("L").save(output_dir / "llm-tree-kl-gray.png")
    checks.update(pdf_checks(path))
    checks["input_sha256"] = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    checks["reporting_resolution"] = RESOLUTION
    with (output_dir / "llm-tree-kl-values.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)
    (output_dir / "llm-tree-kl-checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    if any(checks[key] for key in ("outside_page", "text_collisions", "clipped_observations",
                                   "clipped_markers", "clipped_intervals", "legend_curve_intersections",
                                   "legend_band_intersections", "annotation_curve_intersections")):
        raise RuntimeError(json.dumps(checks, indent=2))
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE.parent / "figures")
    build(parser.parse_args().output_dir)
