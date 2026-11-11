#!/usr/bin/env python3
"""Plot exact TV error against the candidate budget in the module family."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea
from matplotlib.transforms import ScaledTranslation
import numpy as np
from PIL import Image

from plot_finite_budget import (
    DOT, GRAY, GUIDE, INK, MARKER_STYLE, SIR_DASH, add_line, geometry_checks,
    pdf_checks, style, tidy,
)

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "rebuttal-revision-2026-11-07" / "results" / "exact-length-check.json"
SPREADS = HERE.parent.parent / "results" / "rebuttal" / "spread-regimes.json"
NAME = "rebuttal-length-budget"
WIDTH, LEFT, RIGHT, GAP = 5.5, 0.52, 0.09, 0.15
BOTTOM, TOP, SUMMARY_AXIS = 0.40, 0.38, 0.50
# "summary" draws four error curves and the minimum budgets of all 15 settings;
# "panels" draws six error curves. Each entry gives the settings, the figure
# height, the gap between rows and the panels that carry the budget label.
DESIGN = "panels"
DESIGNS = {
    "panels": (((32, 0.5), (32, 1.0), (32, 1.5), (512, 0.5), (512, 1.0), (512, 1.5)),
               3.1, 0.45, (4,)),
    "summary": (((32, 0.5), (32, 1.0), (512, 0.5), (512, 1.0)), 3.25, 0.60, (1, 3)),
}
BUDGETS = (1, 2, 3, 5, 9, 17, 33, 65, 129, 257, 513, 1025)
TOLERANCE, FLOOR = 0.01, 1e-5
METHODS = (("mh", INK, "-", INK), ("sir", GRAY, SIR_DASH, "white"))
FIELDS = ("panel", "sigma", "response_length", "delta", "method", "M", "tv", "plotted")
FAILURES = ("outside_page", "text_collisions", "legend_curve_intersections",
            "clipped_observations", "clipped_markers", "annotation_curve_intersections")


def spread(length, delta):
    """Proposal standard deviation of log rho for length T = 2N and disagreement delta."""
    b = 1 / math.cosh(delta)
    a = b / (1 + b)
    return abs(math.log(b)) * math.sqrt(length / 2 * a * (1 - a))


def setting_rows(rows, length, delta):
    data = sorted((row for row in rows
                   if (row["response_length"], row["delta"]) == (length, delta)),
                  key=lambda row: row["M"])
    assert tuple(row["M"] for row in data) == BUDGETS
    return data


def floor_crossing(x, y, index):
    """Budget at which the segment into the first value below the floor leaves the panel."""
    step = math.log(y[index - 1] / FLOOR) / math.log(y[index - 1] / y[index])
    return x[index - 1] * (x[index] / x[index - 1]) ** step


def curve_panel(ax, rows, length, delta, curves, records):
    data = setting_rows(rows, length, delta)
    x = np.array(BUDGETS, dtype=float)
    exits = {}
    # SIR is drawn above MH so that both stay visible where the curves coincide.
    for order, (method, color, dash, face) in enumerate(METHODS):
        y = np.array([row[method + "_tv"] for row in data])
        shown = y >= FLOOR
        assert shown[0] and (np.diff(shown.astype(int)) <= 0).all()
        add_line(ax, curves, f"T{length}/delta{delta:g}/{method}", x, y, plot_mask=shown,
                 color=color, linestyle=dash, marker="o", markerfacecolor=face,
                 markeredgecolor=color, zorder=4 + order)
        if not shown.all():
            first = int(np.flatnonzero(~shown)[0])
            exits[method] = floor_crossing(x, y, first)
            ax.plot([x[first - 1], exits[method]], [y[first - 1], FLOOR], color=color,
                    linestyle=dash, solid_capstyle="butt", zorder=3.5 + order)
        records.extend(dict(zip(FIELDS, ("curve", spread(length, delta), length, delta, method,
                                         budget, value, bool(keep))))
                       for budget, value, keep in zip(BUDGETS, y, shown))
    ax.axhline(TOLERANCE, color=GUIDE, linestyle=DOT, linewidth=0.8, zorder=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.85, 1400)
    ax.set_ylim(FLOOR, 2)
    ax.set_xticks([1, 10, 100, 1000], labels=["1", "10", "100", "1000"])
    ax.set_yticks([1, 1e-2, 1e-4])
    tidy(ax)
    return exits


def minimum_budgets(rows, spreads):
    """Archived minimum budgets, checked against the error curves of the same settings."""
    grid = sorted(spreads["grid"], key=lambda row: row["log_weight_sd"])
    assert len(grid) == 15 and TOLERANCE in spreads["tv_tolerances"]
    limit = spreads["all_integer_budgets"][1]
    for row in grid:
        length, delta = row["response_length"], row["delta"]
        assert math.isclose(row["log_weight_sd"], spread(length, delta), rel_tol=1e-12)
        data = setting_rows(rows, length, delta)
        for method in ("mh", "sir"):
            minimum = row["minimum_budgets"][f"{TOLERANCE:g}"][method]
            for budget, entry in zip(BUDGETS, data):
                if budget <= limit:
                    assert (entry[method + "_tv"] <= TOLERANCE) == (minimum is not None
                                                                   and budget >= minimum)
    return grid, limit


def summary_panel(ax, rows, spreads, curves, records):
    grid, limit = minimum_budgets(rows, spreads)
    key = f"{TOLERANCE:g}"
    reached = [row for row in grid if row["minimum_budgets"][key]["mh"] is not None]
    missed = grid[len(reached):]
    assert all(row["minimum_budgets"][key]["sir"] is not None for row in reached)
    assert all(row["minimum_budgets"][key][method] is None
               for row in missed for method in ("mh", "sir"))
    x = np.array([row["log_weight_sd"] for row in reached])
    for order, (method, color, dash, face) in enumerate(METHODS):
        y = np.array([row["minimum_budgets"][key][method] for row in reached], dtype=float)
        add_line(ax, curves, f"minimum-budget/{method}", x, y, color=color, linestyle=dash,
                 marker="o", markerfacecolor=face, markeredgecolor=color, zorder=4 + order)
    for row in grid:
        for method in ("mh", "sir"):
            minimum = row["minimum_budgets"][key][method]
            records.append(dict(zip(FIELDS, (
                "summary", row["log_weight_sd"], row["response_length"], row["delta"], method,
                "" if minimum is None else minimum, "", minimum is not None))))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.045, 9)
    ax.set_ylim(1, 200)
    ax.set_xticks([0.1, 0.3, 1, 3], labels=["0.1", "0.3", "1", "3"])
    ax.set_yticks([1, 10, 100], labels=["1", "10", "100"])
    tidy(ax)
    ax.text(1.5, 14, f"not reached within\n{limit} candidates", ha="left", va="center",
            fontsize=7.8, color=GRAY, linespacing=1.1)
    lengths = sorted({row["response_length"] for row in grid})
    ax.set_title(f"All {len(grid)} settings ($T={lengths[0]}$ to ${lengths[-1]}$)",
                 fontsize=8.2, pad=4)
    ax.set_xlabel(r"Spread $\sigma$ of $\log\rho$", labelpad=3)
    ax.set_ylabel(f"Minimum $M$\nfor TV $\\leq {TOLERANCE:g}$", labelpad=3, linespacing=1.15)
    return {"largest_budget_searched": limit,
            "settings_reaching_tolerance": len(reached),
            "settings_not_reaching_tolerance": [row["log_weight_sd"] for row in missed]}


def add_header(ax, length, delta, order):
    sigma = rf"$\sigma={spread(length, delta):.2f}$"
    setting = rf"$T={length}$, $\delta={delta:g}$"
    lead, rest = (sigma, setting) if order == "sigma" else (setting, sigma)
    # The ordering quantity leads in ink; the parenthesis is grey so six headers stay quiet.
    parts = [TextArea(text, textprops={"fontsize": 8.2, "color": color})
             for text, color in ((lead, INK), (f"({rest})", GRAY))]
    box = AnchoredOffsetbox(loc="lower center", child=HPacker(children=parts, align="baseline", pad=0, sep=4),
                            pad=0, borderpad=0, frameon=False, bbox_to_anchor=(0.5, 1.0),
                            bbox_transform=ax.transAxes + ScaledTranslation(0, 4 / 72, ax.figure.dpi_scale_trans))
    ax.add_artist(box)


def build(source=SOURCE, output_dir=HERE.parent / "figures", design=DESIGN, order="sigma",
          spreads=SPREADS):
    source, output_dir = Path(source).resolve(), Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = json.loads(source.read_text())["rows"]
    inputs = [source] + ([Path(spreads).resolve()] if design == "summary" else [])
    settings, height, row_gap, labelled = DESIGNS[design]
    if order == "sigma":
        settings = sorted(settings, key=lambda setting: spread(*setting))
    width, figsize = WIDTH, (WIDTH, height)
    panel_width = (width - LEFT - RIGHT - 2 * GAP) / 3
    panel_height = (height - BOTTOM - row_gap - TOP) / 2
    curves, records, exits = [], [], {}
    with matplotlib.rc_context(style() | MARKER_STYLE):
        fig = plt.figure(figsize=figsize, dpi=100)
        axes = []
        for index, (length, delta) in enumerate(settings):
            row, column = divmod(index, 3)
            ax = fig.add_axes([(LEFT + column * (panel_width + GAP)) / width,
                               (BOTTOM + (1 - row) * (panel_height + row_gap)) / height,
                               panel_width / width, panel_height / height])
            exits[f"T{length}/delta{delta:g}"] = curve_panel(ax, rows, length, delta, curves, records)
            add_header(ax, length, delta, order)
            if column:
                ax.tick_params(labelleft=False)
            else:
                ax.set_ylabel("TV error", labelpad=3)
            if index in labelled:
                ax.set_xlabel(r"Candidate budget $M$", labelpad=3)
            axes.append(ax)
        axes[0].text(1150, 1.25 * TOLERANCE, f"tolerance {TOLERANCE:g}", ha="right", va="bottom",
                     fontsize=7.8, color=GRAY)
        summary = None
        if design == "summary":
            left = LEFT + panel_width + GAP + SUMMARY_AXIS
            ax = fig.add_axes([left / width, BOTTOM / height, (width - RIGHT - left) / width,
                               panel_height / height])
            summary = summary_panel(ax, rows, json.loads(inputs[1].read_text()), curves, records)
            axes.append(ax)
        handles = [Line2D([], [], color=INK, marker="o", label="MH"),
                   Line2D([], [], color=GRAY, linestyle=SIR_DASH, marker="o",
                          markerfacecolor="white", label="ordinary SIR")]
        legend = fig.legend(handles=handles, loc="upper center", ncol=2, borderpad=0,
                            bbox_to_anchor=(0.5, 1 - 0.03 / height), borderaxespad=0,
                            handlelength=1.8, columnspacing=1.4)
        checks = geometry_checks(fig, curves, [], [legend])
        del checks["no_panel_titles"]
        checks["figure_inches"] = list(figsize)
        checks["axes_inches"] = [[bound * scale for bound, scale
                                  in zip(ax.get_position().bounds, figsize * 2)] for ax in axes]
        path = output_dir / f"{NAME}.pdf"
        fig.savefig(path, metadata={"Title": "Exact length-disagreement budget comparison",
                                    "CreationDate": None})
        fig.savefig(path.with_suffix(".png"), dpi=300)
        plt.close(fig)
    with Image.open(path.with_suffix(".png")) as image:
        image.convert("L").save(output_dir / f"{NAME}-gray.png")
    checks.update(pdf_checks(path))
    checks["input_sha256"] = {item.name: hashlib.sha256(item.read_bytes()).hexdigest()
                              for item in inputs}
    checks["design"], checks["panel_order"] = design, order
    checks["panels"] = [{"response_length": length, "delta": delta, "sigma": spread(length, delta)}
                        for length, delta in settings]
    checks["tolerance"], checks["display_floor"] = TOLERANCE, FLOOR
    checks["floor_crossing_budgets"] = exits
    checks["values_below_floor"] = sum(record["panel"] == "curve" and not record["plotted"]
                                       for record in records)
    checks["summary"] = summary
    with (output_dir / f"{NAME}-values.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    (output_dir / f"{NAME}-checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    if any(checks[key] for key in FAILURES):
        raise RuntimeError(json.dumps({key: checks[key] for key in FAILURES}, indent=2))
    print(path)
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--spreads", type=Path, default=SPREADS)
    parser.add_argument("--output-dir", type=Path, default=HERE.parent / "figures")
    parser.add_argument("--design", choices=tuple(DESIGNS), default=DESIGN)
    parser.add_argument("--order", choices=("sigma", "grid"), default="sigma")
    args = parser.parse_args()
    build(args.source, args.output_dir, args.design, args.order, args.spreads)
