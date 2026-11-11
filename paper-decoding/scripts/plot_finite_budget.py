#!/usr/bin/env python3
"""Build the compact three-panel figure from the current frozen manuscript inputs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.path import Path as MplPath
from matplotlib.text import Text
from matplotlib.ticker import NullLocator
from matplotlib.transforms import Bbox
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE.parent / "figures" / "data"
FIGSIZE = (5.5, 2.18)
POSITIONS = ((0.55, 2.05), (3.30, 2.05))
BOTTOM, HEIGHT = 0.31, 0.655
# Kept out of style(), which appendix tree and GSM8K figures also import.
MARKER_STYLE = {"lines.markersize": 2.6, "lines.markeredgewidth": 0.6}
CONFIGS = ("base", "peaky", "flat", "short", "long")
COLORS = dict(zip(CONFIGS, ("#2a6cc0", "#d9622b", "#16996b", "#873a82", "#924413")))
MARKERS = dict(zip(CONFIGS, ("o", "s", "^", "D", "v")))
# Triangles cover less area than other markers at the same nominal size.
SIZES = {c: MARKER_STYLE["lines.markersize"] * (1.25 if m in "^v" else 1.0) for c, m in MARKERS.items()}
CONFIG_LABELS = (r"base ($\alpha=0.5$)", r"peaky ($\alpha=0.2$)",
                 r"flat ($\alpha=1$)", r"short ($T=3$)", r"long ($T=10$)")
INK, GRAY, GUIDE = "#1A1A1A", "#4D4D4D", "#8C8C8C"
M_SHADES = {2: "#6E6E6E", 3: INK}
Q_GRAY = "#ABABAB"
WEIGHT_COLORS = {0.25: "#059488", 0.5: "#724aab", 0.75: "#dd6f23"}
SIR_DASH = (0, (3.0, 1.5))
DOT = (0, (1.2, 1.2))
NS = (0, 1, 2, 3, 5, 8, 12, 20, 32, 50)
CANDIDATE_BUDGETS = tuple(n + 1 for n in NS)
INPUTS = ("theorem1_kl_vs_M_mean.csv", "theorem2_kl_vs_delta_high_precision.csv",
          "gsm8k_completed_certificate.csv", "gsm8k_completed_summary.json", "nearby-model.json")


def read_csv(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def run(*args):
    return subprocess.run(args, check=True, text=True, capture_output=True).stdout


def source_hashes(data_dir):
    return {name: hashlib.sha256((data_dir / name).read_bytes()).hexdigest() for name in INPUTS}


def text_font():
    for family in ("Times New Roman", "Times", "Nimbus Roman", "Nimbus Roman No9 L"):
        try:
            font_manager.findfont(family, fallback_to_default=False)
            return family
        except ValueError:
            continue
    raise RuntimeError("A Times-family font is required; no sans-serif substitution is allowed.")


def style():
    return {
        "font.family": "serif", "font.serif": [text_font()],
        "mathtext.fontset": "cm", "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.size": 8, "axes.labelsize": 8.2, "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8, "legend.fontsize": 7.8,
        "axes.labelcolor": INK, "text.color": INK,
        "lines.linewidth": 1.0, "lines.markersize": 3.3,
        "lines.markeredgewidth": 0.7, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.minor.visible": False, "ytick.minor.visible": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False, "legend.handlelength": 1.6,
        "legend.labelspacing": 0.12, "legend.handletextpad": 0.4,
        "legend.columnspacing": 1.0, "legend.borderaxespad": 0.0,
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "hatch.linewidth": 0.4, "path.simplify": False,
    }


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRAY)
    ax.tick_params(colors=GRAY, labelcolor=INK, pad=2)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(axis="y", color="#E3E6E9", linewidth=0.4, zorder=0)
    ax.set_axisbelow(True)


def add_line(ax, records, key, x, y, plot_mask=None, **kwargs):
    x, y = np.asarray(x), np.asarray(y)
    if plot_mask is None:
        plot_mask = np.ones(len(x), dtype=bool)
    line, = ax.plot(x[plot_mask], y[plot_mask], **kwargs)
    np.testing.assert_array_equal(line.get_xdata(), x[plot_mask])
    np.testing.assert_array_equal(line.get_ydata(), y[plot_mask])
    records.append({"key": key, "x": x.tolist(), "y": y.tolist(),
                    "plotted_indices": np.flatnonzero(plot_mask).tolist(), "line": line})
    return line


def add_band(ax, records, key, x, lower, upper, **kwargs):
    x, lower, upper = np.asarray(x), np.asarray(lower), np.asarray(upper)
    band = ax.fill_between(x, lower, upper, **kwargs)
    expected = np.vstack((
        [x[0], upper[0]], np.column_stack((x, lower)), [x[-1], upper[-1]],
        np.column_stack((x[::-1], upper[::-1])), [x[0], upper[0]],
    ))
    assert len(band.get_paths()) == 1
    np.testing.assert_array_equal(band.get_paths()[0].vertices, expected)
    records.append({"key": key, "x": x.tolist(), "lower": lower.tolist(),
                    "upper": upper.tolist(), "band": band})
    return band


def budget_panel(ax, rows, curves):
    for config in CONFIGS:
        selected = [row for row in rows if row["config"] == config]
        updates = np.array([int(row["M"]) - 1 for row in selected])
        budgets = updates + 1
        np.testing.assert_array_equal(updates, NS)
        np.testing.assert_array_equal(budgets, CANDIDATE_BUDGETS)
        assert all(int(row["n"]) == int(row["M"]) - 1
                   for row in selected)
        for method, column, dash in (("sir", "kl_sir", SIR_DASH),
                                     ("mh", "kl_mh_stable", "-")):
            values = np.array([float(row[column]) for row in selected])
            assert (values > 0).all()
            add_line(ax, curves, f"budget/{config}/{method}", budgets, values,
                     plot_mask=values > 1e-12,
                     color=COLORS[config], linestyle=dash, marker=MARKERS[config],
                     markersize=SIZES[config],
                     markerfacecolor=COLORS[config] if method == "mh" else "white",
                     markeredgecolor=COLORS[config], zorder=4 if method == "mh" else 3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.75, 64)
    ax.set_ylim(8e-13, 4)
    ax.set_xticks(CANDIDATE_BUDGETS)
    ax.set_xticklabels([str(m) if n not in (12, 32) else ""
                        for n, m in zip(NS, CANDIDATE_BUDGETS)])
    ax.set_yticks([1, 1e-3, 1e-6, 1e-9, 1e-12])
    ax.set_xlabel(r"Candidate budget $M$", labelpad=3)
    ax.set_ylabel("KL to target (nats)", labelpad=3)
    tidy(ax)
    handles = [Line2D([], [], color=GRAY, marker="o", label="MH"),
               Line2D([], [], color=GRAY, marker="o", markerfacecolor="white",
                      linestyle=SIR_DASH, label="ordinary SIR")]
    return ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.03, 0.0),
                     borderpad=0, frameon=False, handlelength=1.8)


def nearby_panel(ax, rows, curves):
    x = np.array([float(row["delta"]) for row in rows])
    assert len(x) == 12 and min(x) == 0.01 and max(x) == 1
    series = (
        ("kl_q", Q_GRAY, "-", "o", Q_GRAY, None),
        ("kl_sir_M2", M_SHADES[2], SIR_DASH, "s", "white", slice(0, None, 2)),
        ("kl_sir_M3", M_SHADES[3], SIR_DASH, "D", "white", slice(1, None, 2)),
        ("kl_mh_M2", M_SHADES[2], "-", "s", M_SHADES[2], None),
        ("kl_mh_M3", M_SHADES[3], "-", "D", M_SHADES[3], None),
    )
    for column, color, dash, marker, face, every in series:
        add_line(ax, curves, f"nearby/{column}", x,
                 [float(row[column]) for row in rows], color=color, linestyle=dash,
                 marker=marker, markeredgecolor=color, markerfacecolor=face,
                 markevery=every, zorder=3)
    # Each guide sits two decades below the curve whose small-delta order it shows.
    gx = np.array([0.012, 0.03])
    for slope, column in ((4, "kl_sir_M3"), (8, "kl_mh_M2"), (12, "kl_mh_M3")):
        anchor = float(rows[-1][column]) / 100
        gy = anchor * (gx / x[-1]) ** slope
        ax.plot(gx, gy, color=GUIDE, linestyle=DOT, linewidth=0.8, zorder=1)
        ax.text(gx[-1] * 1.12, gy[-1], rf"$\delta^{{{slope}}}$", fontsize=7.8,
                color=INK, ha="left", va="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.008, 1.5)
    ax.set_ylim(1e-32, 9e-2)
    ax.set_xticks([0.01, 0.1, 1])
    ax.set_yticks([1e-2, 1e-8, 1e-14, 1e-20, 1e-26, 1e-32])
    ax.set_xlabel(r"Perturbation size $\delta$", labelpad=3)
    ax.set_ylabel("KL to target (nats)", labelpad=2)
    tidy(ax)
    sir = tuple(Line2D([], [], color=M_SHADES[m], linestyle=SIR_DASH, marker=shape,
                       markerfacecolor="white") for m, shape in ((2, "s"), (3, "D")))
    handles = [Line2D([], [], color=Q_GRAY, marker="o"), sir,
               Line2D([], [], color=M_SHADES[2], marker="s"),
               Line2D([], [], color=M_SHADES[3], marker="D")]
    labels = [r"$q_\delta$ ($M=1$)", r"SIR, $M=2,3$", r"MH, $M=2$", r"MH, $M=3$"]
    return ax.legend(handles, labels, loc="lower right", bbox_to_anchor=(0.99, 0.04),
                     borderpad=0, frameon=False, handlelength=2.2,
                     handletextpad=0.4, labelspacing=0.12,
                     handler_map={tuple: HandlerTuple(ndivide=None, pad=0.2)})


def gsm8k_panel(ax, rows, summary, curves):
    assert summary["complete"] and not summary["objective_estimates_included"]
    styles = tuple((weight, WEIGHT_COLORS[weight], marker)
                   for weight, marker in ((0.25, "o"), (0.5, "s"), (0.75, "^")))
    handles = []
    for weight, color, marker in styles:
        selected = [row for row in rows if float(row["weight"]) == weight]
        certificate = next(result["certificate"] for result in summary["results"]
                           if result["weight"] == weight)
        assert certificate["groups"] == 10552 and certificate["prompts"] == 1319
        n = np.array([int(row["n"]) for row in selected])
        np.testing.assert_array_equal(n, np.arange(17))
        for row, saved in zip(selected, certificate["rows"]):
            assert all(float(row[key]) == saved[key] for key in saved)
        for field, dash in (("mean", "-"), ("lower", DOT)):
            add_line(ax, curves, f"gsm8k/w{weight:g}/{field}", n,
                     [float(row[field]) for row in selected], color=color,
                     linestyle=dash, marker=marker if field == "mean" else "None",
                     markevery=[0, 4, 8, 12, 16], markersize=2.8,
                     markerfacecolor=color, markeredgecolor=color,
                     linewidth=0.95, zorder=4 if field == "mean" else 3)
    ax.set_xlim(-0.7, 20.3)
    ax.set_ylim(-0.08, 2.02)
    ax.set_xticks([0, 4, 8, 12, 16])
    ax.set_yticks([0, 0.5, 1, 1.5, 2])
    ax.set_xlabel(r"MH updates $n$ ($M=n+1$)", labelpad=3)
    ax.set_ylabel("Certificate (nats)", labelpad=3)
    tidy(ax)
    for weight, _, _ in styles:
        endpoint = next(float(row["mean"]) for row in rows
                        if float(row["weight"]) == weight and int(row["n"]) == 16)
        ax.text(17.1, endpoint, f"{weight:g}", fontsize=7.8, va="center")
    ax.text(17.1, 2.0, r"$w_1$", fontsize=7.8, va="center")
    handles = [Line2D([], [], color=GRAY, label=r"mean $G_M$"),
               Line2D([], [], color=GRAY, linestyle=DOT, label="95% lower bound")]
    return ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(0.99, 0.035),
                     borderpad=0, frameon=False, handlelength=1.6, labelspacing=0.16)


def intersects(a, b, tolerance=0.1):
    return (min(a.x1, b.x1) - max(a.x0, b.x0) > tolerance
            and min(a.y1, b.y1) - max(a.y0, b.y0) > tolerance)


def geometry_checks(fig, curves, bands, legends):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [(text, text.get_window_extent(renderer)) for text in fig.findobj(Text)
             if text.get_visible() and text.get_text().strip()]
    boxes = [(text, box) for text, box in boxes if box.width and box.height]
    outside = [text.get_text() for text, box in boxes
               if box.x0 < 0 or box.y0 < 0 or box.x1 > fig.bbox.width or box.y1 > fig.bbox.height]
    collisions = [[a.get_text(), b.get_text()] for i, (a, box_a) in enumerate(boxes)
                  for b, box_b in boxes[i + 1:] if intersects(box_a, box_b)]
    legend_hits, clipped, clipped_markers, annotation_hits = [], [], [], []
    for record in curves:
        line = record["line"]
        points = line.get_transform().transform(line.get_path().vertices)
        radius = ((line.get_markersize() + line.get_markeredgewidth()) * fig.dpi / 144
                  if line.get_marker() != "None" else 0.7)
        if not np.isfinite(points).all():
            raise AssertionError(record["key"])
        axes_box = line.axes.bbox
        for i, (x, y) in enumerate(points):
            if not axes_box.contains(x, y):
                clipped.append([record["key"], i])
            if not axes_box.contains(x - radius, y - radius) or not axes_box.contains(x + radius, y + radius):
                clipped_markers.append([record["key"], i])
        for text in line.axes.texts:
            box = text.get_window_extent(renderer)
            expanded = Bbox.from_extents(box.x0 - radius, box.y0 - radius,
                                        box.x1 + radius, box.y1 + radius)
            if MplPath(points).intersects_bbox(expanded, filled=False):
                annotation_hits.append([record["key"], text.get_text()])
        for legend in legends:
            box = legend.get_window_extent(renderer)
            expanded = Bbox.from_extents(box.x0 - radius - 0.8, box.y0 - radius - 0.8,
                                        box.x1 + radius + 0.8, box.y1 + radius + 0.8)
            path = MplPath(points)
            if path.intersects_bbox(expanded, filled=False):
                legend_hits.append([record["key"], [float(v) for v in box.bounds]])
    band_hits = []
    for record in bands:
        band = record["band"]
        path = band.get_transform().transform_path(band.get_paths()[0])
        for legend in legends:
            if path.intersects_bbox(legend.get_window_extent(renderer), filled=True):
                band_hits.append(record["key"])
    checks = {
        "figure_inches": list(FIGSIZE),
        "axes_inches": [[ax.get_position().x0 * FIGSIZE[0], ax.get_position().y0 * FIGSIZE[1],
                         ax.get_position().width * FIGSIZE[0], ax.get_position().height * FIGSIZE[1]]
                        for ax in fig.axes],
        "text_objects_checked": len(boxes),
        "minimum_text_pt": min(text.get_fontsize() for text, _ in boxes),
        "minimum_legend_pt": min(text.get_fontsize() for leg in legends for text in leg.get_texts()),
        "outside_page": outside, "text_collisions": collisions,
        "legend_curve_intersections": legend_hits, "legend_band_intersections": band_hits,
        "clipped_observations": clipped, "clipped_markers": clipped_markers,
        "annotation_curve_intersections": annotation_hits,
        "no_panel_titles": all(not ax.get_title() for ax in fig.axes),
    }
    return checks


def pdf_checks(path):
    fonts = run("pdffonts", str(path))
    assert "Type 3" not in fonts and "DejaVuSans" not in fonts and "STIX" not in fonts
    rows = [line for line in fonts.splitlines()[2:] if line.strip()]
    assert rows and all(re.search(r"\s+yes\s+yes\s+yes\s+\d+\s+\d+\s*$", row) for row in rows)
    images = run("pdfimages", "-list", str(path))
    assert not any(re.match(r"\s*\d+\s+\d+\s+", line) for line in images.splitlines()[2:])
    return {"pdffonts": fonts, "pdfimages": images, "pdfinfo": run("pdfinfo", str(path))}


def build(data_dir, output_dir):
    data_dir, output_dir = Path(data_dir).resolve(), Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    hashes = source_hashes(data_dir)
    budget = read_csv(data_dir / INPUTS[0])
    nearby = read_csv(data_dir / INPUTS[1])
    gsm8k = read_csv(data_dir / INPUTS[2])
    summary = json.loads((data_dir / INPUTS[3]).read_text())
    model = json.loads((data_dir / INPUTS[4]).read_text())
    assert model["policies"] == 2 and model["vocabulary"] == model["horizon"] == 3
    assert model["weights"] == [0.5, 0.5]
    curves, bands = [], []
    with matplotlib.rc_context(style() | MARKER_STYLE):
        fig = plt.figure(figsize=FIGSIZE, dpi=100)
        axes = [fig.add_axes([left / FIGSIZE[0], BOTTOM, width / FIGSIZE[0], HEIGHT])
                for left, width in POSITIONS]
        legends = [budget_panel(axes[0], budget, curves),
                   nearby_panel(axes[1], nearby, curves)]
        key = [Line2D([], [], color=COLORS[config], marker=MARKERS[config],
                      markersize=SIZES[config], label=label)
               for config, label in zip(CONFIGS, CONFIG_LABELS)]
        legends.append(fig.legend(handles=key, loc="upper center", ncol=5,
                                  bbox_to_anchor=(0.5, 0.10), borderaxespad=0,
                                  borderpad=0, columnspacing=0.8, handlelength=1.5,
                                  handletextpad=0.35))
        checks = geometry_checks(fig, curves, bands, legends)
        checks["inputs_sha256"] = hashes
        checks["nearby_policies"] = model["policies"]
        checks["nearby_delta_points"] = len(nearby)
        checks["source_curve_points"] = {record["key"]: len(record["x"]) for record in curves}
        checks["curve_points"] = {record["key"]: len(record["plotted_indices"]) for record in curves}
        checks["band_points"] = {record["key"]: len(record["x"]) for record in bands}
        checks["budget_axis"] = {
            "variable": "total candidate budget M",
            "scale": axes[0].get_xscale(),
            "ticks": [int(tick) for tick in axes[0].get_xticks()],
            "tick_labels": [label.get_text() for label in axes[0].get_xticklabels()],
        }
        checks["budget_display_floor"] = 1e-12
        checks["omitted_below_budget_floor"] = [
            {"curve": record["key"], "n": int(x) - 1, "M": int(x), "value": y}
            for record in curves if record["key"].startswith("budget/")
            for i, (x, y) in enumerate(zip(record["x"], record["y"]))
            if i not in record["plotted_indices"]
        ]
        assert len(checks["omitted_below_budget_floor"]) == 7
        checks["all_artist_arrays_equal_selected_input_values"] = True
        checks["source_files_unchanged"] = hashes == source_hashes(data_dir)
        check_path = output_dir / "finite-budget-results-checks.json"
        check_path.write_text(json.dumps(checks, indent=2) + "\n")
        failed = [key for key in ("outside_page", "text_collisions", "legend_curve_intersections",
                                 "legend_band_intersections", "clipped_observations", "clipped_markers",
                                 "annotation_curve_intersections") if checks[key]]
        if failed:
            raise RuntimeError(json.dumps({key: checks[key] for key in failed}, indent=2))
        path = output_dir / "finite-budget-results.pdf"
        fig.savefig(path, metadata={"Title": "Finite-budget correction", "CreationDate": None})
        plt.close(fig)
    checks.update(pdf_checks(path))
    checks["source_files_unchanged"] = hashes == source_hashes(data_dir)
    assert checks["source_files_unchanged"]
    check_path.write_text(json.dumps(checks, indent=2) + "\n")
    values = {"inputs_sha256": hashes,
              "curves": [{k: v for k, v in record.items() if k != "line"} for record in curves],
              "bands": [{k: v for k, v in record.items() if k != "band"} for record in bands]}
    (output_dir / "finite-budget-results-values.json").write_text(json.dumps(values, indent=2) + "\n")
    bands_by_key = {record["key"]: record for record in bands}
    with (output_dir / "finite-budget-results-values.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("series", "source_index", "x", "value", "plotted", "lower", "upper"))
        for record in curves:
            band = bands_by_key.get(record["key"])
            for i, (x, y) in enumerate(zip(record["x"], record["y"])):
                writer.writerow((record["key"], i, repr(x), repr(y), int(i in record["plotted_indices"]),
                                 repr(band["lower"][i]) if band else "",
                                 repr(band["upper"][i]) if band else ""))
    run("pdftocairo", "-singlefile", "-png", "-r", "300", str(path),
        str(output_dir / "finite-budget-results"))
    with Image.open(output_dir / "finite-budget-results.png") as image:
        image.convert("L").save(output_dir / "finite-budget-results-gray.png")
    print("Passed: all source values retained; seven budget-only display omissions; "
          "text bounds/collisions; no legend/data intersections; embedded fonts; vector-only PDF.")
    print(path)
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=HERE.parent / "figures")
    args = parser.parse_args()
    build(args.data_dir, args.output_dir)
