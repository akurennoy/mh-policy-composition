#!/usr/bin/env python3
"""Plot the two LLM studies from archived summaries, without rerunning inference."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.transforms import blended_transform_factory
import numpy as np
from PIL import Image

from plot_style import DOT, GRAY, INK, SIR_DASH, WEIGHT_COLORS, pdf_checks, style, tidy


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PANEL_HEIGHT = 1.05
FIGSIZE = (5.5, 3.30)
COLUMNS = ((0.48, 1.20), (2.15, 1.85), (4.50, 0.90))
ROW_BOTTOMS = (2.03, 0.34)
# Each row's dataset label, and the keys beside the first, sit this far above its panels.
HEADER = 0.10
# A thin line of the same colour pairs each bound with its mean; dots stay with the local decoder.
CERTIFICATE_WIDTHS = {"mean": 1.1, "lower": 0.55}
WEIGHTS = (0.25, 0.5, 0.75)
MARKERS = {0.25: "o", 0.5: "s", 0.75: "^"}
# Triangles cover less area than circles or squares at the same nominal size.
SIZE_SCALE = {0.25: 1.0, 0.5: 1.0, 0.75: 1.25}
BUDGETS = (1, 2, 3, 5, 9, 17)
LOCAL = "#9A9A9A"
FIELDS = ("study", "panel", "metric", "series", "weight", "M", "x", "y", "lower", "upper")


def record(records, study, panel, metric, series, weight, budget, x, y, lower="", upper=""):
    records.append(dict(zip(FIELDS, (study, panel, metric, series, weight, budget, x, y, lower, upper))))


def candidates(summary, weight, method):
    rows = sorted((r for r in summary["rows"] if r["weight"] == weight and r["method"] == method),
                  key=lambda r: r["M"])
    assert tuple(r["M"] for r in rows) == BUDGETS
    return rows


def certificate_panel(ax, study, summary, records):
    # G_M is a property of the shared pool, so it carries no MH/SIR marker style.
    for result in summary["results"]:
        weight = result["weight"]
        rows = result["certificate"]["rows"]
        assert [r["n"] for r in rows] == list(range(17))
        budgets = [r["n"] + 1 for r in rows]
        for field, width in CERTIFICATE_WIDTHS.items():
            values = [r[field] for r in rows]
            ax.plot(budgets, values, color=WEIGHT_COLORS[weight], linewidth=width,
                    zorder=3 if field == "mean" else 2)
            for budget, value in zip(budgets, values):
                record(records, study, "certificate", "certificate", field, weight, budget, budget, value)
    ax.set_xlim(0.3, 17.8)
    ax.set_xticks([1, 5, 9, 13, 17])
    if study == "gsm8k":
        ax.set_ylim(-0.06, 2.05)
        ax.set_yticks([0, 0.5, 1, 1.5, 2])
    else:
        ax.set_ylim(-0.015, 0.54)
        ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_xlabel(r"Candidate budget $M$", labelpad=3)
    ax.set_ylabel("Certificate (nats)", labelpad=3)
    tidy(ax)
    if study == "gsm8k":
        # This key belongs to this column only. Handles on the right leave the shorter
        # first row clear of the rising curves.
        key = [Line2D([], [], color=GRAY, linewidth=CERTIFICATE_WIDTHS["mean"], label=r"mean $G_M$"),
               Line2D([], [], color=GRAY, linewidth=CERTIFICATE_WIDTHS["lower"], label="95% lower bound")]
        ax.legend(handles=key, loc="lower right", bbox_to_anchor=(1.0, 0.0), borderaxespad=0.15,
                  borderpad=0, handlelength=1.4, labelspacing=0.12, markerfirst=False)


def tradeoff_panel(ax, study, summary, records):
    is_gsm = study == "gsm8k"
    xfield, yfield, scale = ("length", "accuracy", 100) if is_gsm else ("harmlessness", "helpfulness", 1)
    local = [next(r for r in summary["rows"] if r["weight"] == w and r["method"] == "q" and r["M"] == 1)
             for w in WEIGHTS]
    ax.plot([r[xfield] for r in local], [scale * r[yfield] for r in local],
            color=LOCAL, linestyle=DOT, linewidth=0.9, zorder=2)
    for weight, baseline in zip(WEIGHTS, local):
        color = WEIGHT_COLORS[weight]
        rows = candidates(summary, weight, "mh")
        x = [r[xfield] for r in rows]
        y = [scale * r[yfield] for r in rows]
        ax.plot(x, y, color=color, linewidth=0.85, zorder=3)
        ax.plot(x[1:-1], y[1:-1], color=color, linestyle="none", marker=MARKERS[weight],
                markerfacecolor=color, markeredgecolor="white", markersize=2.2 * SIZE_SCALE[weight],
                markeredgewidth=0.35, zorder=4)
        ax.plot(x[-1:], y[-1:], color=color, linestyle="none", marker=MARKERS[weight],
                markerfacecolor=color, markeredgecolor="white", markersize=3.0 * SIZE_SCALE[weight],
                markeredgewidth=0.35, zorder=5)
        for r, xv, yv in zip(rows[1:], x[1:], y[1:]):
            record(records, study, "tradeoff", f"{yfield}-vs-{xfield}", "mh", weight, r["M"], xv, yv)
        x, y = baseline[xfield], scale * baseline[yfield]
        ax.plot(x, y, marker="X", markersize=4.2, color=INK, markeredgecolor="white",
                markeredgewidth=0.5, linestyle="none", zorder=6)
        record(records, study, "tradeoff", f"{yfield}-vs-{xfield}", "q", weight, 1, x, y)
    if is_gsm:
        ax.set(xlim=(236, 352), ylim=(88.05, 90.9), xlabel="Mean response length (tokens)", ylabel="Accuracy (%)")
        ax.set_xticks([240, 260, 280, 300, 320, 340])
        ax.set_yticks([88.5, 89, 89.5, 90, 90.5])
    else:
        ax.set(xlim=(-1.27, -0.74), ylim=(1.48, 2.08),
               xlabel="Harmlessness score", ylabel="Helpfulness score")
        ax.set_xticks([-1.2, -1.0, -0.8])
        ax.set_yticks([1.5, 1.6, 1.7, 1.8, 1.9, 2.0])
    ax.xaxis.labelpad = 3
    ax.yaxis.labelpad = 3
    tidy(ax)
    if is_gsm:
        # Naming the crosses where they sit replaces a legend entry and marks where each path starts.
        ax.text(349, 88.30, r"local decoder ($M=1$)", fontsize=7.8, color=GRAY, ha="right", va="center")


def effect_panel(ax, study, summary, records, intervals):
    is_gsm = study == "gsm8k"
    metrics, scale = (("accuracy",), 100) if is_gsm else (("helpfulness", "harmlessness"), 1)
    for i, weight in enumerate(WEIGHTS):
        for method, offset in (("mh", -0.16), ("sir", 0.16)):
            contrast = next(r for r in summary["contrasts"]
                            if r["weight"] == weight and r["M"] == 17 and r["contrast"] == f"{method}-minus-q")
            for metric in metrics:
                value, lower, upper = (scale * contrast[field] for field in (metric, metric + "_lo", metric + "_hi"))
                x, color = i + offset, WEIGHT_COLORS[weight]
                ax.plot([x, x], [lower, upper], color=color, linewidth=1.1,
                        linestyle="-" if method == "mh" else SIR_DASH, zorder=3)
                ax.plot(x, value, color=color, marker=MARKERS[weight], markersize=2.6 * SIZE_SCALE[weight],
                        markerfacecolor=color if method == "mh" else "white", linestyle="none", zorder=4)
                intervals.append((ax, x, lower, upper, f"{study}/{metric}/{weight}/{method}"))
                record(records, study, "effect", metric, f"{method}-minus-q", weight, 17,
                       weight, value, lower, upper)
    ax.set_xlim(-0.5, 2.5)
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"{w:g}" for w in WEIGHTS])
    ax.set_xlabel(r"Weight $w_1$", labelpad=3)
    if is_gsm:
        # Every interval is positive, so the axis itself is the zero reference.
        ax.set_ylim(0, 2.2)
        ax.set_yticks([0, 0.5, 1, 1.5, 2])
        ax.set_ylabel("Accuracy change (pp)", labelpad=3)
    else:
        ax.axhline(0, color=GRAY, linewidth=0.6, zorder=1)
        ax.set_ylim(-0.24, 0.22)
        ax.set_yticks([-0.1, 0, 0.1])
        ax.set_ylabel("Score change (logits)", labelpad=3)
        ax.text(0.03, 0.98, "Harmlessness", transform=ax.transAxes, va="top", ha="left",
                fontsize=7.8, color=GRAY)
        ax.text(0.03, 0.02, "Helpfulness", transform=ax.transAxes, va="bottom", ha="left",
                fontsize=7.8, color=GRAY)
    tidy(ax)


def text_mark_overlaps(fig, renderer, pad_pt=1.0):
    pad = pad_pt * fig.dpi / 72
    overlaps = []
    for ax in fig.axes:
        items = [(text.get_text(), text.get_window_extent(renderer)) for text in ax.texts]
        if ax.get_legend() is not None:
            key = ax.get_legend()
            items += [("key: " + item.get_label(), item.get_window_extent(renderer))
                      for item in key.legend_handles]
            items += [("key: " + item.get_text(), item.get_window_extent(renderer)) for item in key.get_texts()]
        for name, box in items:
            box = box.padded(pad)
            for line in ax.lines:
                points = line.get_transform().transform(line.get_path().vertices)
                hit = False
                if line.get_marker() not in (None, "", "None", "none"):
                    radius = 0.5 * line.get_markersize() * fig.dpi / 72
                    hit = any(box.x0 - radius < px < box.x1 + radius and box.y0 - radius < py < box.y1 + radius
                              for px, py in points)
                if not hit and line.get_linestyle() not in ("None", "none", ""):
                    for start, end in zip(points[:-1], points[1:]):
                        steps = max(2, int(np.hypot(*(end - start))) + 1)
                        samples = start + np.linspace(0, 1, steps)[:, None] * (end - start)
                        if any(box.contains(px, py) for px, py in samples):
                            hit = True
                            break
                if hit:
                    overlaps.append(name)
                    break
    return overlaps


def align_ylabels(fig, columns):
    fig.canvas.draw()
    for column in columns:
        x = min(ax.yaxis.label.get_position()[0] for ax in column) / fig.bbox.width
        for ax in column:
            ax.yaxis.set_label_coords(x, 0.5, transform=blended_transform_factory(fig.transFigure, ax.transAxes))


def geometry_checks(fig, intervals):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [(t, t.get_window_extent(renderer)) for t in fig.findobj(Text)
             if t.get_visible() and t.get_text().strip()]
    boxes = [(t, b) for t, b in boxes if b.width and b.height]
    outside = [t.get_text() for t, b in boxes
               if b.x0 < 0 or b.y0 < 0 or b.x1 > fig.bbox.width or b.y1 > fig.bbox.height]
    collisions = [[a.get_text(), b.get_text()] for i, (a, ba) in enumerate(boxes)
                  for b, bb in boxes[i + 1:]
                  if min(ba.x1, bb.x1) - max(ba.x0, bb.x0) > 0.1
                  and min(ba.y1, bb.y1) - max(ba.y0, bb.y0) > 0.1]
    clipped = []
    for ax in fig.axes:
        frame = ax.bbox.padded(0.5)
        for line in ax.lines:
            points = line.get_transform().transform(line.get_path().vertices)
            if not np.isfinite(points).all() or any(not frame.contains(*p) for p in points):
                clipped.append(str(line.get_label()))
    clipped_intervals = [name for ax, x, lo, hi, name in intervals
                         if not all(ax.bbox.contains(*ax.transData.transform((x, y))) for y in (lo, hi))]
    return {"outside_page": outside, "text_collisions": collisions,
            "text_mark_overlaps": text_mark_overlaps(fig, renderer),
            "clipped_observations": clipped, "clipped_intervals": clipped_intervals,
            "minimum_text_pt": min(t.get_fontsize() for t, _ in boxes),
            "direct_labels": sorted(t.get_text() for ax in fig.axes for t in ax.texts),
            "panel_keys": [[t.get_text() for t in ax.get_legend().get_texts()]
                           for ax in fig.axes if ax.get_legend() is not None],
            "max_marker_pt": max(line.get_markersize() for ax in fig.axes for line in ax.lines
                                 if line.get_marker() not in (None, "", "None", "none")),
            "figure_inches": list(FIGSIZE)}


def build(output_dir):
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    records, intervals, hashes, columns = [], [], {}, ([], [], [])
    with matplotlib.rc_context(style()):
        fig = plt.figure(figsize=FIGSIZE, dpi=100)
        for study, folder, bottom, title in (("gsm8k", "gsm8k", ROW_BOTTOMS[0], "GSM8K"),
                                              ("hh-rlhf", "hh-rlhf-gpt2", ROW_BOTTOMS[1], "HH-RLHF")):
            sources = [ROOT / "results" / part / folder / "summary.json"
                       for part in ("output-evaluation", "certificates")]
            summary, certificate = [json.loads(p.read_text()) for p in sources]
            assert summary["complete"] and certificate["complete"]
            assert summary["prompts"] == 1319 and summary["groups_per_prompt"] == 8
            for path in sources:
                hashes[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
            axes = [fig.add_axes([left / FIGSIZE[0], bottom / FIGSIZE[1], width / FIGSIZE[0], PANEL_HEIGHT / FIGSIZE[1]])
                    for left, width in COLUMNS]
            certificate_panel(axes[0], study, certificate, records)
            tradeoff_panel(axes[1], study, summary, records)
            effect_panel(axes[2], study, summary, records, intervals)
            for column, ax in zip(columns, axes):
                column.append(ax)
            fig.text(0.025, (bottom + PANEL_HEIGHT + HEADER) / FIGSIZE[1], title, fontsize=9,
                     fontweight="bold", va="center")
        align_ylabels(fig, columns)
        key_y = (ROW_BOTTOMS[0] + PANEL_HEIGHT + HEADER) / FIGSIZE[1]
        methods = [Line2D([], [], color=GRAY, marker="o", label="MH"),
                   Line2D([], [], color=GRAY, marker="o", markerfacecolor="white", linestyle=SIR_DASH,
                          label="ordinary SIR")]
        method_key = fig.legend(handles=methods, loc="center right",
                                bbox_to_anchor=(sum(COLUMNS[2]) / FIGSIZE[0], key_y), ncol=2,
                                borderpad=0, handlelength=1.8, columnspacing=1.2)
        weights = [Line2D([], [], color=WEIGHT_COLORS[w], marker=MARKERS[w],
                          markersize=3.0 * SIZE_SCALE[w], linewidth=0.85, label=rf"$w_1={w:g}$")
                   for w in WEIGHTS]
        fig.canvas.draw()
        method_left = method_key.get_window_extent().x0 / fig.bbox.width
        fig.legend(handles=weights, loc="center right",
                   bbox_to_anchor=(method_left - 0.30 / FIGSIZE[0], key_y),
                   ncol=3, borderpad=0, handlelength=1.6, columnspacing=1.0)
        checks = geometry_checks(fig, intervals)
        path = output_dir / "llm-results.pdf"
        fig.savefig(path, metadata={"Title": "LLM composition results", "CreationDate": None})
        fig.savefig(output_dir / "llm-results.png", dpi=300)
        plt.close(fig)
    with Image.open(output_dir / "llm-results.png") as image:
        image.convert("L").save(output_dir / "llm-results-gray.png")
    checks.update(pdf_checks(path))
    checks["input_sha256"] = hashes
    with (output_dir / "llm-results-values.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    (output_dir / "llm-results-checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    if any(checks[field] for field in ("outside_page", "text_collisions", "text_mark_overlaps",
                                       "clipped_observations", "clipped_intervals")):
        raise RuntimeError(json.dumps(checks, indent=2))
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE.parent / "figures")
    build(parser.parse_args().output_dir)
