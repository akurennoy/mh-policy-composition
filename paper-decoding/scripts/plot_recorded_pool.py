#!/usr/bin/env python3
"""Redraw the archived recorded-pool diagnostic without rerunning its analysis."""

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
from matplotlib.text import Text
from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter
import numpy as np
from PIL import Image

import plot_finite_budget as fb

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "figures"
PALETTES = {"t4": ("#2a6cc0", "#d9622b", "#16996b", "#873a82", "#924413"),
            "hh": ("#059488", "#2a6cc0", "#873a82", "#dd6f23", "#924413")}
MARKERS = ("o", "s", "^", "D", "v")
FIGSIZE = (5.5, 2.45)
SOURCE_HASHES = {
    "t4": "8e6e3305a3baada2d97a3071149dc91e0acaef6998335ccc5c513eeada30fa12",
    "hh": "1718bee2182b2ba55cfca185996da8d616c7a655946942eb78ea9bac052ef765",
}
LEGEND_TITLES = (r"Tülu composition, weights $w$", r"Helpfulness–harmlessness, weight $w_1$")


def run(*args):
    return subprocess.run(args, check=True, text=True, capture_output=True).stdout


def times_font():
    for name in ("Times New Roman", "Times", "Nimbus Roman", "Nimbus Roman No9 L"):
        try:
            font_manager.findfont(name, fallback_to_default=False)
        except ValueError:
            continue
        return name
    raise RuntimeError("Install a Times-family font; no sans-serif fallback is allowed.")


def load_data(data_dir):
    records = {}
    for site, expected in SOURCE_HASHES.items():
        path = data_dir / f"conv-{site}.npz"
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Frozen data hash changed: {path}")
        with np.load(path, allow_pickle=False) as archive:
            data = {name: archive[name].copy() for name in archive.files}
        np.testing.assert_array_equal(data["ks"], np.arange(17))
        assert data["labels"].shape == (5,)
        for key in ("absd", "lo", "hi"):
            assert data[key].shape == (5, 17)
            assert data[key].dtype == np.float64
            assert np.isfinite(data[key]).all() and (data[key] > 0).all()
        assert (data["lo"] <= data["absd"]).all()
        assert (data["absd"] <= data["hi"]).all()
        records[site] = data
    return records


def check_artists(line, band, x, mean, lower, upper):
    np.testing.assert_array_equal(line.get_xdata(), x)
    np.testing.assert_array_equal(line.get_ydata(), mean)
    np.testing.assert_array_equal(line.get_path().vertices, np.column_stack((x, mean)))
    expected = np.vstack((
        [x[0], upper[0]], np.column_stack((x, lower)), [x[-1], upper[-1]],
        np.column_stack((x[::-1], upper[::-1])), [x[0], upper[0]],
    ))
    assert len(band.get_paths()) == 1
    np.testing.assert_array_equal(band.get_paths()[0].vertices, expected)


def check_layout(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = []
    for text in fig.findobj(Text):
        if text.get_visible() and text.get_text().strip():
            box = text.get_window_extent(renderer)
            if box.width and box.height:
                boxes.append((text, box))
    outside = [text.get_text() for text, box in boxes
               if box.x0 < 0 or box.y0 < 0
               or box.x1 > fig.bbox.width or box.y1 > fig.bbox.height]
    collisions = []
    for i, (first, a) in enumerate(boxes):
        for second, b in boxes[i + 1:]:
            width = min(a.x1, b.x1) - max(a.x0, b.x0)
            height = min(a.y1, b.y1) - max(a.y0, b.y0)
            if width > 0.2 and height > 0.2:
                collisions.append([first.get_text(), second.get_text(), width, height])
    result = {
        "canvas_inches": fig.get_size_inches().tolist(),
        "minimum_font_pt": min(text.get_fontsize() for text, _ in boxes),
        "maximum_font_pt": max(text.get_fontsize() for text, _ in boxes),
        "checked_text_objects": len(boxes),
        "outside_page": outside,
        "text_collisions": collisions,
    }
    if outside or collisions:
        raise ValueError(json.dumps(result, indent=2))
    return result


def check_pdf(path):
    fonts = run("pdffonts", str(path))
    images = run("pdfimages", "-list", str(path))
    assert "Type 3" not in fonts
    rows = [line for line in fonts.splitlines()[2:] if line.strip()]
    assert rows and all(re.search(r"\s+yes\s+yes\s+yes\s+\d+\s+\d+\s*$", row)
                        for row in rows)
    assert "DejaVuSans" not in fonts
    assert not any(re.match(r"\s*\d+\s+\d+\s+", row) for row in images.splitlines()[2:])
    return {"pdffonts": fonts, "pdfimages": images, "pdfinfo": run("pdfinfo", str(path))}


def export_table(records, path):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("site", "weight", "n", "mean_gap", "lower_90", "upper_90"))
        for site, data in records.items():
            for i, label in enumerate(data["labels"]):
                for j, n in enumerate(data["ks"]):
                    writer.writerow((site, label, int(n),
                                     *[repr(float(data[key][i, j]))
                                       for key in ("absd", "lo", "hi")]))


def build(data_dir, output_dir):
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    records = load_data(data_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    text_font = times_font()
    style = fb.style()
    style["legend.title_fontsize"] = 7.8
    with matplotlib.rc_context(style):
        fig = plt.figure(figsize=FIGSIZE, dpi=100)
        axes = []
        for i, (site, data) in enumerate(records.items()):
            left, width = ((0.55, 2.2), (3.25, 2.2))[i]
            ax = fig.add_axes([left / FIGSIZE[0], 0.94 / FIGSIZE[1], width / FIGSIZE[0], 1.43 / FIGSIZE[1]],
                              sharey=axes[0] if axes else None)
            axes.append(ax)
            for j in range(5):
                x, mean = data["ks"], data["absd"][j]
                lower, upper = data["lo"][j], data["hi"][j]
                color = PALETTES[site][j]
                band = ax.fill_between(x, lower, upper, color=color,
                                       alpha=0.09, linewidth=0, zorder=1)
                line, = ax.plot(x, mean, color=color, marker=MARKERS[j],
                                markevery=[0, 4, 8, 12, 16], markerfacecolor=color,
                                markeredgecolor=color, label=str(data["labels"][j]), zorder=3)
                check_artists(line, band, x, mean, lower, upper)
            ax.set_xlabel(r"MH updates $n$", labelpad=3)
            ax.set_xscale("linear")
            ax.set_xlim(-0.5, 16.5)
            ax.set_xticks([0, 4, 8, 12, 16])
            ax.set_yscale("log")
            ax.set_ylim(1.5, 16)
            ax.yaxis.set_major_locator(FixedLocator([2, 3, 4, 6, 10]))
            ax.yaxis.set_major_formatter(ScalarFormatter())
            ax.yaxis.set_minor_locator(NullLocator())
            fb.tidy(ax)
            if i == 0:
                ax.set_ylabel(r"Implicit-score gap $D_n$ (nats)", labelpad=4)
            else:
                ax.tick_params(axis="y", labelleft=False)
            labels = ["$" + str(label).split("=", 1)[1].strip() + "$"
                      for label in data["labels"]]
            fig.legend(ax.lines, labels, title=LEGEND_TITLES[i], loc="upper center",
                       ncol=2 if i == 0 else 5,
                       bbox_to_anchor=((left + width / 2) / FIGSIZE[0], 0.55 / FIGSIZE[1]),
                       frameon=False, borderaxespad=0, borderpad=0,
                       handlelength=1.5, handletextpad=0.35, columnspacing=0.7,
                       labelspacing=0.2)
        checks = check_layout(fig)
        checks.update({
            "text_font": text_font, "math_font": "Computer Modern",
            "series": 10, "mean_values": 170, "band_endpoint_values": 340,
            "plotted_line_and_band_vertices_equal_source_arrays": True,
            "source_sha256": SOURCE_HASHES,
            "x_variable": "pool-restricted MH updates n", "y_scale": "log",
            "band_definition": "pointwise 90% prompt bootstrap, conditional on recorded pools",
        })
        path = output_dir / "conv-joint.pdf"
        fig.savefig(path, metadata={"Title": "Recorded-pool diagnostic", "CreationDate": None})
        plt.close(fig)
    checks.update(check_pdf(path))
    run("pdftocairo", "-singlefile", "-png", "-r", "300", str(path),
        str(output_dir / "conv-joint"))
    with Image.open(output_dir / "conv-joint.png") as image:
        image.convert("L").save(output_dir / "conv-joint-gray.png")
        checks["preview_pixels"] = list(image.size)
    export_table(records, output_dir / "conv-joint-values.csv")
    (output_dir / "conv-joint-layout-checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    print("Passed: frozen hashes; all 170 means and 340 band endpoints; "
          "text bounds and collisions; embedded fonts; vector-only PDF.")
    print(path)
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=FIGURES / "data")
    parser.add_argument("--output-dir", type=Path, default=FIGURES)
    args = parser.parse_args()
    build(args.data_dir, args.output_dir)
