#!/usr/bin/env python3
"""Check Figure 2 and Figure 3's certificate curves against frozen inputs."""

import argparse
import csv
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import subprocess

from PIL import Image, ImageChops

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE.parent / "figures" / "data"


def read_csv(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


class PDFBoxes(HTMLParser):
    def __init__(self):
        super().__init__()
        self.pages, self.words = [], []

    def handle_starttag(self, tag, attrs):
        if tag == "page":
            self.pages.append(dict(attrs))
        elif tag == "word":
            self.words.append(dict(attrs))


def main(data_dir, output_dir):
    exported = json.loads((output_dir / "finite-budget-results-values.json").read_text())
    geometry = json.loads((output_dir / "finite-budget-results-checks.json").read_text())
    for filename, expected_hash in exported["inputs_sha256"].items():
        assert hashlib.sha256((data_dir / filename).read_bytes()).hexdigest() == expected_hash, filename
    curves = {row["key"]: row for row in exported["curves"]}
    bands = {row["key"]: row for row in exported["bands"]}
    expected_curves = {}
    budget = read_csv(data_dir / "theorem1_kl_vs_M_mean.csv")
    for config in ("base", "peaky", "flat", "short", "long"):
        rows = [row for row in budget if row["config"] == config]
        for method, column in (("mh", "kl_mh_stable"), ("sir", "kl_sir")):
            key = f"budget/{config}/{method}"
            expected_curves[key] = {"key": key, "x": [int(row["M"]) for row in rows],
                                    "y": [float(row[column]) for row in rows]}
    nearby = read_csv(data_dir / "theorem2_kl_vs_delta_high_precision.csv")
    assert len(nearby) == 12
    for column in ("kl_q", "kl_mh_M2", "kl_mh_M3", "kl_sir_M2", "kl_sir_M3"):
        key = f"nearby/{column}"
        expected_curves[key] = {"key": key, "x": [float(row["delta"]) for row in nearby],
                                "y": [float(row[column]) for row in nearby]}
    certificate = read_csv(data_dir / "gsm8k_completed_certificate.csv")
    certificate_export = [row for row in read_csv(output_dir / "gsm8k-output-tradeoff-values.csv")
                          if row["series"].startswith("gsm8k/")]
    assert len(certificate_export) == 102
    expected_bands = {}
    for weight in (0.25, 0.5, 0.75):
        selected = [row for row in certificate if float(row["weight"]) == weight]
        assert [int(row["n"]) for row in selected] == list(range(17))
        for field in ("mean", "lower"):
            key = f"gsm8k/w{weight:g}/{field}"
            plotted = [row for row in certificate_export if row["series"] == key]
            assert [int(row["M"]) - 1 for row in plotted] == [int(row["n"]) for row in selected]
            assert [float(row["y"]) for row in plotted] == [float(row[field]) for row in selected]
    for key, record in expected_curves.items():
        record["plotted_indices"] = [i for i, value in enumerate(record["y"])
                                     if not key.startswith("budget/") or value > 1e-12]
    assert set(curves) == set(expected_curves), {
        "missing_series": sorted(set(expected_curves) - set(curves)),
        "unexpected_series": sorted(set(curves) - set(expected_curves)),
    }
    assert curves == expected_curves
    assert bands == expected_bands
    csv_rows = read_csv(output_dir / "finite-budget-results-values.csv")
    assert len(csv_rows) == 160
    for row in csv_rows:
        record = expected_curves[row["series"]]
        i = int(row["source_index"])
        assert float(row["x"]) == record["x"][i]
        assert float(row["value"]) == record["y"][i]
        assert bool(int(row["plotted"])) == (i in record["plotted_indices"])
        if row["series"] in expected_bands:
            assert float(row["lower"]) == expected_bands[row["series"]]["lower"][i]
            assert float(row["upper"]) == expected_bands[row["series"]]["upper"][i]
    omitted = geometry["omitted_below_budget_floor"]
    assert len(omitted) == 7
    assert sum(int(row["plotted"]) == 0 for row in csv_rows) == 7
    for row in omitted:
        assert row["curve"].startswith("budget/") and row["curve"].endswith("/mh")
        record = expected_curves[row["curve"]]
        i = record["x"].index(row["M"])
        assert row["value"] == record["y"][i] < 1e-12
        assert row["M"] == row["n"] + 1
        assert i not in record["plotted_indices"]
    assert len(certificate) == 51
    assert json.loads((data_dir / "nearby-model.json").read_text())["policies"] == 2
    for check in ("outside_page", "text_collisions", "legend_curve_intersections",
                  "legend_band_intersections", "clipped_observations", "clipped_markers",
                  "annotation_curve_intersections"):
        assert not geometry[check], (check, geometry[check])
    assert geometry["minimum_legend_pt"] >= 7.8
    assert geometry["no_panel_titles"] and geometry["source_files_unchanged"]
    axis = geometry["budget_axis"]
    assert axis["variable"] == "total candidate budget M"
    assert axis["scale"] == "log"
    assert axis["ticks"] == [1, 2, 3, 4, 6, 9, 13, 21, 33, 51]
    assert axis["tick_labels"] == ["1", "2", "3", "4", "6", "9", "", "21", "", "51"]
    pdf = output_dir / "finite-budget-results.pdf"
    text = subprocess.run(["pdftotext", "-bbox", str(pdf), "-"], check=True,
                          capture_output=True, text=True).stdout
    boxes = PDFBoxes()
    boxes.feed(text)
    assert len(boxes.pages) == 1
    width, height = [float(boxes.pages[0][key]) for key in ("width", "height")]
    assert width == 396 and abs(height - 156.96) < 1e-6
    for word in boxes.words:
        assert 0 <= float(word["xmin"]) <= float(word["xmax"]) <= width
        assert 0 <= float(word["ymin"]) <= float(word["ymax"]) <= height
    with Image.open(output_dir / "finite-budget-results.png") as color, Image.open(
            output_dir / "finite-budget-results-gray.png") as gray:
        assert color.size == gray.size == (1650, 654)
        assert ImageChops.difference(color.convert("L"), gray).getbbox() is None
    result = {
        "input_files_verified": len(exported["inputs_sha256"]),
        "exact_curve_values_verified": sum(len(row["y"]) for row in curves.values()),
        "plotted_curve_values": sum(len(row["plotted_indices"]) for row in curves.values()),
        "budget_only_display_omissions": omitted,
        "csv_values_verified": len(csv_rows),
        "exact_interval_endpoints_verified": sum(2 * len(row["lower"]) for row in bands.values()),
        "nearby_policies": 2, "nearby_deltas": len(nearby), "certificate_points": len(certificate),
        "certificate_curve_values_verified": len(certificate_export),
        "pdf_word_boxes_in_bounds": len(boxes.words),
        "preview_pixels": [1650, 654],
        "passed": True,
    }
    (output_dir / "finite-budget-results-verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=HERE.parent / "figures")
    args = parser.parse_args()
    main(args.data_dir.resolve(), args.output_dir.resolve())
