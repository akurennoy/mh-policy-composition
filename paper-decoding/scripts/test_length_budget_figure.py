#!/usr/bin/env python3
"""Check that the module-family budget plot preserves the exact grid values."""

import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "rebuttal-revision-2026-11-07" / "results" / "exact-length-check.json"
SPREADS = HERE.parent.parent / "results" / "rebuttal" / "spread-regimes.json"
# Spreads printed in the manuscript table, in the order of the panels.
PANELS = {
    "summary": ((32, 0.5, "0.24"), (32, 1.0, "0.85"), (512, 0.5, "0.96"), (512, 1.0, "3.39")),
    "panels": ((32, 0.5, "0.24"), (32, 1.0, "0.85"), (512, 0.5, "0.96"),
               (32, 1.5, "1.57"), (512, 1.0, "3.39"), (512, 1.5, "6.26")),
}
FLOOR, TOLERANCE, LIMIT = 1e-5, 0.01, 129
GEOMETRY = ("outside_page", "text_collisions", "legend_curve_intersections",
            "clipped_observations", "clipped_markers", "annotation_curve_intersections")


def spread(length, delta):
    b = 1 / math.cosh(delta)
    a = b / (1 + b)
    return abs(math.log(b)) * math.sqrt(length / 2 * a * (1 - a))


class LengthBudgetFigureTests(unittest.TestCase):
    def build(self, design, directory):
        builder = HERE / "plot_length_budget.py"
        self.assertTrue(builder.is_file(), "Length-budget figure builder is missing")
        run = subprocess.run([sys.executable, str(builder), "--design", design,
                              "--output-dir", directory], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        output = Path(directory)
        with (output / "rebuttal-length-budget-values.csv").open() as handle:
            records = list(csv.DictReader(handle))
        checks = json.loads((output / "rebuttal-length-budget-checks.json").read_text())
        for key in GEOMETRY:
            self.assertEqual(checks[key], [], key)
        self.assertGreaterEqual(checks["minimum_text_pt"], 7.8)
        self.assertEqual((checks["design"], checks["panel_order"]), (design, "sigma"))
        self.assertEqual([(panel["response_length"], panel["delta"], f"{panel['sigma']:.2f}")
                          for panel in checks["panels"]], list(PANELS[design]))
        self.assertEqual(checks["input_sha256"]["exact-length-check.json"],
                         hashlib.sha256(SOURCE.read_bytes()).hexdigest())
        self.assertNotIn("Type 3", checks["pdffonts"])
        self.assertNotIn("DejaVuSans", checks["pdffonts"])
        for name in ("rebuttal-length-budget.pdf", "rebuttal-length-budget.png",
                     "rebuttal-length-budget-gray.png"):
            self.assertGreater((output / name).stat().st_size, 1000)
        return records, checks

    def check_curves(self, design, records, checks):
        source = json.loads(SOURCE.read_text())["rows"]
        expected = {(row["response_length"], row["delta"], row["M"], method): row[method + "_tv"]
                    for row in source for method in ("mh", "sir")
                    if (row["response_length"], row["delta"]) in {p[:2] for p in PANELS[design]}}
        self.assertEqual(len(expected), 24 * len(PANELS[design]))
        seen, hidden = set(), {}
        for record in records:
            length, delta = int(record["response_length"]), float(record["delta"])
            key = (length, delta, int(record["M"]), record["method"])
            self.assertNotIn(key, seen)
            seen.add(key)
            self.assertEqual(float(record["tv"]), expected[key], key)
            self.assertEqual(record["plotted"], str(expected[key] >= FLOOR), key)
            self.assertAlmostEqual(float(record["sigma"]), spread(length, delta), places=12)
            if expected[key] < FLOOR:
                hidden.setdefault((length, delta, record["method"]), []).append(key[2])
        self.assertEqual(seen, set(expected))
        self.assertEqual({key: min(budgets) for key, budgets in hidden.items()},
                         {(32, 0.5, "mh"): 17, (32, 1.0, "mh"): 129, (512, 0.5, "mh"): 257})
        self.assertEqual(checks["values_below_floor"], 14)
        self.assertEqual(checks["display_floor"], FLOOR)
        crossings = {key: value for key, value in checks["floor_crossing_budgets"].items() if value}
        self.assertEqual(set(crossings), {"T32/delta0.5", "T32/delta1", "T512/delta0.5"})
        for name, (last, first) in (("T32/delta0.5", (9, 17)), ("T32/delta1", (65, 129)),
                                    ("T512/delta0.5", (129, 257))):
            self.assertEqual(list(crossings[name]), ["mh"])
            self.assertTrue(last < crossings[name]["mh"] < first, name)

    def test_summary_design_preserves_curves_and_minimum_budgets(self):
        with tempfile.TemporaryDirectory() as directory:
            records, checks = self.build("summary", directory)
        self.check_curves("summary", [r for r in records if r["panel"] == "curve"], checks)
        archived = json.loads(SPREADS.read_text())
        self.assertEqual(archived["all_integer_budgets"], [1, LIMIT])
        source = json.loads(SOURCE.read_text())["rows"]
        expected = {}
        for row in archived["grid"]:
            length, delta = row["response_length"], row["delta"]
            self.assertAlmostEqual(row["log_weight_sd"], spread(length, delta), places=12)
            for method in ("mh", "sir"):
                minimum = row["minimum_budgets"]["0.01"][method]
                expected[(length, delta, method)] = minimum
                # The archived minimum must agree with the error curve of the same setting.
                for entry in source:
                    if (entry["response_length"], entry["delta"]) == (length, delta) \
                            and entry["M"] <= LIMIT:
                        self.assertEqual(entry[method + "_tv"] <= TOLERANCE,
                                         minimum is not None and entry["M"] >= minimum)
        summary = [r for r in records if r["panel"] == "summary"]
        self.assertEqual(len(summary), 30)
        for record in summary:
            key = (int(record["response_length"]), float(record["delta"]), record["method"])
            minimum = expected.pop(key)
            self.assertEqual(record["M"], "" if minimum is None else str(minimum), key)
            self.assertEqual(record["plotted"], str(minimum is not None), key)
            self.assertAlmostEqual(float(record["sigma"]), spread(*key[:2]), places=12)
        self.assertEqual(expected, {})
        self.assertEqual(checks["summary"]["largest_budget_searched"], LIMIT)
        self.assertEqual(checks["summary"]["settings_reaching_tolerance"], 10)
        self.assertEqual([f"{value:.2f}" for value in
                          checks["summary"]["settings_not_reaching_tolerance"]],
                         ["1.57", "1.70", "3.13", "3.39", "6.26"])
        self.assertEqual(checks["input_sha256"]["spread-regimes.json"],
                         hashlib.sha256(SPREADS.read_bytes()).hexdigest())

    def test_panels_design_preserves_all_six_curves(self):
        with tempfile.TemporaryDirectory() as directory:
            records, checks = self.build("panels", directory)
        self.assertTrue(all(record["panel"] == "curve" for record in records))
        self.check_curves("panels", records, checks)
        self.assertIsNone(checks["summary"])


if __name__ == "__main__":
    unittest.main()
