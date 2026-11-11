#!/usr/bin/env python3
"""Check that the continuation-tree plot preserves archived KLs and intervals."""

import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SOURCE = ROOT / "results/llm-tree/summary.json"


class LLMTreeFigureTests(unittest.TestCase):
    def test_preserves_values_intervals_and_flags_unresolved_means(self):
        builder = HERE / "plot_llm_tree.py"
        self.assertTrue(builder.is_file(), "Continuation-tree figure builder is missing")
        summary = json.loads(SOURCE.read_text())
        expected = {}
        for row in summary["rows"]:
            if (row["top_k"], row["horizon"], row["weight"]) != (8, 4, 0.5):
                continue
            for method, column in (("q", "baseline_kl"), ("mh", "mh_kl"), ("sir", "sir_kl")):
                expected[(row["context"], row["M"], method)] = {
                    "kl": row[column],
                    "lower": "" if method == "q" else row[column + "_lower"],
                    "upper": "" if method == "q" else row[column + "_upper"],
                }
        self.assertEqual(len(expected), 30)
        with tempfile.TemporaryDirectory() as directory:
            run = subprocess.run([sys.executable, str(builder), "--output-dir", directory],
                                 capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            output = Path(directory)
            with (output / "llm-tree-kl-values.csv").open() as handle:
                records = list(csv.DictReader(handle))
            self.assertEqual(len(records), 30)
            seen = set()
            unresolved = []
            for record in records:
                key = (record["context"], int(record["M"]), record["method"])
                self.assertNotIn(key, seen)
                seen.add(key)
                self.assertEqual(float(record["weight"]), 0.5)
                for field, value in expected[key].items():
                    if value == "":
                        self.assertEqual(record[field], "")
                        self.assertEqual(record["display_" + field], "")
                    else:
                        self.assertEqual(float(record[field]), value, (key, field))
                        self.assertEqual(float(record["display_" + field]), max(value, 1e-10),
                                         (key, "display_" + field))
                below = expected[key]["kl"] < 1e-10
                self.assertEqual(record["below_resolution"], str(below))
                if below:
                    unresolved.append(key)
            self.assertEqual(seen, set(expected))
            self.assertEqual(unresolved, [("midpoint", 9, "mh")])
            checks = json.loads((output / "llm-tree-kl-checks.json").read_text())
            for key in ("outside_page", "text_collisions", "clipped_observations",
                        "clipped_markers", "clipped_intervals", "legend_curve_intersections",
                        "legend_band_intersections", "annotation_curve_intersections"):
                self.assertEqual(checks[key], [], key)
            self.assertGreaterEqual(checks["minimum_text_pt"], 7.8)
            self.assertEqual(checks["axes_limits"][0], checks["axes_limits"][1])
            self.assertEqual(checks["input_sha256"], hashlib.sha256(SOURCE.read_bytes()).hexdigest())
            self.assertNotIn("Type 3", checks["pdffonts"])
            self.assertNotIn("DejaVuSans", checks["pdffonts"])
            for name in ("llm-tree-kl.pdf", "llm-tree-kl.png", "llm-tree-kl-gray.png"):
                self.assertGreater((output / name).stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
