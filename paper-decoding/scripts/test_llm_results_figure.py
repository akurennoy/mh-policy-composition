import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


class LLMResultsFigureTests(unittest.TestCase):
    def test_export_preserves_certificates_tradeoffs_and_paired_intervals(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            result = subprocess.run(
                [sys.executable, str(HERE / "plot_llm_results.py"), "--output-dir", directory],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            with (output / "llm-results-values.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 258)
            indexed = {
                (r["study"], r["panel"], r["metric"], r["series"], float(r["weight"]), int(r["M"])): r
                for r in rows
            }
            self.assertEqual(len(indexed), len(rows))
            for study, folder, first, second, scale in (
                ("gsm8k", "gsm8k", "length", "accuracy", 100),
                ("hh-rlhf", "hh-rlhf-gpt2", "harmlessness", "helpfulness", 1),
            ):
                summary = json.loads((ROOT / "results/output-evaluation" / folder / "summary.json").read_text())
                certificates = json.loads((ROOT / "results/certificates" / folder / "summary.json").read_text())
                for setting in certificates["results"]:
                    for point in setting["certificate"]["rows"]:
                        for field in ("mean", "lower"):
                            key = (study, "certificate", "certificate", field, setting["weight"], point["n"] + 1)
                            self.assertEqual(float(indexed[key]["x"]), point["n"] + 1)
                            self.assertEqual(float(indexed[key]["y"]), point[field])
                for point in summary["rows"]:
                    if point["method"] not in ("q", "mh"):
                        continue
                    if point["method"] != "q" and point["M"] == 1:
                        continue
                    if point["method"] == "q" and point["M"] != 1:
                        continue
                    key = (study, "tradeoff", f"{second}-vs-{first}", point["method"], point["weight"], point["M"])
                    self.assertEqual(float(indexed[key]["x"]), point[first])
                    self.assertEqual(float(indexed[key]["y"]), scale * point[second])
                fields = ("accuracy",) if study == "gsm8k" else ("helpfulness", "harmlessness")
                for point in summary["contrasts"]:
                    if point["M"] != 17 or point["contrast"] not in ("mh-minus-q", "sir-minus-q"):
                        continue
                    for field in fields:
                        key = (study, "effect", field, point["contrast"], point["weight"], 17)
                        for exported, source in (("y", field), ("lower", field + "_lo"), ("upper", field + "_hi")):
                            self.assertEqual(float(indexed[key][exported]), scale * point[source])

            checks = json.loads((output / "llm-results-checks.json").read_text())
            for field in ("outside_page", "text_collisions", "text_mark_overlaps",
                          "clipped_observations", "clipped_intervals"):
                self.assertEqual(checks[field], [], field)
            self.assertGreaterEqual(checks["minimum_text_pt"], 7.8)
            self.assertEqual(checks["figure_inches"], [5.5, 3.3])
            # Text inside the plots stays at one key, one label and the two metric names,
            # and no marker is larger than the local decoder's cross.
            self.assertEqual(checks["direct_labels"],
                             sorted(["local decoder ($M=1$)", "Harmlessness", "Helpfulness"]))
            self.assertEqual(checks["panel_keys"], [["mean $G_M$", "95% lower bound"]])
            self.assertLessEqual(checks["max_marker_pt"], 4.2)
            self.assertTrue((output / "llm-results.pdf").stat().st_size > 1000)
            self.assertTrue((output / "llm-results.png").is_file())
            self.assertTrue((output / "llm-results-gray.png").is_file())


if __name__ == "__main__":
    unittest.main()
