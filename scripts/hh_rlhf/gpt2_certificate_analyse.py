"""Run the common certificate analysis with the GPT-2 task's standalone scope."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.certificates.common import atomic, sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = json.loads((ROOT / args.config).read_text())
    subprocess.run([sys.executable, "scripts/certificates/analyse.py", "--config", args.config],
                   cwd=ROOT, check=True)
    out = ROOT / "results/certificates" / config["task"]
    scope = config["certificate_scope"]
    for path in [out / "summary.json", *sorted(out.glob("w*.json"))]:
        value = json.loads(path.read_text())
        rows = value["results"] if path.name == "summary.json" else [value]
        for row in rows:
            row["certificate"]["scope"] = scope
        atomic(path, value)
    report = out / "REPORT.md"
    text = report.read_text().replace(
        "joint 95% lower bounds across all three tasks, weights and budgets",
        "joint 95% lower bounds across all GPT-2-specialist weights and budgets")
    report.write_text(text)
    provenance = json.loads((out / "analysis-provenance.json").read_text())
    provenance.update(
        wrapper=str(Path(__file__).relative_to(ROOT)),
        wrapper_sha256=sha(Path(__file__)),
        certificate_scope=scope,
        family_comparisons=config["family_comparisons"])
    atomic(out / "analysis-provenance.json", provenance)


if __name__ == "__main__":
    main()
