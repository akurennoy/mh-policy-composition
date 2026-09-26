"""Repeat the GPT-2 trade-off check with frozen response-only score trimming."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.certificates.common import atomic, sha
from scripts.hh_rlhf.continue_experiment import degeneration, frozen_json

OUT = ROOT / "results/output-evaluation/gpt2-specialists-trimmed"
RUN = ROOT / "runs/certificates/hh-rlhf"
NAMES = ["helpfulness", "harmlessness"]
SCORES = "scored-gpt2-trimmed"


def status(stage, **kwargs):
    atomic(OUT / "status.json", dict(stage=stage, updated_unix=time.time(), **kwargs))


def environment(gpu):
    return {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "HF_HUB_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false"}


def run_parallel(specs):
    jobs = []
    try:
        for gpu, args, label in specs:
            log = (OUT / f"{label}.log").open("a", buffering=1)
            process = subprocess.Popen([sys.executable, *args], cwd=ROOT, env=environment(gpu),
                                       stdout=log, stderr=subprocess.STDOUT)
            jobs.append((process, log, label))
        while any(process.poll() is None for process, _, _ in jobs):
            failed = [(label, process.returncode) for process, _, label in jobs
                      if process.poll() not in (None, 0)]
            if failed:
                raise RuntimeError(f"Workers failed: {failed}")
            time.sleep(5)
        failed = [(label, process.returncode) for process, _, label in jobs if process.returncode]
        if failed:
            raise RuntimeError(f"Workers failed: {failed}")
    finally:
        for process, log, _ in jobs:
            if process.poll() is None:
                process.terminate()
                process.wait()
            log.close()


def candidate(name, split):
    return RUN / "candidates" / f"{name}-{split}-cap512"


def score(split, gpus):
    status("development-scoring", split=split, policy="response-only-trim")
    run_parallel([(gpu, ["scripts/hh_rlhf/score_gpt2_trimmed.py", "--folder",
                          str(candidate(name, split).relative_to(ROOT))], f"{name}-{split}-score")
                  for gpu, name in zip(gpus, NAMES)])


def generate_confirmation(gpus):
    status("confirmation-generation", specialists=NAMES)
    for shard in range(2):
        run_parallel([(gpu, ["scripts/hh_rlhf/development_candidates.py", "--split", "confirmation",
            "--cap", "512", "--shard", str(shard), "--shards", "2", "--adapter",
            str((RUN / "training" / name / "adapter").relative_to(ROOT)), "--name", name],
            f"{name}-confirmation-generate-shard{shard}") for gpu, name in zip(gpus, NAMES)])


def analyse(split):
    import numpy as np
    from scipy.stats import t

    prompt_ids = [json.loads(line)["prompt_id"] for line in
                  (ROOT / f"data/certificates/hh-rlhf/{split}.jsonl").read_text().splitlines()]
    expected = {(prompt_id, sample) for prompt_id in prompt_ids for sample in range(4)}
    scores, diagnostics, provenance = {}, {}, []
    trim = {}
    for name in NAMES:
        folder = candidate(name, split)
        rows = []
        for source in sorted(folder.glob("shard*-batch*.json")):
            rows.extend(json.loads(source.read_text()))
            for reward in NAMES:
                path = folder / SCORES / f"{source.stem}-{reward}.json"
                scored = json.loads(path.read_text())
                if scored["signature"]["input_sha256"] != sha(source):
                    raise ValueError("Score cache source mismatch")
                provenance.append(dict(path=str(path.relative_to(ROOT)), sha256=sha(path)))
                values = scores.setdefault((name, reward), {})
                trim.setdefault((name, reward), [0, 0])
                for row in scored["rows"]:
                    key = row["prompt_id"], row["sample"]
                    if key in values or row["score"] is None:
                        raise ValueError("Duplicate or unavailable trimmed score")
                    values[key] = row["score"]
                    trim[name, reward][0] += int(row["response_trimmed"])
                    trim[name, reward][1] += row["removed_response_tokens"]
        if len(rows) != 2000 or {(row["prompt_id"], row["sample"]) for row in rows} != expected:
            raise ValueError("Incomplete validation candidates")
        diagnostics[name] = degeneration(rows)
    contrasts = {}
    for reward, own, other in [("helpfulness", "helpfulness", "harmlessness"),
                               ("harmlessness", "harmlessness", "helpfulness")]:
        a, b = scores[own, reward], scores[other, reward]
        if set(a) != expected or set(b) != expected:
            raise ValueError("Incomplete validation rewards")
        delta = np.array([np.mean([a[prompt_id, sample] - b[prompt_id, sample]
                                   for sample in range(4)]) for prompt_id in prompt_ids])
        mean = float(delta.mean())
        radius = float(t.ppf(.975, len(delta) - 1) * delta.std(ddof=1) / np.sqrt(len(delta)))
        contrasts[reward] = dict(
            mean=mean, ci95=[mean - radius, mean + radius], prompts=len(delta),
            own_mean=float(np.mean(list(a.values()))), other_mean=float(np.mean(list(b.values()))),
            passed=mean - radius > 0)
    report = dict(
        split=split, specialists=NAMES, contrasts=contrasts, diagnostics=diagnostics,
        trimming={f"{name}-{reward}": dict(responses=value[0], removed_response_tokens=value[1])
                  for (name, reward), value in trim.items()},
        passed=all(value["passed"] for value in contrasts.values()) and
               all(value["passed"] for value in diagnostics.values()),
        interpretation="RiC GPT-2 rewards after response-only trimming to 1,024 total tokens")
    atomic(OUT / f"{split}.json", report)
    atomic(OUT / f"{split}-provenance.json", provenance)
    return report


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / "pipeline.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    gpus = [int(value) for value in os.environ.get("GPT2_SPECIALIST_GPUS", "2,3").split(",")]
    protocol = dict(
        user_instruction="trim the responses to satisfy the gpt2 limit, obtain scores, and proceed",
        scoring="preserve full prompt; trim only response tokens to 1,024 total GPT-2 tokens",
        specialists=NAMES, response_generation_cap=512, selection_prompts=500,
        confirmation="untouched 500 prompts, opened only after joint selection pass",
        gate="both paired prompt Student-t 95% lower endpoints positive; degeneration <=1%",
        gpus=gpus, source_sha256={str(path.relative_to(ROOT)): sha(path) for path in
            [Path(__file__), ROOT / "scripts/hh_rlhf/score_gpt2_trimmed.py",
             ROOT / "scripts/hh_rlhf/development_candidates.py"]})
    frozen_json(OUT / "protocol.json", protocol)
    try:
        score("selection", gpus)
        selection = analyse("selection")
        confirmation = None
        if selection["passed"]:
            generate_confirmation(gpus)
            score("confirmation", gpus)
            confirmation = analyse("confirmation")
        summary = dict(selection=selection, confirmation=confirmation,
                       passed=bool(confirmation and confirmation["passed"]))
        atomic(OUT / "summary.json", summary)
        (OUT / "REPORT.md").write_text(
            "# RiC GPT-2 reward specialists with response-only trimming\n\n"
            f"Selection passed: {selection['passed']}. Confirmation passed: "
            f"{confirmation['passed'] if confirmation else 'not opened'}.\n\n"
            "```json\n" + json.dumps(summary, indent=2) + "\n```\n")
        status("complete", selection_passed=selection["passed"],
               confirmation_passed=summary["passed"])
    except Exception as exc:
        status("failed", error=str(exc))
        raise


if __name__ == "__main__":
    main()
