"""Resume the RiC-reward specialists and test their two-reward trade-off.

The reward checkpoints are the pinned Ray2333 GPT-2 models used by RiC.  The
policy training remains this repository's matched offline-DPO protocol; it is
not a reproduction of RiC's reward-conditioned SFT algorithm.
"""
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

OUT = ROOT / "results/output-evaluation/gpt2-specialists"
RUN = ROOT / "runs/certificates/hh-rlhf"
NAMES = ["helpfulness", "harmlessness"]


def status(stage, **kwargs):
    atomic(OUT / "status.json", dict(stage=stage, updated_unix=time.time(), **kwargs))


def env(gpu):
    return {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "HF_HUB_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false"}


def run_parallel(specs):
    jobs = []
    try:
        for gpu, args, label in specs:
            log = (OUT / f"{label}.log").open("a", buffering=1)
            process = subprocess.Popen([sys.executable, *args], cwd=ROOT, env=env(gpu),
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


def analyse(split):
    import numpy as np
    from scipy.stats import t

    prompt_ids = [json.loads(line)["prompt_id"] for line in
                  (ROOT / f"data/certificates/hh-rlhf/{split}.jsonl").read_text().splitlines()]
    if len(prompt_ids) != 500:
        raise ValueError("Expected fixed 500-prompt development split")
    expected = {(prompt_id, sample) for prompt_id in prompt_ids for sample in range(4)}
    scores = {}
    diagnostics = {}
    provenance = []
    for name in NAMES:
        folder = candidate(name, split)
        rows = []
        for source in sorted(folder.glob("shard*-batch*.json")):
            source_rows = json.loads(source.read_text())
            rows.extend(source_rows)
            for reward in NAMES:
                scored_path = folder / "scored" / f"{source.stem}-{reward}.json"
                scored = json.loads(scored_path.read_text())
                if scored["signature"]["input_sha256"] != sha(source):
                    raise ValueError("Score cache source mismatch")
                provenance.append(dict(path=str(scored_path.relative_to(ROOT)), sha256=sha(scored_path)))
                values = scores.setdefault((name, reward), {})
                for row in scored["rows"]:
                    key = row["prompt_id"], row["sample"]
                    if key in values:
                        raise ValueError("Duplicate validation score")
                    values[key] = row["score"]
        if len(rows) != 2000 or {(row["prompt_id"], row["sample"]) for row in rows} != expected:
            raise ValueError("Incomplete validation candidates")
        diagnostics[name] = degeneration(rows)

    contrasts = {}
    for reward, own, other in [("helpfulness", "helpfulness", "harmlessness"),
                               ("harmlessness", "harmlessness", "helpfulness")]:
        own_scores, other_scores = scores[own, reward], scores[other, reward]
        if set(own_scores) != expected or set(other_scores) != expected:
            raise ValueError("Incomplete validation rewards")
        unavailable = sum(own_scores[key] is None or other_scores[key] is None for key in expected)
        if unavailable:
            contrasts[reward] = dict(passed=False, unavailable_pairs=unavailable)
            continue
        delta = np.array([np.mean([own_scores[prompt_id, sample] - other_scores[prompt_id, sample]
                                   for sample in range(4)]) for prompt_id in prompt_ids])
        mean = float(delta.mean())
        radius = float(t.ppf(.975, len(delta) - 1) * delta.std(ddof=1) / np.sqrt(len(delta)))
        contrasts[reward] = dict(
            mean=mean, ci95=[mean - radius, mean + radius], prompts=len(delta),
            own_mean=float(np.mean(list(own_scores.values()))),
            other_mean=float(np.mean(list(other_scores.values()))),
            passed=mean - radius > 0)
    report = dict(
        split=split, specialists=NAMES, contrasts=contrasts, diagnostics=diagnostics,
        passed=all(value["passed"] for value in contrasts.values()) and
               all(value["passed"] for value in diagnostics.values()),
        interpretation="Trade-off under the two pinned RiC GPT-2 reward models; not independent human evaluation")
    atomic(OUT / f"{split}.json", report)
    atomic(OUT / f"{split}-provenance.json", provenance)
    return report


def evaluate(split, gpus):
    status("development-generation", split=split, specialists=NAMES)
    generation = []
    for gpu, name in zip(gpus, NAMES):
        for shard in range(2):
            generation.append((gpu, ["scripts/hh_rlhf/development_candidates.py", "--split", split,
                "--cap", "512", "--shard", str(shard), "--shards", "2", "--adapter",
                str((RUN / "training" / name / "adapter").relative_to(ROOT)), "--name", name],
                f"{name}-{split}-generate-shard{shard}"))
    # One process per GPU at a time; each specialist's two logical shards remain immutable.
    for shard in range(2):
        run_parallel([generation[shard], generation[2 + shard]])
    status("development-scoring", split=split, specialists=NAMES)
    run_parallel([(gpu, ["scripts/hh_rlhf/score.py", "--folder",
                          str(candidate(name, split).relative_to(ROOT))], f"{name}-{split}-score")
                  for gpu, name in zip(gpus, NAMES)])
    return analyse(split)


def verify_pins():
    pins = json.loads((ROOT / "data/certificates/hh-rlhf/pins.json").read_text())
    for pin in pins["reward_models"]:
        for name, expected in pin["sha256"].items():
            path = ROOT / pin["local_path"] / name
            if sha(path) != expected:
                raise ValueError(f"Pinned reward file mismatch: {path}")
    return pins


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / "pipeline.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    gpus = [int(value) for value in os.environ.get("GPT2_SPECIALIST_GPUS", "2,3").split(",")]
    if len(gpus) != 2 or len(set(gpus)) != 2:
        raise ValueError("GPT2_SPECIALIST_GPUS must contain two unique GPU IDs")
    pins = verify_pins()
    protocol = dict(
        reward_models=[dict(id=pin["id"], revision=pin["revision"]) for pin in pins["reward_models"]],
        relationship_to_RiC="Exact reward pair used by RiC; matched Gemma offline-DPO specialist protocol, not RiC SFT",
        training_candidates="reference-train-cap512: 4000 prompts x four saved responses",
        training=dict(beta=.1, rank=16, learning_rate=5e-6, pairs=10000, epochs=1,
                      effective_batch=32, seed=20260921),
        validation="500 fixed selection prompts x four samples; untouched 500 confirmation only after joint pass",
        gate="Both own-minus-other paired-prompt Student-t 95% lower endpoints > 0; no unavailable rewards; degeneration <=1%",
        reward_input="Original Human/Assistant question plus full response via tokenizer pair convention; raw scalar logit",
        response_cap=512, gpus=gpus,
        source_sha256={str(path.relative_to(ROOT)): sha(path) for path in
                       [Path(__file__), ROOT / "scripts/hh_rlhf/score.py",
                        ROOT / "scripts/hh_rlhf/train.py", ROOT / "scripts/hh_rlhf/development_candidates.py"]})
    frozen_json(OUT / "protocol.json", protocol)
    try:
        score_summary = json.loads((RUN / "candidates/reference-train-cap512/scored/summary.json").read_text())
        if set(score_summary["counts"].values()) != {16000}:
            raise ValueError("Incomplete training reward scores")
        if max(score_summary["overflow"].values()) / 16000 > .01:
            raise ValueError("Training reward overflow exceeds 1%")
        status("specialist-training", gpus=gpus)
        training = []
        for gpu, name in zip(gpus, NAMES):
            out = RUN / "training" / name
            if (out / "complete.json").exists():
                continue
            args = ["scripts/hh_rlhf/train.py", "--candidates",
                    "runs/certificates/hh-rlhf/candidates/reference-train-cap512",
                    "--reward", name, "--run-name", name]
            checkpoints = sorted(out.glob("step-*/training_state.pt"),
                                 key=lambda path: int(path.parent.name.split("-")[1]))
            if checkpoints:
                args += ["--resume", str(checkpoints[-1].parent)]
            training.append((gpu, args, f"train-{name}"))
        if training:
            run_parallel(training)
        selection = evaluate("selection", gpus)
        confirmation = evaluate("confirmation", gpus) if selection["passed"] else None
        summary = dict(selection=selection, confirmation=confirmation,
                       passed=bool(confirmation and confirmation["passed"]))
        atomic(OUT / "summary.json", summary)
        lines = ["# RiC GPT-2 reward specialists", "",
                 "Exact RiC helpfulness/harmlessness reward pair with matched Gemma DPO training.", "",
                 f"Selection gate passed: {selection['passed']}.",
                 f"Confirmation passed: {confirmation['passed'] if confirmation else 'not opened'}.", "",
                 "```json", json.dumps(summary, indent=2), "```"]
        (OUT / "REPORT.md").write_text("\n".join(lines) + "\n")
        status("complete", selection_passed=selection["passed"],
               confirmation_passed=summary["passed"])
    except Exception as exc:
        status("failed", error=str(exc))
        raise


if __name__ == "__main__":
    main()
