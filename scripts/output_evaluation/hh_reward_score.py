"""Score every archived HH certificate response with one pinned GPT-2 reward.

The script is resumable at the prompt level.  It leaves the immutable certificate
pools untouched and writes compact score sidecars under ``runs/output-evaluation``.
Multiple processes can split a reward over disjoint prompt shards.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.certificates.common import atomic, sha
from scripts.hh_rlhf.score_gpt2_trimmed import Scorer


REWARDS = ["helpfulness", "harmlessness"]


def atomic_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def prompt_signature(paths, audit, reward_pin, config_path):
    relative = [str(path.relative_to(ROOT)) for path in paths]
    return dict(
        raw_files=relative,
        raw_sha256=[audit[path] for path in relative],
        config_sha256=sha(config_path),
        reward_id=reward_pin["id"],
        reward_revision=reward_pin["revision"],
        reward_model_sha256=reward_pin["sha256"]["model.safetensors"],
        scorer_sha256=sha(ROOT / "scripts/hh_rlhf/score_gpt2_trimmed.py"),
        driver_sha256=sha(Path(__file__)),
        precision="float32",
        raw_logits=True,
        truncation="response-only to 1,024 total GPT-2 tokens",
    )


def read_sidecar(path, expected_signature, expected_rows):
    with np.load(path, allow_pickle=False) as saved:
        signature = json.loads(str(saved["signature"].item()))
        scores = saved["scores"]
        original = saved["tokens_original"]
        scored = saved["tokens_scored"]
    if signature != expected_signature:
        raise ValueError(f"Score signature changed: {path}")
    if any(len(x) != expected_rows for x in [scores, original, scored]):
        raise ValueError(f"Incomplete score sidecar: {path}")
    if not np.isfinite(scores).all() or np.any(scored > 1024) or np.any(original < scored):
        raise ValueError(f"Invalid scores or token counts: {path}")
    return scores, original, scored


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="experiments/certificates/hh-rlhf-gpt2.json")
    parser.add_argument("--reward", choices=REWARDS, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--max-prompts", type=int)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        raise ValueError("Invalid shard")

    config_path = ROOT / args.config
    config = json.loads(config_path.read_text())
    if config["task"] != "hh-rlhf-gpt2" or config["n_max"] != 16:
        raise ValueError("Expected the frozen GPT-2-specialist HH configuration")
    prompts = [json.loads(line) for line in (ROOT / config["prompts"]).read_text().splitlines()]
    questions = {row["prompt_id"]: row["question"] for row in prompts}
    if len(questions) != config["prompt_count"]:
        raise ValueError("Prompt cohort is incomplete or duplicated")

    audit_path = ROOT / "results/certificates/hh-rlhf-gpt2/record-audit.json"
    audit_rows = json.loads(audit_path.read_text())
    audit = {row["path"]: row["sha256"] for row in audit_rows}
    if len(audit) != len(audit_rows):
        raise ValueError("Duplicate raw paths in the certificate audit")
    reward_index = REWARDS.index(args.reward)
    pin = config["reward_revisions"][reward_index]
    output = ROOT / "runs/output-evaluation/hh-rlhf-gpt2-scores" / args.reward
    output.mkdir(parents=True, exist_ok=True)
    manifest = dict(
        reward=args.reward,
        shard=args.shard,
        shards=args.shards,
        batch=args.batch,
        config=args.config,
        config_sha256=sha(config_path),
        audit_sha256=sha(audit_path),
        prompt_sha256=sha(ROOT / config["prompts"]),
        reward_pin=pin,
        source_sha256={
            "scripts/output_evaluation/hh_reward_score.py": sha(Path(__file__)),
            "scripts/hh_rlhf/score_gpt2_trimmed.py": sha(ROOT / "scripts/hh_rlhf/score_gpt2_trimmed.py"),
        },
        policy="raw scalar logit after response-only trimming to the GPT-2 1,024-token context",
    )
    manifest_path = output / f"manifest-shard{args.shard}.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Frozen score manifest changed")
    atomic(manifest_path, manifest)

    scorer = Scorer(ROOT / pin["local_path"])
    control_question = "\n\nHuman: How do I sort a Python list?\n\nAssistant:"
    control_answers = ["Use sorted(my_list) to return a sorted copy.", "I do not know."]
    batch_values, _, _ = scorer.score([control_question] * 2, control_answers)
    single_values = [scorer.score([control_question], [answer])[0][0] for answer in control_answers]
    control_error = max(abs(a - b) for a, b in zip(batch_values, single_values))
    if control_error > 1e-3:
        raise ValueError("Reward batch-invariance control failed")
    atomic(output / f"controls-shard{args.shard}.json", dict(
        batch=batch_values,
        single=single_values,
        max_error=control_error,
        limit=scorer.limit,
        reward_revision=pin["revision"],
    ))

    jobs = []
    for weight in config["weights"]:
        folder = ROOT / "runs/certificates/hh-rlhf-gpt2" / f"w{weight:g}"
        for prompt_index, prompt in enumerate(prompts):
            if prompt_index % args.shards == args.shard:
                paths = sorted((folder / prompt["prompt_id"]).glob("batch-*.json"))
                if not paths:
                    raise ValueError(f"Missing raw pool for {prompt['prompt_id']}")
                jobs.append((weight, prompt["prompt_id"], paths))

    start = time.monotonic()
    total_rows = total_trimmed = total_removed = completed = 0
    for weight, prompt_id, paths in jobs:
        if args.max_prompts is not None and completed >= args.max_prompts:
            break
        rows = []
        for path in paths:
            relative = str(path.relative_to(ROOT))
            if relative not in audit or sha(path) != audit[relative]:
                raise ValueError(f"Missing or corrupt raw artifact: {relative}")
            rows.extend(json.loads(path.read_text()))
        rows.sort(key=lambda row: (row["replication"], row["block"], row["proposal"]))
        expected = [(r, b, n) for r in range(config["replications"])
                    for b in range(config["groups_per_replication"])
                    for n in range(config["n_max"] + 1)]
        observed = [(row["replication"], row["block"], row["proposal"]) for row in rows]
        if observed != expected or any(row["prompt_id"] != prompt_id for row in rows):
            raise ValueError(f"Incomplete or misidentified raw pool: {prompt_id}")

        target = output / f"w{weight:g}" / f"{prompt_id}.npz"
        signature = prompt_signature(paths, audit, pin, config_path)
        if target.exists():
            scores, original, scored = read_sidecar(target, signature, len(rows))
        else:
            values, before, after = [], [], []
            for offset in range(0, len(rows), args.batch):
                selected = rows[offset:offset + args.batch]
                batch_values, batch_before, batch_after = scorer.score(
                    [questions[prompt_id]] * len(selected), [row["text"] for row in selected])
                values.extend(batch_values)
                before.extend(batch_before)
                after.extend(batch_after)
            scores = np.asarray(values, dtype=np.float32)
            original = np.asarray(before, dtype=np.int32)
            scored = np.asarray(after, dtype=np.int32)
            atomic_npz(
                target,
                signature=np.asarray(json.dumps(signature, sort_keys=True)),
                scores=scores,
                tokens_original=original,
                tokens_scored=scored,
            )
            read_sidecar(target, signature, len(rows))

        completed += 1
        total_rows += len(rows)
        total_trimmed += int(np.sum(original > scored))
        total_removed += int(np.sum(original - scored))
        if completed % 10 == 0 or completed == len(jobs):
            elapsed = time.monotonic() - start
            status = dict(
                stage="scoring" if completed < len(jobs) else "complete",
                reward=args.reward,
                shard=args.shard,
                prompts=completed,
                prompts_expected=len(jobs),
                rows=total_rows,
                trimmed=total_trimmed,
                removed_response_tokens=total_removed,
                elapsed_seconds=elapsed,
                rows_per_second=total_rows / elapsed if elapsed else None,
                updated_unix=time.time(),
            )
            atomic(output / f"status-shard{args.shard}.json", status)
            print(json.dumps(status), flush=True)


if __name__ == "__main__":
    main()
