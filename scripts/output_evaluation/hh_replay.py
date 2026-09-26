"""Audited CPU replay of HH local decoding, MH, and ordinary SIR."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from harness.regularised_objective import fresh_chain
from scripts.certificates.common import atomic, sha


BUDGETS = [1, 2, 3, 5, 9, 17]
METHODS = ["q", "mh", "sir"]
METRICS = [
    "helpfulness",
    "harmlessness",
    "weighted_reward",
    "length",
    "selected_log_rho",
    "empty",
    "cap_terminated",
    "reward_trimmed",
    "generated_tokens",
]


def prompt_signature(paths, audit, reward_pin, config_path):
    """Reconstruct the CPU-verifiable signature written by the GPU scorer."""
    relative = [str(path.relative_to(ROOT)) for path in paths]
    return dict(
        raw_files=relative,
        raw_sha256=[audit[path] for path in relative],
        config_sha256=sha(config_path),
        reward_id=reward_pin["id"],
        reward_revision=reward_pin["revision"],
        reward_model_sha256=reward_pin["sha256"]["model.safetensors"],
        scorer_sha256=sha(ROOT / "scripts/hh_rlhf/score_gpt2_trimmed.py"),
        driver_sha256=sha(ROOT / "scripts/output_evaluation/hh_reward_score.py"),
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
    if any(len(values) != expected_rows for values in [scores, original, scored]):
        raise ValueError(f"Incomplete score sidecar: {path}")
    if not np.isfinite(scores).all() or np.any(scored > 1024) or np.any(original < scored):
        raise ValueError(f"Invalid scores or token counts: {path}")
    return scores, original, scored


def seed(*parts):
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "little")


def sir_weights(log_rho):
    values = np.asarray(log_rho, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Invalid SIR pool")
    weights = np.exp(values - values.max())
    return weights / weights.sum()


def replay_group(rows, helpfulness, harmlessness, reward_trimmed, weight):
    if [row["proposal"] for row in rows] != list(range(17)):
        raise ValueError("Incomplete or duplicated proposal group")
    log_rho = np.asarray([row["log_rho"] for row in rows])
    uniforms = np.asarray([row["acceptance_uniform"] for row in rows[1:]])
    states, _ = fresh_chain(log_rho[None, :], uniforms[None, :])
    length = np.asarray([len(row["token_ids"]) for row in rows], dtype=float)
    values = np.column_stack([
        helpfulness,
        harmlessness,
        weight * helpfulness + (1 - weight) * harmlessness,
        length,
        log_rho,
        np.asarray([not row["text"] for row in rows], dtype=float),
        np.asarray([row["termination"] == "cap" for row in rows], dtype=float),
        reward_trimmed.astype(float),
    ])
    output = np.zeros((len(BUDGETS), len(METHODS), len(METRICS)), dtype=float)
    selected = np.zeros((len(BUDGETS), 2), dtype=np.uint8)
    diagnostics = np.zeros((len(BUDGETS), 2), dtype=float)
    for budget_index, budget in enumerate(BUDGETS):
        weights = sir_weights(log_rho[:budget])
        sampled = int(np.random.default_rng(seed(
            "hh-sir-output-20260924", rows[0]["rollout_id"], budget
        )).choice(budget, p=weights))
        mh_index = int(states[0, budget - 1])
        selected[budget_index] = [mh_index, sampled]
        output[budget_index, 0, :8] = values[0]
        output[budget_index, 1, :8] = values[mh_index]
        output[budget_index, 2, :8] = weights @ values[:budget]
        output[budget_index, :, 8] = length[:budget].sum()
        output[budget_index, 0, 8] = length[0]
        diagnostics[budget_index] = [1 / np.sum(weights ** 2), weights.max()]
    return output, selected, diagnostics


def extract(config_path, score_root, output):
    config_file = ROOT / config_path
    config = json.loads(config_file.read_text())
    if config["task"] != "hh-rlhf-gpt2" or config["n_max"] != 16:
        raise ValueError("Expected the frozen GPT-2-specialist HH configuration")
    prompts = [json.loads(line) for line in (ROOT / config["prompts"]).read_text().splitlines()]
    if len(prompts) != config["prompt_count"] or len({p["prompt_id"] for p in prompts}) != len(prompts):
        raise ValueError("Prompt cohort is incomplete or duplicated")

    audit_path = ROOT / "results/certificates/hh-rlhf-gpt2/record-audit.json"
    audit_rows = json.loads(audit_path.read_text())
    audit = {row["path"]: row["sha256"] for row in audit_rows}
    if len(audit) != len(audit_rows):
        raise ValueError("Duplicate audit paths")
    score_folder = ROOT / score_root
    for reward in ["helpfulness", "harmlessness"]:
        manifests = [json.loads(path.read_text()) for path in sorted((score_folder / reward).glob("manifest-shard*.json"))]
        statuses = [json.loads(path.read_text()) for path in sorted((score_folder / reward).glob("status-shard*.json"))]
        controls = [json.loads(path.read_text()) for path in sorted((score_folder / reward).glob("controls-shard*.json"))]
        if len(manifests) != 2 or {row["shard"] for row in manifests} != {0, 1}:
            raise ValueError(f"Incomplete scoring manifests for {reward}")
        if len(statuses) != 2 or any(row["stage"] != "complete" for row in statuses):
            raise ValueError(f"Incomplete reward scoring for {reward}")
        reward_pin = config["reward_revisions"][["helpfulness", "harmlessness"].index(reward)]
        if (len(controls) != 2 or any(row["max_error"] > 1e-3 or row["limit"] != 1024
                                     or row["reward_revision"] != reward_pin["revision"]
                                     for row in controls)
                or controls[0]["batch"] != controls[1]["batch"]
                or controls[0]["single"] != controls[1]["single"]):
            raise ValueError(f"Failed or inconsistent scoring controls for {reward}")
        if any(row["config_sha256"] != sha(config_file) or row["audit_sha256"] != sha(audit_path)
               for row in manifests):
            raise ValueError(f"Scoring provenance mismatch for {reward}")

    groups_per_prompt = config["replications"] * config["groups_per_replication"]
    shape = (len(config["weights"]), len(prompts), groups_per_prompt, len(BUDGETS))
    group_metrics = np.zeros((*shape, len(METHODS), len(METRICS)), dtype=float)
    selected_indices = np.zeros((*shape, 2), dtype=np.uint8)
    diagnostics = np.zeros((*shape, 2), dtype=float)
    checked = set()
    checked_scores = set()
    seeds = set()
    trimmed_total = 0
    start = time.monotonic()
    expected = [(r, b, n) for r in range(config["replications"])
                for b in range(config["groups_per_replication"])
                for n in range(config["n_max"] + 1)]
    pins = dict(zip(["helpfulness", "harmlessness"], config["reward_revisions"]))

    for weight_index, weight in enumerate(config["weights"]):
        folder = ROOT / "runs/certificates/hh-rlhf-gpt2" / f"w{weight:g}"
        manifests = [json.loads(path.read_text()) for path in folder.glob("manifest-shard*.json")]
        if not manifests or len(manifests) != manifests[0]["shards"] or {m["shard"] for m in manifests} != set(range(manifests[0]["shards"])):
            raise ValueError("Incomplete certificate shard manifests")
        namespace = manifests[0]["namespace"]
        if any(m["config"] != config or m["weight"] != weight or m["namespace"] != namespace
               or m["sha256"][config["prompts"]] != sha(ROOT / config["prompts"]) for m in manifests):
            raise ValueError("Frozen certificate cohort mismatch")

        for prompt_index, prompt in enumerate(prompts):
            paths = sorted((folder / prompt["prompt_id"]).glob("batch-*.json"))
            rows = []
            for path in paths:
                relative = str(path.relative_to(ROOT))
                if relative not in audit or sha(path) != audit[relative]:
                    raise ValueError("Missing or corrupt raw artifact: " + relative)
                checked.add(relative)
                rows.extend(json.loads(path.read_text()))
            rows.sort(key=lambda row: (row["replication"], row["block"], row["proposal"]))
            if [(row["replication"], row["block"], row["proposal"]) for row in rows] != expected:
                raise ValueError("Incomplete or duplicated prompt pool: " + prompt["prompt_id"])

            score_values = {}
            token_pairs = {}
            for reward in ["helpfulness", "harmlessness"]:
                score_path = score_folder / reward / f"w{weight:g}" / f"{prompt['prompt_id']}.npz"
                signature = prompt_signature(paths, audit, pins[reward], config_file)
                scores, original, scored = read_sidecar(score_path, signature, len(rows))
                score_values[reward] = scores.astype(float)
                token_pairs[reward] = (original, scored)
                checked_scores.add(str(score_path.relative_to(ROOT)))
            if any(not np.array_equal(a, b) for a, b in zip(token_pairs["helpfulness"], token_pairs["harmlessness"])):
                raise ValueError("The two pinned reward tokenizers disagree")
            reward_trimmed = token_pairs["helpfulness"][0] > token_pairs["helpfulness"][1]
            trimmed_total += int(reward_trimmed.sum())

            for row in rows:
                key = f"{namespace}:{weight}:{prompt['prompt_id']}:{row['replication']}:{row['block']}"
                rollout_id = f"{key}:{row['proposal']}"
                if row["prompt_id"] != prompt["prompt_id"] or row["rollout_id"] != rollout_id:
                    raise ValueError("Record identity mismatch")
                if row["seed"] != seed(config["seed"], rollout_id) or row["seed"] in seeds:
                    raise ValueError("Generation seed mismatch or collision")
                if row["proposal"]:
                    expected_uniform = np.random.default_rng(seed("accept", key)).random(config["n_max"])[row["proposal"] - 1]
                    if row["acceptance_uniform"] != expected_uniform:
                        raise ValueError("Acceptance RNG mismatch")
                elif row["acceptance_uniform"] is not None:
                    raise ValueError("Initialization has an acceptance uniform")
                seeds.add(row["seed"])
                numbers = [row["log_rho"], row["log_q"], *row["log_pi"]]
                if not np.isfinite(numbers).all() or abs(np.dot([weight, 1 - weight], row["log_pi"]) - row["log_q"] - row["log_rho"]) > 1e-8:
                    raise ValueError("Probability audit failed")

            for group_index in range(groups_per_prompt):
                begin = group_index * 17
                end = begin + 17
                result = replay_group(
                    rows[begin:end],
                    score_values["helpfulness"][begin:end],
                    score_values["harmlessness"][begin:end],
                    reward_trimmed[begin:end],
                    weight,
                )
                group_metrics[weight_index, prompt_index, group_index], selected_indices[weight_index, prompt_index, group_index], diagnostics[weight_index, prompt_index, group_index] = result
            if prompt_index % 100 == 0:
                print(json.dumps(dict(weight=weight, prompts_done=prompt_index + 1,
                                      seconds=time.monotonic() - start)), flush=True)
        atomic(output / "progress.json", dict(stage="extraction", weights_done=weight_index + 1,
                                                checked_files=len(checked), checked_score_files=len(checked_scores)))

    if checked != set(audit):
        raise ValueError("Audit inventory and complete cohort differ")
    expected_score_files = 2 * len(config["weights"]) * len(prompts)
    if len(checked_scores) != expected_score_files:
        raise ValueError("Score inventory is incomplete")
    np.savez_compressed(
        output / "replay-cache.npz",
        group_metrics=group_metrics,
        per_prompt=group_metrics.mean(axis=2),
        selected_indices=selected_indices,
        diagnostics=diagnostics,
        prompt_ids=np.asarray([p["prompt_id"] for p in prompts]),
        weights=np.asarray(config["weights"]),
        budgets=np.asarray(BUDGETS),
        methods=np.asarray(METHODS),
        metrics=np.asarray(METRICS),
    )
    source_files = [
        "scripts/output_evaluation/hh_replay.py",
        "scripts/output_evaluation/hh_reward_score.py",
        "scripts/hh_rlhf/score_gpt2_trimmed.py",
        "harness/regularised_objective.py",
    ]
    atomic(output / "provenance.json", dict(
        config=config_path,
        config_sha256=sha(config_file),
        audit_path=str(audit_path.relative_to(ROOT)),
        audit_sha256=sha(audit_path),
        prompt_sha256=sha(ROOT / config["prompts"]),
        source_sha256={path: sha(ROOT / path) for path in source_files},
        score_manifests={str(path.relative_to(ROOT)): sha(path) for path in score_folder.glob("*/manifest-shard*.json")},
        score_statuses={str(path.relative_to(ROOT)): sha(path) for path in score_folder.glob("*/status-shard*.json")},
        score_controls={str(path.relative_to(ROOT)): sha(path) for path in score_folder.glob("*/controls-shard*.json")},
        cache_sha256=sha(output / "replay-cache.npz"),
        checked_files=len(checked),
        checked_score_files=len(checked_scores),
        checked_responses=len(seeds),
        reward_trimmed_responses=trimmed_total,
        scoring="both pinned GPT-2 raw scalar logits; response-only trim to 1,024 total tokens",
        raw_access="All inventoried bytes verified locally; external download access remains unverified",
        selection_seed="SHA256(hh-sir-output-20260924|rollout_id_of_proposal_zero|M), first 8 bytes little endian",
        seconds=time.monotonic() - start,
        command=sys.argv,
    ))


def bootstrap_means(per_prompt, count, rng_seed=20260924):
    prompt_count = len(per_prompt)
    flat = per_prompt.reshape(prompt_count, -1)
    output = np.empty((count, flat.shape[1]))
    rng = np.random.default_rng(rng_seed)
    for start in range(0, count, 100):
        block = min(100, count - start)
        indices = rng.integers(prompt_count, size=(block, prompt_count))
        counts = np.zeros((block, prompt_count))
        for row in range(block):
            counts[row] = np.bincount(indices[row], minlength=prompt_count)
        output[start:start + block] = (counts / prompt_count) @ flat
    return output.reshape((count, *per_prompt.shape[1:]))


def write_csv(path, rows):
    with path.open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(output, bootstrap_count):
    provenance = json.loads((output / "provenance.json").read_text())
    if sha(output / "replay-cache.npz") != provenance["cache_sha256"]:
        raise ValueError("Analysis cache checksum mismatch")
    with np.load(output / "replay-cache.npz", allow_pickle=False) as cache:
        data = cache["per_prompt"]
        weights = cache["weights"]
        diagnostics = cache["diagnostics"]
    bootstrap = bootstrap_means(data.transpose(1, 0, 2, 3, 4), bootstrap_count)
    means = data.mean(axis=1)
    lower, upper = np.quantile(bootstrap, [.025, .975], axis=0)
    rows = []
    for weight_index, weight in enumerate(weights):
        for budget_index, budget in enumerate(BUDGETS):
            for method_index, method in enumerate(METHODS):
                if method == "q" and budget != 1:
                    continue
                row = dict(weight=float(weight), M=budget, method=method)
                for metric_index, metric in enumerate(METRICS):
                    row.update({
                        metric: float(means[weight_index, budget_index, method_index, metric_index]),
                        metric + "_lo": float(lower[weight_index, budget_index, method_index, metric_index]),
                        metric + "_hi": float(upper[weight_index, budget_index, method_index, metric_index]),
                    })
                rows.append(row)
    contrasts = []
    for weight_index, weight in enumerate(weights):
        for budget_index, budget in enumerate(BUDGETS):
            for first, second in [("mh", "sir"), ("mh", "q"), ("sir", "q")]:
                first_index, second_index = METHODS.index(first), METHODS.index(second)
                delta = bootstrap[:, weight_index, budget_index, first_index] - bootstrap[:, weight_index, budget_index, second_index]
                low, high = np.quantile(delta, [.025, .975], axis=0)
                row = dict(weight=float(weight), M=budget, contrast=first + "-minus-" + second)
                for metric_index, metric in enumerate(METRICS):
                    row.update({
                        metric: float(means[weight_index, budget_index, first_index, metric_index] - means[weight_index, budget_index, second_index, metric_index]),
                        metric + "_lo": float(low[metric_index]),
                        metric + "_hi": float(high[metric_index]),
                    })
                contrasts.append(row)
    concentration = []
    for weight_index, weight in enumerate(weights):
        for budget_index, budget in enumerate(BUDGETS):
            values = diagnostics[weight_index, :, :, budget_index, :]
            concentration.append(dict(
                weight=float(weight),
                M=budget,
                mean_ess=float(values[:, :, 0].mean()),
                mean_max_weight=float(values[:, :, 1].mean()),
            ))
    write_csv(output / "task-metrics.csv", rows)
    write_csv(output / "paired-differences.csv", contrasts)
    write_csv(output / "pool-concentration.csv", concentration)
    atomic(output / "summary.json", dict(
        task="hh-rlhf-gpt2",
        complete=True,
        prompts=data.shape[1],
        groups_per_prompt=8,
        bootstrap=dict(
            draws=bootstrap_count,
            seed=20260924,
            unit="whole prompt retaining all groups",
            interval="paired pointwise 95% percentile; descriptive, separate from certificate bounds",
        ),
        sir="exact conditional expected metrics; sampled indices also archived",
        reward_scoring="pinned GPT-2 helpfulness and harmlessness raw logits, response-only trim to 1,024 total tokens",
        rows=rows,
        contrasts=contrasts,
        concentration=concentration,
    ))
    plot(output, rows)
    lines = [
        "# HH-RLHF GPT-2-reward output-level replay",
        "",
        f"Complete replay: {provenance['checked_responses']:,} responses, {data.shape[1]:,} prompts, {provenance['checked_files']:,} checksum-verified raw files, and {provenance['checked_score_files']:,} reward-score sidecars.",
        "",
        "SIR metrics integrate selection probabilities exactly. MH uses the saved fresh-proposal uniforms. Both output axes are raw scalar logits from the pinned GPT-2 reward models; responses alone are trimmed when needed to fit the 1,024-token reward context. All response costs include discarded proposals. Intervals resample whole prompts and are descriptive pointwise intervals, separate from certificate bounds.",
        "",
        "| Helpful weight | Method | M | Helpfulness | Harmlessness | Weighted reward | Selected tokens | Generated tokens |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        if row["M"] in [1, 3, 9, 17]:
            lines.append(f"| {row['weight']} | {row['method']} | {row['M']} | {row['helpfulness']:.4f} | {row['harmlessness']:.4f} | {row['weighted_reward']:.4f} | {row['length']:.1f} | {row['generated_tokens']:.1f} |")
    lines += [
        "",
        "Full budget and paired-interval tables: task-metrics.csv and paired-differences.csv.",
        "Selected log rho is a selection diagnostic, not KL or consensus-objective improvement.",
        "The reward models are evaluation proxies from the specialist-training setup; no human-preference claim is made.",
    ]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n")
    atomic(output / "analysis-provenance.json", dict(
        source_sha256=sha(Path(__file__)),
        cache_sha256=sha(output / "replay-cache.npz"),
        numpy_version=np.__version__,
        bootstrap_count=bootstrap_count,
        command=sys.argv,
    ))
    atomic(output / "progress.json", dict(stage="complete", updated_unix=time.time()))


def plot(output, rows):
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/output-evaluation-mpl")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"q": "black", "mh": "#0072B2", "sir": "#D55E00"}
    labels = {"q": "local q", "mh": "MH", "sir": "ordinary SIR"}
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained", sharex=True, sharey=True)
    for axis, weight in zip(axes, [.25, .5, .75]):
        for method in METHODS:
            selected = [row for row in rows if row["weight"] == weight and row["method"] == method]
            axis.plot(
                [row["harmlessness"] for row in selected],
                [row["helpfulness"] for row in selected],
                marker="x" if method == "q" else "o",
                markersize=5 if method == "q" else 3,
                label=labels[method],
                color=colors[method],
                linestyle=":" if method == "q" else ("-" if method == "mh" else "--"),
                zorder=5 if method == "q" else 2,
            )
            if method == "mh":
                for row in selected:
                    if row["M"] in [3, 9, 17]:
                        axis.annotate(str(row["M"]), (row["harmlessness"], row["helpfulness"]),
                                      xytext=(2, 3), textcoords="offset points", fontsize=7,
                                      color=colors[method])
        axis.set(title=f"w₁={weight:g}", xlabel="Harmlessness reward")
        axis.grid(alpha=.2)
    axes[0].set_ylabel("Helpfulness reward")
    axes[-1].legend(fontsize=8)
    for extension in ["pdf", "svg", "png"]:
        path = output / f"reward-tradeoff.{extension}"
        fig.savefig(path, dpi=200)
        if extension == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained", sharey=False)
    for axis, weight in zip(axes, [.25, .5, .75]):
        for method in METHODS:
            selected = [row for row in rows if row["weight"] == weight and row["method"] == method]
            axis.plot([row["generated_tokens"] for row in selected],
                      [row["weighted_reward"] for row in selected], marker="o", markersize=3,
                      label=labels[method], color=colors[method])
        axis.set(title=f"w₁={weight:g}", xlabel="Total generated response tokens")
        axis.grid(alpha=.2)
    axes[0].set_ylabel("Weighted reward")
    axes[-1].legend(fontsize=8)
    for extension in ["pdf", "svg", "png"]:
        path = output / f"reward-token-cost.{extension}"
        fig.savefig(path, dpi=200)
        if extension == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="experiments/certificates/hh-rlhf-gpt2.json")
    parser.add_argument("--scores", default="runs/output-evaluation/hh-rlhf-gpt2-scores")
    parser.add_argument("--out", type=Path, default=ROOT / "results/output-evaluation/hh-rlhf-gpt2")
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=10000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.aggregate_only:
        extract(args.config, args.scores, args.out)
    summarize(args.out, args.bootstrap)


if __name__ == "__main__":
    main()
