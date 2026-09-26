"""One-H200 end-to-end serving profile for the HH local-product samplers."""
import argparse
import csv
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from harness.regularised_objective import fresh_chain
from scripts.certificates.common import atomic, sha
from scripts.output_evaluation.hh_replay import seed, sir_weights


WEIGHTS = [.25, .5, .75]
BUDGETS = [1, 3, 9]


def selection_times(samples, key):
    times = {}
    indices = {}
    log_rho = np.asarray([sample["log_rho"] for sample in samples])
    for method in ["q", "mh", "sir"]:
        start = time.perf_counter()
        if method == "q":
            index = 0
        elif method == "mh":
            uniforms = np.random.default_rng(seed("hh-profile-accept", key)).random(len(samples) - 1)
            index = int(fresh_chain(log_rho[None, :], uniforms[None, :])[0][0, -1])
        else:
            index = int(np.random.default_rng(seed("hh-profile-sir", key)).choice(
                len(samples), p=sir_weights(log_rho)))
        times[method] = time.perf_counter() - start
        indices[method] = index
    return times, indices


def summarize(output):
    records = [json.loads(path.read_text()) for path in sorted((output / "trials").glob("*.json"))]
    if len(records) != 432:
        raise ValueError(f"Incomplete profiling: {len(records)}/432 trials")
    manifests = {}
    environments = {}
    for weight in WEIGHTS:
        manifest_path = output / f"manifest-w{weight:g}.json"
        environment_path = output / f"environment-w{weight:g}.json"
        status_path = output / f"status-w{weight:g}.json"
        if not manifest_path.exists() or not environment_path.exists() or not status_path.exists():
            raise ValueError(f"Missing profile provenance for weight {weight}")
        status = json.loads(status_path.read_text())
        if status["stage"] != "complete" or status["trials"] != 144:
            raise ValueError(f"Incomplete profile worker for weight {weight}")
        manifests[str(weight)] = json.loads(manifest_path.read_text())
        environments[str(weight)] = json.loads(environment_path.read_text())
    rows = []
    for weight in WEIGHTS:
        for budget in BUDGETS:
            selected = [row for row in records if row["weight"] == weight and row["M"] == budget]
            if len(selected) != 48:
                raise ValueError("Incomplete profile stratum")
            for method in (["q", "mh", "sir"] if budget == 1 else ["mh", "sir"]):
                latency = np.asarray([
                    row["generation_seconds"] + row["selection_seconds"][method]
                    for row in selected
                ])
                rows.append(dict(
                    weight=weight,
                    M=budget,
                    method=method,
                    trials=len(selected),
                    mean_seconds=float(latency.mean()),
                    median_seconds=float(np.median(latency)),
                    p95_seconds=float(np.quantile(latency, .95)),
                    mean_generated_tokens=float(np.mean([row["generated_tokens"] for row in selected])),
                    mean_prompt_tokens=float(np.mean([row["prompt_tokens"] for row in selected])),
                    peak_allocated_gb=max(row["peak_allocated_gb"] for row in selected),
                    peak_reserved_gb=max(row["peak_reserved_gb"] for row in selected),
                ))
    with (output / "cost-table.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    atomic(output / "summary.json", dict(
        complete=True,
        trials=len(records),
        rows=rows,
        scope="one H200, one prompt/group per batch, two FP32 Gemma component policies, actual end-to-end generation plus selection; model loading and warm-up excluded",
        variability="timing repetition variability, not task uncertainty",
    ))
    atomic(output / "manifest.json", dict(weights=manifests, design="three independent weight shards"))
    atomic(output / "environment.json", dict(weights=environments))
    lines = [
        "# HH-RLHF one-GPU serving profile",
        "",
        "| Helpful weight | M | MH mean seconds | p95 | Generated tokens | Peak allocated GB |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        if row["method"] == "mh":
            lines.append(f"| {row['weight']} | {row['M']} | {row['mean_seconds']:.3f} | {row['p95_seconds']:.3f} | {row['mean_generated_tokens']:.1f} | {row['peak_allocated_gb']:.2f} |")
    lines += [
        "",
        "Full local/MH/SIR timing is in cost-table.csv. Selection reuses the same generated pool; both component policies are included in generation timing. Prompt token counts are recorded separately. This serving batch configuration differs from certificate throughput batches.",
    ]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n")
    atomic(output / "status.json", dict(stage="complete", trials=len(records), updated_unix=time.time()))


def run_weight(config_path, output, weight):
    import torch
    from scripts.hh_rlhf.certificate_generate import TaskProduct

    config_file = ROOT / config_path
    config = json.loads(config_file.read_text())
    if config["task"] != "hh-rlhf-gpt2" or weight not in config["weights"]:
        raise ValueError("Expected a configured GPT-2-specialist HH weight")
    prompts = [json.loads(line) for line in (ROOT / config["prompts"]).read_text().splitlines()]
    prompts = sorted(prompts, key=lambda prompt: seed("hh-profile-prompts-20260924", prompt["prompt_id"]))[:16]
    frozen = dict(
        config_sha256=sha(config_file),
        prompt_ids=[prompt["prompt_id"] for prompt in prompts],
        weight=weight,
        budgets=BUDGETS,
        repetitions=3,
        warmup="one full M=9 group for this weight, excluded from timings",
        source_sha256={path: sha(ROOT / path) for path in [
            "scripts/output_evaluation/hh_serving_profile.py",
            "scripts/output_evaluation/hh_replay.py",
            "scripts/hh_rlhf/certificate_generate.py",
            "harness/gemma_product.py",
            "harness/regularised_objective.py",
        ]},
        input_sha256={path: sha(ROOT / path) for path in [
            config["prompts"],
            *[str(Path(adapter) / "adapter_model.safetensors") for adapter in config["adapters"]],
        ]},
        dtype="float32",
        cap=config["cap"],
        rendering="preserved HH chat messages, reasoning disabled",
        sampling="full-support product, both component evaluations, no top-k or top-p",
        device=os.environ.get("CUDA_VISIBLE_DEVICES", "unset"),
    )
    manifest_path = output / f"manifest-w{weight:g}.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != frozen:
        raise ValueError("Frozen profile manifest changed")
    atomic(manifest_path, frozen)
    atomic(output / f"environment-w{weight:g}.json", dict(
        hardware=subprocess.check_output([
            "nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader"
        ], text=True),
        packages=sorted(f"{distribution.metadata['Name']}=={distribution.version}"
                        for distribution in importlib.metadata.distributions()),
        command=sys.argv,
    ))
    (output / "trials").mkdir(exist_ok=True)
    existing = list((output / "trials").glob(f"w{weight:g}-*.json"))
    if len(existing) == 144:
        return
    tick = time.perf_counter()
    decoder = TaskProduct(
        ROOT / config["base"],
        [ROOT / adapter for adapter in config["adapters"]],
        [weight, 1 - weight],
    )
    decoder.template = config["prompt_template"]
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - tick
    warm_start = time.perf_counter()
    decoder.generate(prompts[0]["messages"], [seed("hh-profile-warmup", weight, i) for i in range(9)], config["cap"])
    torch.cuda.synchronize()
    atomic(output / f"load-w{weight:g}.json", dict(
        load_seconds=load_seconds,
        warmup_seconds=time.perf_counter() - warm_start,
    ))
    for prompt in prompts:
        for budget in BUDGETS:
            for repetition in range(3):
                key = f"{weight}:{prompt['prompt_id']}:{budget}:{repetition}"
                path = output / "trials" / f"w{weight:g}-{prompt['prompt_id']}-m{budget}-r{repetition}.json"
                if path.exists():
                    continue
                generation_seeds = [seed("hh-profile-generation", key, i) for i in range(budget)]
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                tick = time.perf_counter()
                samples = decoder.generate(prompt["messages"], generation_seeds, config["cap"])
                torch.cuda.synchronize()
                generation_seconds = time.perf_counter() - tick
                times, indices = selection_times(samples, key)
                atomic(path, dict(
                    weight=weight,
                    prompt_id=prompt["prompt_id"],
                    M=budget,
                    repetition=repetition,
                    seeds=generation_seeds,
                    generation_seconds=generation_seconds,
                    selection_seconds=times,
                    selected_indices=indices,
                    generated_tokens=sum(len(sample["token_ids"]) for sample in samples),
                    prompt_tokens=len(decoder.prompt_ids(prompt["messages"])),
                    component_policies=2,
                    peak_allocated_gb=torch.cuda.max_memory_allocated() / 1e9,
                    peak_reserved_gb=torch.cuda.max_memory_reserved() / 1e9,
                    samples=samples,
                ))
                atomic(output / f"status-w{weight:g}.json", dict(
                    stage="profiling",
                    weight=weight,
                    M=budget,
                    trials=len(list((output / "trials").glob(f"w{weight:g}-*.json"))),
                    updated_unix=time.time(),
                ))
    del decoder
    torch.cuda.empty_cache()
    atomic(output / f"status-w{weight:g}.json", dict(stage="complete", weight=weight, trials=144,
                                                       updated_unix=time.time()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="experiments/certificates/hh-rlhf-gpt2.json")
    parser.add_argument("--out", type=Path, default=ROOT / "results/output-evaluation/hh-rlhf-gpt2/profile")
    parser.add_argument("--weight", type=float, choices=WEIGHTS)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        summarize(args.out)
        return
    if args.weight is None:
        for weight in WEIGHTS:
            run_weight(args.config, args.out, weight)
        summarize(args.out)
    else:
        run_weight(args.config, args.out, args.weight)


if __name__ == "__main__":
    main()
