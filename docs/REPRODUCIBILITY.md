# Reproduction details

## Frozen data, randomness, and environments

Use the distributed splits rather than resampling. `data/llm-regularised/split-manifest.json` records the GSM8K specialist-training/validation split (seed 20260915). `data/certificates/gsm8k` contains the official 1,319-question test set and its provenance. `data/certificates/hh-rlhf` contains training, selection, confirmation and evaluation splits, public dataset revision, deduplication records and reward-model pins. Evaluation uses 1,319 HH prompts. Dataset content is public benchmark material and may contain offensive language.

Certificate configs fix seed 20260919, weights 0.25/0.5/0.75, four replications with two groups each, 17 proposals per group, and generation caps 1,024 (GSM8K) / 512 (HH). Compact caches retain actual group seeds and MH uniforms. Output bootstraps resample whole prompts, use 10,000 draws, and seeds 20260922 (GSM8K) / 20260924 (HH). Specialist validation uses the original 2,000-draw bootstrap seed 20260917; HH contrasts use paired prompt means and Student intervals. All further seed schedules are explicit in source/configuration and per-case records.

Enumerable policy RNG streams are `[20260720, configuration_index, replication]`, with 20 replications each for base/peaky/flat/short and 10 for long. Matched-budget simulations use `[20260916, configuration_index, policy_seed, budget, method_index, batch]`; instance and batch JSON files preserve these values. The tree config contains question IDs, context definitions, truncation parameters and seeds.

`requirements-cpu.lock` pins the replay environment. `requirements-gpu.lock` records the model experiment environment, including PyTorch, Transformers and PEFT. Hardware/dtype and generation settings are retained in task and profile manifests. Timing replay reproduces recorded aggregates, not fresh wall-clock measurements. Fresh GPU training can vary with hardware and kernels even with identical seeds.

## Fresh numerical replay

The default enumerable and tree jobs resume complete cases. To force computation, use a disposable unpacking of the ZIP:

* Move `results/enumerable-exact` elsewhere, then run `enumerable-exact`. This rebuilds all 90 policies and exact MH laws, and numerically integrates SIR laws with recorded quadrature diagnostics. Reference MH values are checked automatically.
* Move `results/llm-tree/pilot/evaluations` and `results/llm-tree/evaluation/evaluations` elsewhere, then run `tree-analysis` and `tree-presentation`. Keep the included prefix-logit caches in `runs/llm-tree`. This recomputes all numerical laws without model inference.
* Run `frontier-regenerate` (the manuscript uses `--k-max 6`, explicitly supplied by the entry point).
* For fresh matched-compute Monte Carlo, run `python paper-decoding/enumerable-follow-up/run_comparison.py --stage production --workers 2`, then the refinement driver and `matched-budget`. Read the driver's `--help` and frozen per-batch parameters when selecting subsets; the full simulation is substantially more expensive than aggregation. Full policy arrays are reconstructed from seeds and intentionally excluded from the release.

Certificate replay verifies the cache hash, every certificate field, and chronological MH acceptance against frozen references. Caches were extracted only after checking every source generation batch against the archived audit hashes. Output caches hold sufficient metrics and selection information to reproduce the paired bootstrap. They intentionally omit raw response texts. `python tools/compare_results.py output-evaluation/gsm8k/summary.json` compares regenerated JSON with its frozen reference (also supports HH and tree summary paths). Numerical tolerance is 1e-10; cross-platform summation can differ at machine precision.

## Added rebuttal analyses

The length/disagreement figure uses `paper-decoding/rebuttal-revision-2026-11-07/results/exact-length-check.json` and `results/rebuttal/spread-regimes.json`. Rebuild it with `python reproduce.py run length-grid-figure`. `python reproduce.py run length-grid-figure-check` rebuilds both plot layouts in temporary directories and checks the plotted values, spread labels, and saved geometry diagnostics. This uses exact finite-support results and does not run model inference.

The MATH appendix result can be reanalysed from the frozen summary cache with `python reproduce.py run math-replication-cache`. This recomputes the paired bootstrap endpoints from 100 problems and 64 saved proposal outcomes per weight. The jobs `math-screen-analysis`, `math-exploratory` and `math-replication-analysis` recompute the frozen analyses of the initial and reserved problems from the same kind of cache and compare them with the archived summaries. None of these jobs regenerates MATH responses; `experiments/q1-math/README.md` gives the generation commands. The included preregistration and provenance record define the endpoint and report the original generation-cache hashes.

## Fresh model generation and training

This path needs GPUs, access to the public base model, and substantially more compute than CPU replay. Start from another clean copy; do not confuse reference metadata with trained tensors. Install `requirements-gpu.lock` in a separate Python 3.12 environment. Download `google/gemma-4-E2B-it` at revision `3e22461f65e89153144f8adb70e3b8c2cc9845a7` using `scripts/llm_regularised_fetch_gemma.py`. HH reward-model IDs, revisions and hashes are in `data/certificates/hh-rlhf/pins.json` and `experiments/certificates/hh-rlhf-gpt2.json`; download these to their recorded relative paths using the provider client. Keep the included frozen data splits. Model hashes and original adapter metadata are in `external-artifacts.json` and `reference-metadata/`.

For GSM8K run `scripts/llm_regularised_binary_pipeline.py`, then `scripts/llm_regularised_brevity_variants.py`, then `scripts/llm_regularised_selected_validation.py`. These implement the cap-1,024 accuracy and continuous-brevity specialist training and expanded validation. They also preserve the earlier binary-brevity comparison. For HH first generate and score reference training candidates using the commands below, then run `scripts/hh_rlhf/gpt2_specialist_pipeline.py`, followed by `scripts/hh_rlhf/gpt2_trimmed_tradeoff.py` for response-only-trimmed selection and confirmation. The GSM8K pipelines use GPU slots 0 and 1. Set `GPT2_SPECIALIST_GPUS=0,1` for the HH pipelines (their historical default is slots 2 and 3); adjust scheduling without changing the numerical configuration. Review CLI options and recorded training manifests for resumed or partial runs.

After adapters exist, `python scripts/certificates/run.py --config experiments/certificates/gsm8k.json --gpus 2` generates GSM8K pools. The same runner accepts `experiments/certificates/hh-rlhf-gpt2.json`, which specifies the HH generator/analyser. Output replay without `--aggregate-only` rebuilds caches from fresh records; HH requires `scripts/output_evaluation/hh_reward_score.py` to score responses first. Serving scripts without `--summarize-only` perform fresh timing trials. For tree extraction follow `experiments/llm-tree/README.md`.

Exact replay from released caches is the primary low-cost reproduction route. No tensor downloads, expensive training or fresh serving measurements were performed as part of the release audit.

For a fresh HH training run, move `results/output-evaluation/gpt2-specialists` and `results/output-evaluation/gpt2-specialists-trimmed` aside first: their frozen source/protocol metadata describes the original run and must not be treated as a new-run sentinel. Keep copies for comparison. Then generate both original logical shards, preserving `--shards 2`:

```sh
CUDA_VISIBLE_DEVICES=0 python scripts/hh_rlhf/candidates.py --split train --cap 512 --shard 0 --shards 2
CUDA_VISIBLE_DEVICES=1 python scripts/hh_rlhf/candidates.py --split train --cap 512 --shard 1 --shards 2
CUDA_VISIBLE_DEVICES=0 python scripts/hh_rlhf/score.py --folder runs/certificates/hh-rlhf/candidates/reference-train-cap512
GPT2_SPECIALIST_GPUS=0,1 python scripts/hh_rlhf/gpt2_specialist_pipeline.py
GPT2_SPECIALIST_GPUS=0,1 python scripts/hh_rlhf/gpt2_trimmed_tradeoff.py
```
