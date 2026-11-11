# Q1 MATH transfer pilot, version 2: forced boxed read-off

Written 2026-11-07, before any v2 generation. This note is part of the v2 manifest's design hashes.

## Why version 1 closed

The v1 feasibility run (8 problems × 8 proposals × 2 weights, cap 2048, commit `627befc`) failed the frozen gate: 90.6% of responses at w = 0.5 and 98.4% at w = 0.75 had no answer the grader could read, against a 25% limit. The screen was never released and no screen problem was generated.

The cause is not the mathematics. The base `gemma-4-E2B-it` in non-thinking mode ignores the `\boxed{}` instruction on MATH prompts (1 of 32 responses boxed on its own), and the adapters' GSM8K habit of ending with `#### <answer>` is conditional on the GSM8K instruction: 767 of 768 GSM8K responses end that way, 0 of 128 MATH responses do. The training data never rewarded a marker, so there was nothing to transfer. On the four short feasibility problems the prose answer was right every time the grader returned "invalid".

## What version 2 changes

**Forced read-off.** Each candidate is generated in two parts.

1. The body is sampled exactly as before: full-vocabulary local product, float64 normalisers, independent per-rollout random streams, no forced tokens (`harness/gemma_product.py` semantics, reimplemented in `harness/forced_readout.py`). It ends with a sampled EOS or at the cap.
2. The fixed suffix `\nFinal answer: $\boxed{` is then teacher-forced after the body (the body's EOS is scored, as before, but not fed), and the same product decodes **greedily** for at most 48 tokens or until EOS.

The read-off is a deterministic function of (prompt, body). It contributes nothing to log ρ, log q or log π, so the sequence-level target over bodies, the proposal, and the MH acceptance ratio are exactly those of v1, and MH and SIR still choose among identical candidates. The read-off exists so that the grader can read the policies' own final answer; it is stored separately from the body in every record (`readout` block: suffix, token ids, text, termination).

**Graded text** is body + suffix + read-off (`scripts/q1_math/records.py`, `graded_text`). The grader (`math-grader-v1`, unchanged) takes the last `\boxed{}`, which is the read-off unless its brace is never closed within 48 tokens; then the body is parsed as in v1 and an absent answer is invalid, as before. An empty box is invalid.

**Evidence.** On the four short v1 feasibility problems, every recorded body (8 per weight) was continued under the same product after a forced suffix, with sampling, cap 48:

| Forced suffix | Answer parsed | Correct | EOS right after the answer |
|---|---|---|---|
| `\n#### ` | 8/32 (w 0.5), 8/32 (w 0.75) | 8/32, 8/32 | 12/32, 10/32 |
| `\nFinal answer: $\boxed{` | 32/32, 32/32 | 32/32, 32/32 | 32/32, 32/32 |

With `####` the model treats the line as a Markdown heading and keeps writing, so the marker is not on the last line. With the open box it writes the answer it already derived, closes the brace and stops (e.g. `15}$`, `998001}$`, `[-1, 2]}$`, `364/729}$`). The GPU regression check of the v2 decoder against the recorded v1 bodies is in `results/q1-math/feasibility-v2/decoder-check.json`.

**Fresh feasibility cohort.** The v1 feasibility problems were spent on the failed gate and on the diagnostics above. `data/q1-math/feasibility-v2.jsonl` holds the next 8 problems in the frozen ordering (seed 20261107, after screen, replication and feasibility), built by `scripts/q1_math/prepare.py`, which re-verified every v1 file. Composition: Levels 2/3/4/5 = 1/1/2/4; Algebra 2, Counting & Probability 3, Intermediate Algebra 1, Number Theory 2; golds include two fractions and one union of intervals. Details in `data/q1-math/cohorts-v2.json`.

**New files and configurations.** `harness/forced_readout.py`, `scripts/q1_math/generate.py` (the generator named by the v2 configs), `experiments/q1-math/math-transfer-q1-v2.json`, `experiments/q1-math/math-transfer-q1-v2-feasibility.json`, `experiments/q1-math/PILOT-MANIFEST-v2.json`. Reports go to `results/q1-math/feasibility-v2/` and `paper-decoding/review-experiment-design/math-transfer-q1-v2/`. Raw records stay on the host under `runs/certificates/math-transfer-q1-v2*/`.

The shared decoder and generator (`harness/gemma_product.py`, `scripts/certificates/generate.py`, `scripts/certificates/common.py`) are byte-identical to v1: a paused HH-RLHF generation freezes their hashes and would refuse to resume if they changed. `scripts/certificates/run.py` is also unchanged; its launch snapshot copies the generator but not `harness/forced_readout.py`, whose hash is recorded in the v2 pilot manifest and in every per-shard generation manifest.

## What is unchanged from version 1

- Policies, weights (0.5 and 0.75), 64 fresh proposals per problem, seed 20261107, prompt template, thinking disabled.
- The screen cohort `data/q1-math/screen.jsonl`: untouched, never generated under v1. The replication cohort and MATH-500 remain reserved.
- The cap rule (1024/2048/4096 from the feasibility run; batch 64 or 32). The cap counts body tokens only; the suffix and read-off add at most 59 decoder steps per row.
- The feasibility gate: invalid answers above 25% at either weight withholds the screen; report and stop.
- Pools, integrated MH and SIR, the bound B = I·D, the 10,000-draw whole-problem bootstrap, the sampled-replay check and the frozen decision rule, all as recorded in the manifest.

## Expected cost

The feasibility run is 128 generations at cap 2048 (about 35 minutes on two H200s in v1). If the cap rule again gives 4096 with batch 32, the screen is 12,800 generations and about a day on two H200s. The read-off adds under 2% to the decoder steps.

## Reading the v2 feasibility report

`results/q1-math/feasibility-v2/feasibility.json` adds, per weight, `body_boxed_marker` (how often the body boxed on its own), `boxed_marker` (how often the graded text had a box, normally the read-off), `readout_cap_terminated` (read-offs that never closed the brace) and `mean_decode_steps`. The screen report adds the same body-versus-graded split to the diagnostics table.
