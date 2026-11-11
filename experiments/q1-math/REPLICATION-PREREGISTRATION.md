# Pre-registration: confirmatory ρ-aligned metric on the reserved MATH replication cohort

Frozen 2026-11-09, before any generation on the replication cohort. This document fixes the
endpoints, the primary cell, the success criterion and the interpretation. Nothing here may change
after the records exist. The run is `experiments/q1-math/math-transfer-q1-v2-replication.json`.

## Why

The MATH v2 screen (`review-experiment-design/math-transfer-q1-v2/REPORT.md`, decision stop,
reason alignment) found no accuracy gain of MH over SIR. The exploratory analysis of the same pools
(`math-transfer-q1-v2-exploratory/REPORT.md`) found that the weighted task reward, the trade-off the
composition is built to realise, is higher under MH than under SIR in all 12 cells, with 70–100% of
the shift coming from length. Those numbers are post hoc. This run tests the same contrast on 100
problems that have never been generated on, with the endpoint and cell fixed in advance.

## What stays identical to the screen

Base `models/llm-regularised/gemma-4-E2B-it`; adapters `binary1024-correct-beta0.1-r16` and
`brevity1024-short-beta0.1-r16`; prompt template, forced boxed read-off (suffix cap 48), grader
`harness/math_grader.py`; body cap 4096; batch 32; 64 proposals per problem per weight; accuracy
weights 0.5 and 0.75; budgets M ∈ {1, 2, 3, 5, 9, 17, 33}; integrated MH and SIR selection on
identical pools; paired whole-problem bootstrap with 10,000 draws. The frozen v2 manifest
(`PILOT-MANIFEST-v2.json`) must report no changed sources at launch. Only the cohort and the seed
change.

- Cohort: `data/q1-math/replication.jsonl`, 100 problems, SHA-256
  `de16a5772fde1ad8b9e7b812612e53e7d631811a8db425a4812d36f30fc7be44`, reserved since the v1 design
  and never generated on.
- Generation seed: 20261110 (the screen used 20261107), so the pools are fresh.
- Bootstrap seed for the pre-registered endpoints: 20261110.

## Endpoints

Let `correct ∈ {0, 1}` be the grader's verdict and `length` the body length in tokens, both as
recorded by the frozen analysis. All contrasts are integrated MH minus SIR on identical pools.

- **E1, primary.** Weighted task reward `r_w = w·correct + (1 − w)·(−length/1024)`, the scale the
  brevity specialist was trained on, at the primary cell **w = 0.5, M = 5**. Reported in units of
  1e-2 (accuracy counts 100 on this scale). Hypothesis: Δr > 0. The run **confirms** if the paired
  95% whole-problem bootstrap interval for Δr excludes 0 with a positive point estimate, and
  **fails to confirm** otherwise. The primary cell is the screen cell with the largest effect
  relative to its interval (screen: +0.321 [+0.242, +0.409]), chosen before any replication data.
- **E2, secondary, descriptive.** The same Δr in all 12 cells (w ∈ {0.5, 0.75} × M ∈ {2, 3, 5, 9,
  17, 33}) with pointwise intervals, the number of positive point estimates, and the number of
  intervals excluding 0. No multiplicity correction; these are not confirmatory.
- **E3, secondary, descriptive.** Δ of the usefulness-thresholded correctness
  `correct ∧ (length ≤ 1024)` in all 12 cells, in percentage points, with the fixed threshold
  1024 tokens (not the per-problem oracle median used in the exploratory analysis).
- **E4, consistency.** Whether the screen's primary-cell estimate (+0.321) lies inside the
  replication interval for E1, and the length and accuracy decomposition of Δr at the primary cell.
- The frozen screen analysis (`paper-decoding/scripts/q1_math_analysis.py`) is also run unchanged
  on the replication records and its decision rule is reported, so the accuracy null, B, the
  selection TV and Δlength are available for the new cohort. Its decision is not an endpoint here.

## Interpretation, fixed in advance

A confirmed E1 establishes that the ρ-aligned shift of MH over SIR has a reliable sign on fresh
problems. Its magnitude is small in reward units (the screen value is about 0.3% of the reward
range), so a confirmation does **not** establish a practical accuracy gain, and the response to the
referee will say so. A failed E1 means the exploratory finding did not replicate and the weighted
reward is dropped from the reply.

## Power

At the primary cell the screen's interval half-width is 0.083, so the standard error is about
0.043 on 100 problems. For an effect of the screen's size, 100 fresh problems give power above
0.99 at the 5% level (z ≈ 7.5). For an effect half that size the power is still above 0.95.

## Cost

12,800 generations at cap 4096, about 11.5 h on two H200s, one weight at a time, the same as the
screen. Raw records stay on the host under `runs/certificates/math-transfer-q1-v2-replication/`;
their per-weight digests go into the analysis provenance.

## Analysis

`paper-decoding/scripts/q1_math_replication_analysis.py` runs the frozen screen analysis on the
replication configuration and then computes E1–E4 from the resulting `analysis-cache.npz`, writing
`paper-decoding/review-experiment-design/math-transfer-q1-v2-replication/PREREGISTERED.md` and
`preregistered.json`. The script is committed before launch and pinned by the git revision that
`run.py` records in `results/certificates/math-transfer-q1-v2-replication/launches/*/execution.json`.
