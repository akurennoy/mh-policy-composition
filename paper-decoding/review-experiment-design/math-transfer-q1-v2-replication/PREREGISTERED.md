# Pre-registered replication endpoints: E1 CONFIRMED

Pre-registration: experiments/q1-math/REPLICATION-PREREGISTRATION.md. Data: experiments/q1-math/math-transfer-q1-v2-replication.json -> paper-decoding/review-experiment-design/math-transfer-q1-v2-replication/analysis-cache.npz (100 problems x 64 proposals per weight). All contrasts are integrated MH minus SIR on identical pools, as in the frozen screen analysis. Intervals are 95% paired whole-problem bootstrap percentile intervals, 10,000 draws, seed 20261110. Reward r_w = w*correct + (1-w)*(-tokens/1024), reported in units of 1e-2 (accuracy counts 100).

## Frozen screen analysis on this cohort (not an endpoint)

```
{
  "decision": "stop",
  "reason": "alignment"
}
```

## E1 (primary, w = 0.5, M = 5): CONFIRMED

Δr = +0.305 [+0.227, +0.388] (1e-2 units). Criterion: positive point estimate and 95% paired whole-problem bootstrap interval excluding 0.

## E2 (secondary, descriptive): Δr in all 12 cells

| w | M | Δr [95% CI] | w·Δcorrect | (1-w)·Δshort | Δ tokens [95% CI] |
|---:|---:|---|---:|---:|---|
| 0.5 | 2 | +0.159 [+0.121, +0.199] | +0.019 | +0.140 | -2.87 [-3.43, -2.33] |
| 0.5 | 3 | +0.256 [+0.198, +0.318] | +0.045 | +0.211 | -4.33 [-5.18, -3.50] |
| 0.5 | 5 | +0.305 [+0.227, +0.388] | +0.015 | +0.291 | -5.95 [-7.18, -4.76] |
| 0.5 | 9 | +0.364 [+0.252, +0.482] | +0.025 | +0.339 | -6.94 [-8.50, -5.45] |
| 0.5 | 17 | +0.361 [+0.216, +0.532] | +0.016 | +0.345 | -7.06 [-9.37, -4.96] |
| 0.5 | 33 | +0.225 [+0.002, +0.434] | -0.070 | +0.295 | -6.04 [-9.06, -3.12] |
| 0.75 | 2 | +0.159 [+0.109, +0.210] | +0.038 | +0.121 | -4.95 [-5.77, -4.16] |
| 0.75 | 3 | +0.236 [+0.154, +0.324] | +0.057 | +0.179 | -7.33 [-8.65, -6.07] |
| 0.75 | 5 | +0.292 [+0.193, +0.403] | +0.060 | +0.233 | -9.53 [-11.42, -7.79] |
| 0.75 | 9 | +0.336 [+0.229, +0.449] | +0.095 | +0.241 | -9.86 [-11.98, -7.88] |
| 0.75 | 17 | +0.362 [+0.230, +0.507] | +0.101 | +0.261 | -10.69 [-14.48, -7.14] |
| 0.75 | 33 | +0.354 [+0.159, +0.576] | +0.104 | +0.250 | -10.23 [-14.71, -6.28] |

Positive point estimates: 12/12; intervals excluding 0: 12/12 (above 0: 12). No multiplicity correction; descriptive only.

## E3 (secondary, descriptive): Δ of correct ∧ (tokens ≤ 1024), percentage points

| w | M | Δ useful (pp) [95% CI] | MH / SIR useful (%) |
|---:|---:|---|---|
| 0.5 | 2 | +0.127 [+0.068, +0.192] | 57.56 / 57.44 |
| 0.5 | 3 | +0.214 [+0.114, +0.321] | 58.62 / 58.40 |
| 0.5 | 5 | +0.298 [+0.135, +0.469] | 59.95 / 59.65 |
| 0.5 | 9 | +0.338 [+0.115, +0.554] | 61.08 / 60.74 |
| 0.5 | 17 | +0.365 [+0.095, +0.661] | 61.70 / 61.34 |
| 0.5 | 33 | -0.091 [-0.503, +0.289] | 60.71 / 60.80 |
| 0.75 | 2 | +0.138 [+0.070, +0.218] | 54.57 / 54.43 |
| 0.75 | 3 | +0.208 [+0.109, +0.324] | 55.53 / 55.32 |
| 0.75 | 5 | +0.379 [+0.187, +0.601] | 56.77 / 56.39 |
| 0.75 | 9 | +0.457 [+0.236, +0.715] | 57.86 / 57.41 |
| 0.75 | 17 | +0.465 [+0.250, +0.714] | 58.74 / 58.28 |
| 0.75 | 33 | +0.583 [+0.210, +1.048] | 59.28 / 58.69 |

Positive point estimates: 11/12; intervals above 0: 11/12.

## E4 (consistency with the screen)

Screen primary-cell estimate +0.321 lies inside the replication interval +0.305 [+0.227, +0.388]. Decomposition at the primary cell: accuracy part +0.015, length part +0.291; Δ tokens -5.95 [-7.18, -4.76].

## Interpretation (fixed in advance)

E1 is confirmed: the ρ-aligned shift of MH over SIR has a reliable sign on fresh problems. Its magnitude is small in reward units, so this does not establish a practical accuracy gain.

Provenance: preregistered.json.
