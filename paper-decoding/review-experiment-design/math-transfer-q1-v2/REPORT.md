# Q1 MATH transfer screen: MH vs SIR on the existing accuracy/brevity policies

100 frozen MATH train development problems (data/q1-math/screen.jsonl), 64 fresh proposals per problem at accuracy weights 0.5, 0.75, cap 4096 on the body; each body is followed by the forced suffix '\nFinal answer: $\\boxed{' and a greedy read-off of at most 48 tokens, which is what the grader reads (the read-off is not scored in rho). Differences are integrated MH minus SIR on identical pools, in percentage points (pp), with 95% paired whole-problem bootstrap intervals (10,000 draws). Intervals are pointwise and exploratory; selecting a configuration from this grid does not make them confirmatory.

B is the mixed-pool selection-TV bound: |net| <= P + N <= B for these pools. It bounds the observed accuracy contrast; it is not an attainable gain, output TV or KL.

## Decision: stop

```
{
  "decision": "stop",
  "reason": "alignment"
}
```

Frozen rule: target +2.00 pp; no_opportunity if B_hi < target; nominate if net >= +1.00 pp, the Bonferroni-adjusted net_lo (12 screen cells) > 0 and net_hi >= target; stop_alignment if net_hi < target; otherwise inconclusive.

## w = 0.5

| M | net [95% CI] | B [95% CI] | P / N | mixed pools | MH / SIR accuracy | Δ length (tokens) | Δ invalid | class |
|---:|---|---|---|---:|---|---:|---:|---|
| 1 | +0.00 [+0.00, +0.00] | 0.00 [0.00, 0.00] | 0.00 / 0.00 | 0.000 | 82.36 / 82.36 | +0.00 | +0.00 | control |
| 2 | +0.03 [-0.02, +0.09] | 0.26 [0.16, 0.39] | 0.15 / 0.12 | 0.093 | 83.25 / 83.22 | -2.95 | -0.00 | no_opportunity |
| 3 | +0.03 [-0.03, +0.09] | 0.62 [0.40, 0.87] | 0.20 / 0.17 | 0.140 | 83.33 / 83.30 | -4.89 | -0.00 | no_opportunity |
| 5 | +0.05 [-0.05, +0.15] | 1.05 [0.71, 1.41] | 0.25 / 0.20 | 0.186 | 83.89 / 83.84 | -6.07 | +0.00 | no_opportunity |
| 9 | -0.03 [-0.22, +0.13] | 1.69 [1.20, 2.22] | 0.25 / 0.28 | 0.243 | 83.64 / 83.68 | -7.59 | -0.00 | stop_alignment |
| 17 | -0.05 [-0.26, +0.13] | 2.11 [1.52, 2.75] | 0.22 / 0.27 | 0.293 | 83.60 / 83.65 | -7.94 | +0.00 | stop_alignment |
| 33 | +0.11 [-0.17, +0.45] | 2.38 [1.65, 3.17] | 0.30 / 0.18 | 0.350 | 84.65 / 84.53 | -6.90 | +0.00 | stop_alignment |

## w = 0.75

| M | net [95% CI] | B [95% CI] | P / N | mixed pools | MH / SIR accuracy | Δ length (tokens) | Δ invalid | class |
|---:|---|---|---|---:|---|---:|---:|---|
| 1 | +0.00 [+0.00, +0.00] | 0.00 [0.00, 0.00] | 0.00 / 0.00 | 0.000 | 82.55 / 82.55 | +0.00 | +0.00 | control |
| 2 | +0.07 [+0.01, +0.15] | 0.31 [0.20, 0.43] | 0.19 / 0.12 | 0.093 | 83.58 / 83.51 | -5.18 | +0.00 | no_opportunity |
| 3 | +0.05 [-0.02, +0.13] | 0.72 [0.48, 0.98] | 0.23 / 0.19 | 0.144 | 83.63 / 83.59 | -7.58 | +0.00 | no_opportunity |
| 5 | +0.11 [+0.00, +0.21] | 1.23 [0.84, 1.63] | 0.27 / 0.17 | 0.193 | 83.93 / 83.82 | -10.37 | +0.00 | no_opportunity |
| 9 | -0.04 [-0.15, +0.07] | 1.89 [1.36, 2.47] | 0.24 / 0.28 | 0.254 | 83.44 / 83.47 | -11.16 | +0.00 | stop_alignment |
| 17 | -0.11 [-0.35, +0.10] | 2.17 [1.56, 2.83] | 0.21 / 0.33 | 0.300 | 83.33 / 83.44 | -10.96 | +0.00 | stop_alignment |
| 33 | -0.20 [-0.58, +0.12] | 2.30 [1.60, 3.05] | 0.18 / 0.38 | 0.350 | 83.39 / 83.59 | -10.22 | +0.00 | stop_alignment |

## Proposal diagnostics (per problem, then averaged)

| w | q accuracy | invalid | boxed marker (graded / body) | read-off capped | cap-terminated | mean body length | problems mixed at 64 | median log-rho SD | median ESS/64 | correct − incorrect log rho (mixed problems) | AUC |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0.5 | 82.4 [76.1, 88.3] | 0.0% | 100.0% / 14.8% | 0.5% | 1.0% | 1133 | 0.40 | 2.28 | 0.243 | +2.56 [+1.27, +3.95] | 0.667 [0.586, 0.742] |
| 0.75 | 82.5 [76.4, 88.4] | 0.0% | 100.0% / 12.9% | 1.2% | 2.2% | 1264 | 0.37 | 1.90 | 0.304 | +1.56 [+0.54, +2.63] | 0.635 [0.555, 0.709] |

## Sampled-replay consistency check

Conventional fixed-order MH (start at the first pool member) on the first problems of the cohort. Sampled minus integrated MH accuracy is expected to contain 0.

| w | M | sampled − integrated MH accuracy (pp) [95% CI] | contains 0 | sampled MH − SIR (pp) |
|---:|---:|---|---|---:|
| 0.5 | 5 | -1.04 [-2.05, -0.24] | no | -0.85 |
| 0.5 | 17 | +0.26 [-1.33, +1.76] | yes | +0.50 |
| 0.75 | 5 | -1.19 [-2.40, -0.17] | no | -0.95 |
| 0.75 | 17 | +0.85 [-0.85, +2.43] | yes | +1.17 |

## Cost and provenance

```
{
  "generated_body_tokens": {
    "0.5": 7249537,
    "0.75": 8087630
  },
  "decode_steps_including_readout": {
    "0.5": 7331828,
    "0.75": 8171850
  },
  "policy_evaluations_on_generated_tokens": {
    "0.5": 14663656,
    "0.75": 16343700
  },
  "charged_policy_evaluations": {
    "0.5": 22768448,
    "0.75": 25103744
  },
  "generation_seconds": {
    "0.5": 35624.04319108365,
    "0.75": 39211.70133661764
  },
  "load_and_grade_seconds": 1.683816319971811,
  "note": "Each M charges the same generated candidates to MH and SIR; grading is evaluation cost. Decode steps include the forced suffix and read-off when the design has one. Charged evaluations count batch rows stepped until the longest row in the batch ends."
}
```

Pilot sources changed since the manifest was frozen: none.
Hashes of inputs, records and sources: provenance.json. Per-problem contributions: problem-contributions.csv.
