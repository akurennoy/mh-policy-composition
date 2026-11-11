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
| 1 | +0.00 [+0.00, +0.00] | 0.00 [0.00, 0.00] | 0.00 / 0.00 | 0.000 | 79.94 / 79.94 | +0.00 | +0.00 | control |
| 2 | +0.04 [-0.01, +0.09] | 0.27 [0.18, 0.37] | 0.16 / 0.12 | 0.094 | 80.74 / 80.70 | -2.87 | +0.00 | no_opportunity |
| 3 | +0.09 [+0.02, +0.17] | 0.67 [0.46, 0.90] | 0.24 / 0.15 | 0.146 | 81.11 / 81.02 | -4.33 | +0.00 | no_opportunity |
| 5 | +0.03 [-0.08, +0.13] | 1.28 [0.91, 1.68] | 0.26 / 0.23 | 0.203 | 80.78 / 80.75 | -5.95 | +0.00 | no_opportunity |
| 9 | +0.05 [-0.13, +0.21] | 1.84 [1.36, 2.38] | 0.27 / 0.22 | 0.269 | 81.31 / 81.26 | -6.94 | +0.00 | stop_alignment |
| 17 | +0.03 [-0.17, +0.25] | 2.35 [1.70, 3.04] | 0.30 / 0.27 | 0.320 | 80.92 / 80.89 | -7.06 | +0.00 | stop_alignment |
| 33 | -0.14 [-0.52, +0.18] | 2.32 [1.62, 3.08] | 0.23 / 0.37 | 0.350 | 81.30 / 81.44 | -6.04 | +0.00 | stop_alignment |

## w = 0.75

| M | net [95% CI] | B [95% CI] | P / N | mixed pools | MH / SIR accuracy | Δ length (tokens) | Δ invalid | class |
|---:|---|---|---|---:|---|---:|---:|---|
| 1 | +0.00 [+0.00, +0.00] | 0.00 [0.00, 0.00] | 0.00 / 0.00 | 0.000 | 80.33 / 80.33 | +0.00 | +0.00 | control |
| 2 | +0.05 [-0.00, +0.11] | 0.29 [0.19, 0.41] | 0.17 / 0.12 | 0.093 | 81.59 / 81.54 | -4.95 | +0.00 | no_opportunity |
| 3 | +0.08 [-0.01, +0.17] | 0.75 [0.49, 1.04] | 0.26 / 0.19 | 0.144 | 82.11 / 82.04 | -7.33 | +0.00 | no_opportunity |
| 5 | +0.08 [-0.04, +0.21] | 1.33 [0.91, 1.80] | 0.30 / 0.22 | 0.191 | 82.12 / 82.04 | -9.53 | +0.00 | no_opportunity |
| 9 | +0.13 [+0.02, +0.25] | 1.65 [1.17, 2.19] | 0.32 / 0.19 | 0.239 | 82.60 / 82.48 | -9.86 | +0.00 | stop_alignment |
| 17 | +0.13 [+0.00, +0.28] | 2.12 [1.51, 2.78] | 0.30 / 0.17 | 0.300 | 82.81 / 82.68 | -10.69 | +0.00 | stop_alignment |
| 33 | +0.14 [-0.11, +0.41] | 2.01 [1.40, 2.66] | 0.28 / 0.14 | 0.350 | 83.85 / 83.71 | -10.23 | +0.00 | stop_alignment |

## Proposal diagnostics (per problem, then averaged)

| w | q accuracy | invalid | boxed marker (graded / body) | read-off capped | cap-terminated | mean body length | problems mixed at 64 | median log-rho SD | median ESS/64 | correct − incorrect log rho (mixed problems) | AUC |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0.5 | 79.9 [73.1, 86.3] | 0.0% | 100.0% / 16.9% | 1.0% | 1.5% | 1153 | 0.41 | 2.14 | 0.273 | +1.04 [-0.03, +2.08] | 0.577 [0.508, 0.643] |
| 0.75 | 80.3 [73.4, 86.7] | 0.0% | 100.0% / 14.9% | 1.2% | 2.4% | 1275 | 0.38 | 1.98 | 0.310 | +1.37 [+0.13, +2.76] | 0.607 [0.528, 0.681] |

## Sampled-replay consistency check

Conventional fixed-order MH (start at the first pool member) on the first problems of the cohort. Sampled minus integrated MH accuracy is expected to contain 0.

| w | M | sampled − integrated MH accuracy (pp) [95% CI] | contains 0 | sampled MH − SIR (pp) |
|---:|---:|---|---|---:|
| 0.5 | 5 | +0.28 [-0.05, +0.67] | yes | +0.23 |
| 0.5 | 17 | +1.31 [-1.72, +4.80] | yes | +0.92 |
| 0.75 | 5 | +0.26 [-0.33, +0.96] | yes | +0.49 |
| 0.75 | 17 | -0.38 [-1.73, +0.65] | yes | -0.21 |

## Cost and provenance

```
{
  "generated_body_tokens": {
    "0.5": 7382271,
    "0.75": 8159850
  },
  "decode_steps_including_readout": {
    "0.5": 7464693,
    "0.75": 8243084
  },
  "policy_evaluations_on_generated_tokens": {
    "0.5": 14929386,
    "0.75": 16486168
  },
  "charged_policy_evaluations": {
    "0.5": 22363712,
    "0.75": 24370112
  },
  "generation_seconds": {
    "0.5": 34488.529852949374,
    "0.75": 36952.35608316003
  },
  "load_and_grade_seconds": 1.6894254150101915,
  "note": "Each M charges the same generated candidates to MH and SIR; grading is evaluation cost. Decode steps include the forced suffix and read-off when the design has one. Charged evaluations count batch rows stepped until the longest row in the batch ends."
}
```

Pilot sources changed since the manifest was frozen: none.
Hashes of inputs, records and sources: provenance.json. Per-problem contributions: problem-contributions.csv.
