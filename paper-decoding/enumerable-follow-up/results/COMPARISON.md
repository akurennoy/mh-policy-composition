# Regenerated matched-compute comparison

New run: policy seed 0 in each regime; eight independent batches of 1,000,000 returned responses per method. Entries are mean batch 32-bin TV ± across-batch SD. All rows are sampled. The target row is a descriptive sampling diagnostic, not a bias correction or universal significance threshold.

| Method | Base | Peaky | Long |
|---|---:|---:|---:|
| q (one decode) | 0.237765 ± 0.000509 | 0.515610 ± 0.000438 | 0.302427 ± 0.000483 |
| MH correction | 0.002506 ± 0.000254 | 0.037762 ± 0.000234 | 0.007596 ± 0.000217 |
| SIR | 0.030097 ± 0.000662 | 0.086999 ± 0.000639 | 0.042918 ± 0.000450 |
| Maximum-score selection | 0.472451 ± 0.000281 | 0.215438 ± 0.000708 | 0.412216 ± 0.000333 |
| SMC, every step | 0.052170 ± 0.000214 | 0.106350 ± 0.000501 | 0.068462 ± 0.000512 |
| SMC, adaptive | 0.030064 ± 0.000435 | 0.073574 ± 0.000481 | 0.043051 ± 0.000349 |
| Same-space replica exchange | 0.014634 ± 0.000438 | 0.109666 ± 0.000441 | 0.033324 ± 0.000480 |
| Length-space replica exchange | 0.010027 ± 0.000607 | 0.116224 ± 0.000608 | 0.053493 ± 0.000530 |
| Exact-target sampling diagnostic | 0.002161 ± 0.000292 | 0.001524 ± 0.000201 | 0.002184 ± 0.000249 |

All competing algorithms use nine full-sequence equivalents, including initialization. q uses one decode. Exact-target draws use the enumerable target only as evaluation machinery.

## Exact reference controls

| Policy | Regime | Exact binned TV | Exact full TV | Empirical minus exact binned TV |
|---|---|---:|---:|---:|
| q | base | 0.23771902 | 0.23777268 | +0.00004621 |
| mh | base | 0.00135445 | 0.00135508 | +0.00115185 |
| q | peaky | 0.51590887 | 0.51601635 | -0.00029907 |
| mh | peaky | 0.03761850 | 0.03767814 | +0.00014374 |
| q | long | 0.30241346 | 0.30261515 | +0.00001348 |
| mh | long | 0.00745518 | 0.00745605 | +0.00014095 |

## Scope of conclusions

The pairwise CSV gives pointwise t intervals and conservative seven-comparison Bonferroni intervals for MH against the seven other non-target rows within a fixed configuration/sample size. These quantify Monte Carlo uncertainty in empirical TVs, not unknown method-specific TV bias. Nested sample sizes share draws and are correlated. Policy-instance variability is reported separately. Full-state empirical TV is retained only as a diagnostic, particularly at T=10.

- base, seed 0: MH has lower sampled TV with a positive simultaneous difference bound against q, sir, max_rho, smc_every, smc_adaptive, same_space_re, length_space_re. This is conditional on this instance and sample size.
- peaky, seed 0: MH has lower sampled TV with a positive simultaneous difference bound against q, sir, max_rho, smc_every, smc_adaptive, same_space_re, length_space_re. This is conditional on this instance and sample size.
- long, seed 0: MH has lower sampled TV with a positive simultaneous difference bound against q, sir, max_rho, smc_every, smc_adaptive, same_space_re, length_space_re. This is conditional on this instance and sample size.
- base policy sensitivity: at least one point-estimate reversal against MH occurs for same_space_re, length_space_re. See per-instance differences and their Monte Carlo intervals before interpreting small reversals.
- peaky policy sensitivity: at least one point-estimate reversal against MH occurs for smc_adaptive, length_space_re. See per-instance differences and their Monte Carlo intervals before interpreting small reversals.
- long policy sensitivity: at least one point-estimate reversal against MH occurs for none of the tested methods. See per-instance differences and their Monte Carlo intervals before interpreting small reversals.

## Diagnostic extension

The base-seed-5 apparent same-space-RE advantage at 100,000 samples shrinks at 1,000,000 samples: MH minus RE = +0.0000223, pointwise 95% CI [-0.0003776, +0.0004221]. Thus that ordering is unresolved. This extension was selected after the primary analysis and is not an additional confirmatory claim; no sampler settings changed.
