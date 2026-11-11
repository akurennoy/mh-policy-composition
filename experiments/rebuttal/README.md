# Additional comparison experiments

These CPU analyses reproduce the new evidence in Corollary 1, Table 1,
Sections 4.1, 4.3 and 4.5, Appendices C and G, and the author responses. They use the
existing numerical caches and exactly specified synthetic policies. They do
not generate or score new model responses.

From the project or anonymous companion root, use the pinned CPU environment:

```sh
python scripts/rebuttal_analysis.py all --check
```

This recomputes all five analyses sequentially with one CPU thread and compares
them with the distributed results. To save a separate replay:

```sh
python scripts/rebuttal_analysis.py all --out results/rebuttal-replay
```

The script also accepts any individual job below. NumPy and SciPy are the only
third-party dependencies for these analyses. The anonymous companion exposes
the same verification as `python reproduce.py run rebuttal-comparisons`.

The merged revision adds a second command:

```sh
python scripts/rebuttal_followup.py all --check
```

It reproduces the reported SMC timing example and the fixed-variance control,
then checks the summary of the archived GSM8K alignment analysis. It also
relates the proposal spread of log weight to candidate budgets and coverage
floors, and applies both selection rules to a reward-tilted target. It runs
sequentially on one numerical thread. The companion entry point is
`python reproduce.py run rebuttal-followup`.

| Job | Output in `results/rebuttal/` | Evidence |
|---|---|---|
| `bounds` | `bounds.json`, `full-response-bounds.csv`, `comparison-table.tex` | All 30 simultaneous confidence intervals, event probability differences, and the Table 1 source |
| `length-grid` | `length-grid.json`, `length-disagreement-M9.csv` | The full 15-setting length and disagreement grid at 12 candidate budgets |
| `equal-error-budgets` | `equal-error-budgets.json`, `equal-error-budgets.csv` | Every integer budget from 1 through 129 in all 15 grid settings |
| `smc-coverage` | `smc-coverage.json` | Exact coverage lower bounds for the 23 archived matched-compute instances |
| `pool-diagnostics` | `pool-diagnostics.json` | Small-pool dispersion correlations and the HH helpfulness check on separate rollout groups |

Jobs in `rebuttal_followup.py` use the same output directory:

| Job | Output | Evidence |
|---|---|---|
| `alignment-summary` | `alignment-summary.json` | Conditional selection differences in pools with uniform correctness labels |
| `variance-control` | `variance-control.json` | Exact KL curves at every integer budget from 1 through 32 while log-weight variance is fixed |
| `timing-control` | `timing-control.json` | Exact MH and SIR TV, plus the eight-batch adaptive SMC experiment and direct-target sampling check |
| `spread-regimes` | `spread-regimes.json`, `spread-table.tex` | Proposal spread of log weight, coverage floors and minimum budgets at four TV tolerances for the 15 grid settings and the fixed-variance control, the per-prompt spread on both tasks, and the rows of the Appendix C.2 table |
| `reward-tilt` | `reward-tilt.json`, `reward-tilt-table.tex` | MH and SIR under a reward-tilted target on the recorded HH-RLHF candidates, and the rows of the Appendix G table |

## Confidence bounds on complete responses

The inputs are `results/certificates/{gsm8k,hh-rlhf-gpt2}/certificate-cache.npz`.
Their hashes are checked against `cache-provenance.json` before use. Each cache
has three weights, 1,319 prompts, eight groups and 17 responses per group.
Groups 1–4 provide 68 pilot responses per prompt and weight. Their empirical
75th percentile defines the upper-weight event, including equality. Groups
5–8 provide 5,276 independent evaluation pools per task, weight and budget.

The priority-selection integral computes conditional selection probabilities
for random-order MH. Its marginal over iid pools equals proposal-initialized
MH. It is not the conditional law of MH with a fixed candidate order. The
integrand is a polynomial of degree M−1, so the chosen Gauss–Legendre rule is
exact in exact arithmetic.

The bounded pool statistics estimate the event-probability difference and
the selected log-weight difference. Bernoulli-KL Chernoff inversion with a
union bound over 60 one-sided events gives joint 95% coverage across all 30
comparisons. The guarantee conditions on the fixed prompts, checkpoints and
independent pilot samples. It bounds the average KL advantage, not either
method's remaining error or a task-reward gain. The event difference is the
reduction in error for that event's target probability, not the full TV gap.

The `bounds` job also checks the corollary on exact finite laws, the bounded
statistic's entropy identity, and the priority representation against all
candidate permutations in small pools.

## Length, disagreement and equal-error budgets

The module family has N+1 possible weights for responses of length T=2N.
The grid uses T in {2, 8, 32, 128, 512}, disagreement in {0.5, 1, 1.5}, and
budgets in {1, 2, 3, 5, 9, 17, 33, 65, 129, 257, 513, 1025}. Weight-level
divergences equal full-response divergences in this family. SIR integration
is repeated at tighter tolerance and its numerical stability is recorded.
The equal-error job checks all integer budgets through 129 in every grid
setting, including the budgets immediately before the reported crossings.
A null minimum budget in JSON, or an empty CSV cell, means that the tolerance
was not reached by 129 candidates. These are candidate-count comparisons in
a synthetic family, not measurements of LLM latency.

## SMC comparison and pool diagnostics

The SMC job reconstructs each policy from the original configuration and seed
using `experiment.build`. It combines the exact quantity
`sum(max(p - 9*q, 0))` with the archived paired binned-TV comparisons. It does
not repeat the SMC simulations. The bound concerns full TV, whereas the
archived comparisons estimate binned TV. Their association is descriptive
and does not establish a universal rule for when SMC wins.
The CSV provenance hash normalizes line endings, which the anonymous exporter
also normalizes. The numerical fields are unchanged.

The dispersion check compares the sample standard deviation of log weight
in the first five responses of group 1 with the same statistic from all 119
responses in groups 2–8. Spearman correlations pool prompts and weights, with
within-weight correlations also reported. Neither sample certifies coverage.

The HH check reads `results/output-evaluation/hh-rlhf-gpt2/replay-cache.npz`
and verifies its provenance hash. It fits a prompt-centered linear relation
using local-output metrics from groups 1–4, then applies that fit to the
mean log-weight shift in groups 5–8. The contrast is MH at M=17 versus local
decoding on the same prompts. The residual intervals use 1,000 whole-prompt
bootstrap draws with seed 20261109. This is a descriptive check on separate
rollouts, not a theoretical prediction or validation on new prompts.

## Task alignment within GSM8K pools

`gsm8k-alignment.csv` contains the archived analysis of the same 1,319 prompts,
eight candidate pools per prompt and three composition weights. For each pool,
the analysis integrates the random-order MH and SIR selection probabilities.
It groups pools into all-correct, all-incorrect and mixed-correctness classes.
Conditional selection TV is half the sum of the absolute probability differences
within a pool. Summing it by class shows where selection can affect correctness.
This statistic is not the marginal TV between output laws or a bound on task gains.

The `alignment-summary` job checks that class counts and class-weighted means
agree with the full-pool summaries, then computes the fraction associated with
all-correct and all-incorrect pools. It also reports the fraction of pools in
those two classes, which ranges from 79% to 94% across the 15 settings. It does not reconstruct individual labels
from rounded aggregate accuracy. Rebuilding the CSV itself requires the archived
raw GSM8K responses and runs the original analysis:

```sh
python paper-decoding/scripts/review_task_alignment.py --root /path/to/experiment
```

That driver verifies the raw-file hashes, re-runs the frozen answer parser, and
checks its SIR metrics against the recorded replay. Raw response files are not
included in this compact release. The analysis is descriptive on the existing
test set, with pointwise whole-prompt bootstrap intervals for its task metrics.

## Fixed log-weight variance

Each module has a branch token and a label. Both specialists choose the agreement
branch with probability `a`. Labels are uniform there. On the other branch, the
specialists use opposing probabilities with geometric-product mass `b`.
For N modules, `rho = b**K` and `K ~ Binomial(N, 1-a)` under the local proposal.
The original fixed-target family has `a = b/(1+b)` and `b = 1/cosh(delta)`.

The control instead sets `a = 1/2` and `b = exp(-2*sqrt(C/N))`, where
`C = 4*log(0.6)**2`. Thus `Var_q(log rho) = C` for every N. We evaluate all integer
budgets from 1 through 32 at N in {16, 32, 64, 128, 256}. The minimum budgets for
KL at most 0.01 are 10, 10, 10, 11, 11 for MH and 17, 18, 18, 19, 19 for SIR.
The target varies in this control. It isolates accumulated weight variability
from length in this structured family, not in arbitrary language models.

## Timing of informative weights

The reported example uses N=7, a=0.5, b=0.3 and nine candidates or particles.
The early order emits each branch followed by its label. The delayed order emits
all branches before any labels. The joint proposal and target are unchanged up
to this permutation, as are the complete-response MH and SIR laws.

Adaptive SMC resamples multinomially when ESS is below half the particle count,
at nonterminal steps. All methods cost 9 times 14 conditional-policy evaluations.
The replay uses eight batches of 100,000 runs, in chunks of 10,000. It retains
the original seed sequences `[20261106, instance_index, 9, method_index, batch]`,
with instance indices 20 and 21 for the two orders, and method indices 5 for
adaptive SMC and 8 for direct target draws. The existing SMC implementation has
the same samples and random-number consumption as the instrumented production
implementation, as checked by `tests/test_smc_trace.py`.

We compute empirical TV over all 128 branch configurations. Labels are uniform
and do not influence decisions, so this equals full-response TV in law. Further
aggregation by the number of disagreement branches would lose information for
SMC. Empirical TV is biased upward. Direct target samples at the same sample size
have TV about 0.010 and are reported as a sampling check, not subtracted from the
SMC estimates. This controlled reversal does not establish the cause of the
separate peaky-instance exception in the original study.


## Weight spread and coverage floors

The `spread-regimes` job revisits the 15 grid settings at every integer budget
from 1 through 129. For each setting it records the proposal standard deviation
of the log weight, `|log b| * sqrt(N a (1-a))`, the exact MH and SIR TV errors,
and the coverage lower bound `sum(max(p - M*q, 0))`. No rule that returns one of M
independent candidates can have a smaller TV error, because its output law is
at most `M*q`. The job reports the smallest budgets at which MH, SIR and this
lower bound reach TV 0.05, 0.02, 0.01 and 0.005, and asserts that the 0.01 budgets
agree with `equal-error-budgets.json`. It also asserts that MH's error at nine
candidates increases with the spread across all 15 settings. The same
quantities are computed for the fixed-variance control, where the budgets for
TV at most 0.01 are 21, 23, 24, 24, 25 for MH and 94, 100, 103, 105, 106 for SIR.

The task rows read the certificate caches and report the per-prompt sample
standard deviation of log weight over all 136 recorded responses. The medians
are 1.38, 2.08 and 1.85 on GSM8K and 0.45, 0.61 and 0.47 on HH-RLHF, in
increasing order of the first weight. The grid budgets come from a binomial
weight law and do not transfer directly to these tasks. The task rows describe
the observed weights. They do not establish target coverage or a required budget.

## Reward-tilted target

The `reward-tilt` job reads `results/output-evaluation/hh-rlhf-gpt2/replay-cache.npz`
and verifies its provenance hash. For each prompt and weight, the first
responses of the eight independent groups form a pool of eight iid candidates
with their weighted reward-model scores. The target is proportional to the
local decoder times `exp(score/temperature)`, which is a different target from
the policy product and is covered by the general theorem. Both selection rules
are integrated over every subset of 3, 5 or 8 candidates. Intervals use 1,000
whole-prompt bootstrap draws. The expected score under MH exceeds that under
SIR in all 27 settings, as the weight ordering requires. The job also reports
the same contrast under the original product weights on the same pools.
Returning the highest-scoring candidate would give a higher raw score without
sampling from either target.

## Reserved MATH endpoint

Appendix G.3 reports a prespecified weighted accuracy and brevity endpoint on
100 reserved MATH problems. The score and primary setting were chosen using an
initial 100-problem screen, then fixed before the reserved results were
accessed. The companion includes the 100-problem, 64-proposal analysis cache,
the preregistration, provenance, and endpoint results. Replay the paired
whole-problem bootstrap without model inference with:

```sh
python paper-decoding/scripts/q1_math_replication_analysis.py \
  --cache paper-decoding/review-experiment-design/math-transfer-q1-v2-replication/analysis-cache.npz \
  --out results/rebuttal/math-replication-replay
```

The same directory holds the frozen analysis of the reserved problems, and
`paper-decoding/review-experiment-design/math-transfer-q1-v2/` and
`math-transfer-q1-v2-exploratory/` hold the initial screen and the exploratory
analyses that chose the score. Three further jobs recompute them from the
compact caches and compare every numeric field with the archived output:

```sh
python tools/replay_math_analysis.py --study screen
python tools/replay_math_analysis.py --study exploratory
python tools/replay_math_analysis.py --study replication
```

The replication job covers the accuracy columns of the Appendix G.3 table, the
mixed-pool fractions and the local-decoding comparison. These replays do not
regenerate responses. `experiments/q1-math/README.md` lists the generation
commands, cohorts and frozen design.
