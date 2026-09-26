# Trained LLM continuation-tree results

Primary evaluation: 50 GSM8K test questions, two contexts, shared reference top 8 and horizon 4. All values are nats. Intervals in summary.csv bootstrap whole questions; certificate Monte Carlo uncertainty is separate.

| Context | Accuracy weight | Local KL | MH KL (M=9) | SIR KL (M=9) | Objective gap | Gap question SD | Mean certificate | MC SE | Unresolved / 50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| original | 0.25 | 0.0022715542 | 0.00010571445 | 0.00027182139 | 0.00016610694 | 0.0011494806 | 0.0016394217 | 8.27e-06 | 5 |
| original | 0.5 | 0.0012288991 | 0.00010973938 | 0.0001972259 | 8.7486522e-05 | 0.00060330459 | 0.00084348874 | 6.81e-06 | 5 |
| original | 0.75 | 0.00013649777 | 1.528643e-07 | 4.7521407e-06 | 4.5992764e-06 | 2.7672725e-05 | 0.00011576814 | 9.98e-07 | 8 |
| midpoint | 0.25 | 0.00088432898 | 1.105421e-11 | 1.0355826e-05 | 1.0355815e-05 | 3.5595292e-05 | 0.00078867329 | 5.42e-07 | 17 |
| midpoint | 0.5 | 0.0013083584 | 1.7146429e-11 | 1.4330153e-05 | 1.4330135e-05 | 6.5423428e-05 | 0.0011705835 | 8.34e-07 | 15 |
| midpoint | 0.75 | 0.00086020458 | 5.0228484e-14 | 9.3619651e-06 | 9.361965e-06 | 4.7762278e-05 | 0.000770115 | 4.79e-07 | 18 |

The target is the sequence product of separately masked and renormalized adapters. These are direct consensus-objective comparisons on short restricted continuations. DPO training does not establish an equivalence to the original reward objective. The observed ordering illustrates the theorem and does not measure its full-response objective gap.

Numerical resolution is 1e-10 nats; smaller gaps are unresolved. Full-distribution computations remove sampling and density-estimation error, while floating-point and quadrature errors remain controlled numerically. Certificate means use 100,000 IID pools and are not certified lower bounds.

Cached sensitivity results (top 8 at horizons 2 and 3, top 4 at horizon 4) are in summary.csv. Per-question results and retained mask masses are saved with the evaluation records. This short-horizon sweep does not test a long-response asymptotic theorem.
