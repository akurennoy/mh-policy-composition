# MATH v2 screen: exploratory MH-vs-SIR analyses for the reviewer response

Post hoc analyses of the frozen screen pools (100 problems x 64 proposals, weights 0.5 and 0.75). Pools and the integrated MH/SIR selection laws are the ones used in the frozen report; the metrics below were chosen after that report was read, so every interval here is exploratory and pointwise (95% paired whole-problem bootstrap, 10,000 draws). They cannot change the frozen decision (stop, alignment).

## 1. Weighted task reward, MH minus SIR

r = w*correct + (1-w)*short. Units: 1e-2 of the reward (accuracy counts 100 on this scale).

### short = -tokens/1024

| w | M | Δ r [95% CI] | w·Δ correct | (1-w)·Δ short | Δ tokens [95% CI] |
|---:|---:|---|---:|---:|---|
| 0.5 | 2 | +0.160 [+0.123, +0.198] | +0.016 | +0.144 | -2.95 [-3.52, -2.40] |
| 0.5 | 3 | +0.253 [+0.201, +0.308] | +0.014 | +0.239 | -4.89 [-5.77, -4.04] |
| 0.5 | 5 | +0.321 [+0.242, +0.409] | +0.024 | +0.297 | -6.07 [-7.33, -4.94] |
| 0.5 | 9 | +0.353 [+0.232, +0.489] | -0.017 | +0.370 | -7.59 [-9.67, -5.79] |
| 0.5 | 17 | +0.362 [+0.244, +0.488] | -0.026 | +0.388 | -7.94 [-10.02, -6.04] |
| 0.5 | 33 | +0.394 [+0.208, +0.630] | +0.057 | +0.337 | -6.90 [-9.24, -4.77] |
| 0.75 | 2 | +0.177 [+0.124, +0.244] | +0.051 | +0.126 | -5.18 [-6.14, -4.31] |
| 0.75 | 3 | +0.219 [+0.158, +0.291] | +0.034 | +0.185 | -7.58 [-9.04, -6.28] |
| 0.75 | 5 | +0.332 [+0.242, +0.433] | +0.079 | +0.253 | -10.37 [-12.41, -8.49] |
| 0.75 | 9 | +0.245 [+0.139, +0.364] | -0.027 | +0.273 | -11.16 [-13.93, -8.75] |
| 0.75 | 17 | +0.182 [-0.015, +0.382] | -0.086 | +0.268 | -10.96 [-14.52, -7.95] |
| 0.75 | 33 | +0.099 [-0.214, +0.378] | -0.151 | +0.250 | -10.22 [-14.73, -6.61] |

### short = -tokens/4096

| w | M | Δ r [95% CI] | w·Δ correct | (1-w)·Δ short | Δ tokens [95% CI] |
|---:|---:|---|---:|---:|---|
| 0.5 | 2 | +0.052 [+0.027, +0.081] | +0.016 | +0.036 | -2.95 [-3.52, -2.40] |
| 0.5 | 3 | +0.074 [+0.042, +0.108] | +0.014 | +0.060 | -4.89 [-5.77, -4.04] |
| 0.5 | 5 | +0.099 [+0.045, +0.157] | +0.024 | +0.074 | -6.07 [-7.33, -4.94] |
| 0.5 | 9 | +0.076 [-0.021, +0.163] | -0.017 | +0.093 | -7.59 [-9.67, -5.79] |
| 0.5 | 17 | +0.071 [-0.026, +0.164] | -0.026 | +0.097 | -7.94 [-10.02, -6.04] |
| 0.5 | 33 | +0.141 [-0.003, +0.324] | +0.057 | +0.084 | -6.90 [-9.24, -4.77] |
| 0.75 | 2 | +0.082 [+0.037, +0.143] | +0.051 | +0.032 | -5.18 [-6.14, -4.31] |
| 0.75 | 3 | +0.081 [+0.029, +0.145] | +0.034 | +0.046 | -7.58 [-9.04, -6.28] |
| 0.75 | 5 | +0.142 [+0.064, +0.228] | +0.079 | +0.063 | -10.37 [-12.41, -8.49] |
| 0.75 | 9 | +0.041 [-0.047, +0.131] | -0.027 | +0.068 | -11.16 [-13.93, -8.75] |
| 0.75 | 17 | -0.019 [-0.195, +0.149] | -0.086 | +0.067 | -10.96 [-14.52, -7.95] |
| 0.75 | 33 | -0.088 [-0.376, +0.157] | -0.151 | +0.062 | -10.22 [-14.73, -6.61] |

## 2. Ceiling for a rho-aligned metric (oracle length threshold)

short_med = 1 if the response is at most the per-problem median length of its 64 proposals. The threshold uses the pool itself, so this is an upper envelope, not an endpoint. Argmax-rho minus SIR on the same metric shows how far a selection rule can move it. Units: percentage points.

| w | M | MH − SIR short_med | MH − SIR correct∧short_med | SIR short_med | argmax-rho − SIR short_med |
|---:|---:|---|---|---:|---|
| 0.5 | 2 | +0.720 [+0.593, +0.850] | +0.624 [+0.493, +0.762] | 63.6 | +2.414 [+1.839, +2.999] |
| 0.5 | 3 | +1.216 [+1.018, +1.411] | +1.047 [+0.836, +1.258] | 69.6 | +4.200 [+3.268, +5.125] |
| 0.5 | 5 | +1.433 [+1.178, +1.684] | +1.272 [+0.992, +1.554] | 74.3 | +6.112 [+4.546, +7.688] |
| 0.5 | 9 | +1.500 [+1.270, +1.727] | +1.292 [+0.989, +1.582] | 78.4 | +8.413 [+6.516, +10.275] |
| 0.5 | 17 | +1.139 [+0.890, +1.384] | +0.932 [+0.593, +1.242] | 79.5 | +9.514 [+6.128, +12.805] |
| 0.5 | 33 | +0.757 [+0.441, +1.038] | +0.741 [+0.335, +1.166] | 80.9 | +11.075 [+6.298, +15.514] |
| 0.75 | 2 | +1.121 [+0.969, +1.283] | +1.047 [+0.881, +1.223] | 64.3 | +3.413 [+2.756, +4.096] |
| 0.75 | 3 | +1.551 [+1.372, +1.732] | +1.368 [+1.158, +1.578] | 69.9 | +5.530 [+4.586, +6.498] |
| 0.75 | 5 | +1.865 [+1.636, +2.092] | +1.634 [+1.389, +1.883] | 76.2 | +8.153 [+6.724, +9.581] |
| 0.75 | 9 | +1.560 [+1.346, +1.762] | +1.275 [+1.041, +1.511] | 79.3 | +9.972 [+7.839, +12.194] |
| 0.75 | 17 | +1.119 [+0.926, +1.306] | +0.824 [+0.517, +1.108] | 81.5 | +12.193 [+9.339, +14.969] |
| 0.75 | 33 | +0.665 [+0.526, +0.806] | +0.328 [-0.082, +0.678] | 83.5 | +9.544 [+4.915, +13.684] |

## 3. Within-problem alignment of log rho

Spearman rank correlation across the 64 proposals of a problem, averaged over problems. Correctness uses only problems with mixed correctness.

| w | rho vs shortness | rho vs correctness (mixed problems) |
|---:|---:|---|
| 0.5 | +0.623 | +0.132 (40 problems) |
| 0.75 | +0.689 | +0.139 (37 problems) |

## 4. Constants of the convergence bound

Two per-prompt bounds on TV(MH_M, SIR_M): the triangle bound (1-Z)^(M-1) + sqrt(chi2/M)/2 (uniform ergodicity of the independence sampler plus the SIR Chebyshev bound) and the Theorem 1 route 2 TV(SIR_M, p*) <= sqrt(chi2/M). Z = E_q[rho] and chi2 = E_q[rho^2]/Z^2 - 1 are plug-in estimates from the 64 proposals (biased for small Z; descriptive only). Medians over problems, with the observed mean selection TV D from the frozen grid for comparison.

| w | median Z | median chi2 | M | median triangle bound | median Theorem-1 bound | observed mean D |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 0.0032 | 3.12 | 2 | 1.620 | 1.249 | 0.0419 |
| 0.5 | 0.0032 | 3.12 | 3 | 1.499 | 1.020 | 0.0585 |
| 0.5 | 0.0032 | 3.12 | 5 | 1.381 | 0.790 | 0.0678 |
| 0.5 | 0.0032 | 3.12 | 9 | 1.259 | 0.589 | 0.0688 |
| 0.5 | 0.0032 | 3.12 | 17 | 1.157 | 0.428 | 0.0618 |
| 0.5 | 0.0032 | 3.12 | 33 | 1.073 | 0.308 | 0.0505 |
| 0.75 | 0.0063 | 2.29 | 2 | 1.530 | 1.070 | 0.0462 |
| 0.75 | 0.0063 | 2.29 | 3 | 1.423 | 0.873 | 0.0611 |
| 0.75 | 0.0063 | 2.29 | 5 | 1.315 | 0.676 | 0.0688 |
| 0.75 | 0.0063 | 2.29 | 9 | 1.211 | 0.504 | 0.0660 |
| 0.75 | 0.0063 | 2.29 | 17 | 1.082 | 0.367 | 0.0559 |
| 0.75 | 0.0063 | 2.29 | 33 | 0.944 | 0.263 | 0.0431 |

Z is tiny on these prompts, so the geometric term is vacuous at M <= 33 and the triangle bound exceeds 1; the Theorem 1 route is finite but still an order of magnitude above the observed selection TV, which is at most 0.07. The bounds establish the limit; the exact per-pool selection TV is the quantity to report.

## 5. Sampled-replay check, computed exactly

The frozen report's replay runs conventional MH from the first pool member and compares it with the order-integrated MH law on the first 20 problems; at M = 5 both intervals excluded 0. Here the fixed-start law is computed exactly (no Monte Carlo). Fixed-start and order-integrated MH differ pool by pool and agree only in expectation over iid pools, so the check is informative on the whole cohort, not on 20 problems.

| w | M | max abs(permutation average − integrated law) | exact fixed-start − integrated, first 20 [95% CI] | same, all 100 [95% CI] |
|---:|---:|---:|---|---|
| 0.5 | 5 | 2.1e-15 | -0.869 [-1.795, -0.140] | -0.159 [-0.536, +0.215] |
| 0.5 | 17 | n/a (M! too large) | +0.352 [-1.355, +2.037] | -0.338 [-1.191, +0.435] |
| 0.75 | 5 | 2.1e-15 | -1.190 [-2.351, -0.209] | -0.355 [-0.782, +0.011] |
| 0.75 | 17 | n/a (M! too large) | +0.942 [-0.828, +2.534] | +0.390 [-0.480, +1.166] |

At M = 5 the integrated law equals the exact average over all 120 start orders, and the exact fixed-start gap on the first 20 problems reproduces the sampled values. On all 100 problems every interval contains 0 (w = 0.75 at M = 5 only just). The integrated MH numbers stand; the 20-problem check was underpowered for a quantity that is zero only on average over pools.

Provenance: results.json.
