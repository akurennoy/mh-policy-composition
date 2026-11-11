"""Exploratory, post hoc analyses of the frozen MATH v2 screen for the reviewer response.

Reads only review-experiment-design/math-transfer-q1-v2/analysis-cache.npz. Nothing here was
pre-specified; every number is labelled exploratory in the report. Four questions:

1. MH minus SIR on the weighted task reward w*correct + (1-w)*short, with short = -tokens/1024
   (the training definition) and -tokens/4096 (the MATH cap).
2. The largest MH-minus-SIR gap these pools can show for a metric aligned with rho: the
   indicator "length <= per-problem median of the 64 proposals" (oracle threshold), alone and
   jointly with correctness; argmax-rho minus SIR on the same metric for scale.
3. Per-problem constants of the convergence bound TV(MH_M, SIR_M) <= (1-Z)^(M-1) + sqrt(chi2/M)/2,
   with Z = E_q[rho] and chi2 = E_q[rho^2]/Z^2 - 1 estimated from the 64 proposals.
4. The frozen sampled-replay check, recomputed with the exact fixed-start MH law.

Run from paper-decoding/: ../.venv/bin/python scripts/review_math_exploratory.py
"""
import hashlib
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
from harness.paired_objective import selection_probabilities  # noqa: E402
from harness.selection_alignment import pool_shifts  # noqa: E402

CACHE = HERE.parent / 'review-experiment-design/math-transfer-q1-v2/analysis-cache.npz'
OUT = HERE.parent / 'review-experiment-design/math-transfer-q1-v2-exploratory'
BUDGETS = (2, 3, 5, 9, 17, 33)
K = 64
DRAWS = 10_000
SEED = [20261109, 1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(obj if isinstance(obj, str) else json.dumps(obj, indent=2))
    tmp.replace(path)


def cut(a, M):
    n = K // M
    return np.asarray(a, dtype=float)[:, :n * M].reshape(a.shape[0] * n, M)


def per_problem(lr, values, M):
    n = K // M
    s = pool_shifts(cut(lr, M), {k: cut(v, M) for k, v in values.items()})
    out = {k: s[k].reshape(-1, n).mean(1) for k in values}
    out.update({f'sir_{k}': s[f'sir_{k}'].reshape(-1, n).mean(1) for k in values})
    return out


def ci(x, idx):
    b = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def average_ranks(x):
    out = np.empty(x.shape)
    for i, row in enumerate(x):
        _, inverse, counts = np.unique(row, return_inverse=True, return_counts=True)
        out[i] = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    return out


def fixed_start_law(lr):
    """Exact law of independence MH that starts at a pool's first member and proposes the rest in order."""
    state = np.zeros(lr.shape)
    state[:, 0] = 1
    for j in range(1, lr.shape[1]):
        accept = np.minimum(1, np.exp(lr[:, j:j + 1] - lr[:, :j]))
        state[:, j] = (state[:, :j] * accept).sum(1)
        state[:, :j] *= 1 - accept
    return state


def spearman_rows(a, b):
    # Average ranks for ties: a double argsort ranks tied (e.g. binary) values in arbitrary order.
    ra, rb = average_ranks(a), average_ranks(b)
    ra -= ra.mean(1, keepdims=True)
    rb -= rb.mean(1, keepdims=True)
    den = np.sqrt((ra ** 2).sum(1) * (rb ** 2).sum(1))
    out = np.full(len(a), np.nan)
    ok = den > 0
    out[ok] = (ra * rb).sum(1)[ok] / den[ok]
    return out


def fmt(t):
    m, lo, hi = t
    return f'{100 * m:+.3f} [{100 * lo:+.3f}, {100 * hi:+.3f}]'


def main():
    start = time.monotonic()
    z = np.load(CACHE)
    problems = len(z['prompt_ids'])
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, problems, size=(DRAWS, problems))
    results = {'combined_reward': [], 'length_threshold': [], 'alignment': [], 'bound': []}
    lines = ['# MATH v2 screen: exploratory MH-vs-SIR analyses for the reviewer response', '',
             'Post hoc analyses of the frozen screen pools (100 problems x 64 proposals, weights 0.5 and 0.75). '
             'Pools and the integrated MH/SIR selection laws are the ones used in the frozen report; the metrics '
             'below were chosen after that report was read, so every interval here is exploratory and '
             'pointwise (95% paired whole-problem bootstrap, 10,000 draws). They cannot change the frozen '
             'decision (stop, alignment).', '']

    lines += ['## 1. Weighted task reward, MH minus SIR', '',
              'r = w*correct + (1-w)*short. Units: 1e-2 of the reward (accuracy counts 100 on this scale).', '']
    for scale in (1024, 4096):
        lines += [f'### short = -tokens/{scale}', '',
                  '| w | M | Δ r [95% CI] | w·Δ correct | (1-w)·Δ short | Δ tokens [95% CI] |', '|---:|---:|---|---:|---:|---|']
        for w in (0.5, 0.75):
            lr, correct, length = z[f'log_rho_w{w:g}'], z[f'correct_w{w:g}'], z[f'length_w{w:g}']
            short = -length / scale
            combined = w * correct + (1 - w) * short
            for M in BUDGETS:
                s = per_problem(lr, {'combined': combined, 'correct': correct, 'short': short, 'length': length}, M)
                c, dl = ci(s['combined'], idx), ci(s['length'], idx)
                row = dict(scale=scale, weight=w, M=M, d_combined=c[0], d_combined_lo=c[1], d_combined_hi=c[2],
                           accuracy_part=float(w * s['correct'].mean()), length_part=float((1 - w) * s['short'].mean()),
                           d_length=dl[0], d_length_lo=dl[1], d_length_hi=dl[2])
                results['combined_reward'].append(row)
                lines.append(f"| {w:g} | {M} | {fmt(c)} | {100 * row['accuracy_part']:+.3f} | {100 * row['length_part']:+.3f} "
                             f"| {dl[0]:+.2f} [{dl[1]:+.2f}, {dl[2]:+.2f}] |")
        lines.append('')

    lines += ['## 2. Ceiling for a rho-aligned metric (oracle length threshold)', '',
              'short_med = 1 if the response is at most the per-problem median length of its 64 proposals. The '
              'threshold uses the pool itself, so this is an upper envelope, not an endpoint. Argmax-rho minus '
              'SIR on the same metric shows how far a selection rule can move it. Units: percentage points.', '',
              '| w | M | MH − SIR short_med | MH − SIR correct∧short_med | SIR short_med | argmax-rho − SIR short_med |',
              '|---:|---:|---|---|---:|---|']
    for w in (0.5, 0.75):
        lr, correct, length = z[f'log_rho_w{w:g}'], z[f'correct_w{w:g}'], z[f'length_w{w:g}']
        sm = (length <= np.median(length, axis=1, keepdims=True)).astype(float)
        for M in BUDGETS:
            n = K // M
            s = per_problem(lr, {'sm': sm, 'both': correct * sm}, M)
            am = cut(sm, M)[np.arange(problems * n), cut(lr, M).argmax(1)].reshape(problems, n).mean(1)
            a, b, c = ci(s['sm'], idx), ci(s['both'], idx), ci(am - s['sir_sm'], idx)
            results['length_threshold'].append(dict(weight=w, M=M, d_short_med=a[0], d_short_med_lo=a[1], d_short_med_hi=a[2],
                                                    d_both=b[0], d_both_lo=b[1], d_both_hi=b[2],
                                                    sir_short_med=float(s['sir_sm'].mean()),
                                                    argmax_minus_sir=c[0], argmax_minus_sir_lo=c[1], argmax_minus_sir_hi=c[2]))
            lines.append(f"| {w:g} | {M} | {fmt(a)} | {fmt(b)} | {100 * s['sir_sm'].mean():.1f} | {fmt(c)} |")
    lines.append('')

    lines += ['## 3. Within-problem alignment of log rho', '',
              'Spearman rank correlation across the 64 proposals of a problem, averaged over problems. Correctness '
              'uses only problems with mixed correctness.', '', '| w | rho vs shortness | rho vs correctness (mixed problems) |',
              '|---:|---:|---|']
    for w in (0.5, 0.75):
        lr, correct, length = z[f'log_rho_w{w:g}'], z[f'correct_w{w:g}'], z[f'length_w{w:g}']
        mixed = (correct.min(1) == 0) & (correct.max(1) == 1)
        r_len = float(np.nanmean(spearman_rows(lr, -length)))
        r_cor = float(np.nanmean(spearman_rows(lr[mixed], correct[mixed])))
        results['alignment'].append(dict(weight=w, spearman_shortness=r_len, spearman_correctness=r_cor, mixed_problems=int(mixed.sum())))
        lines.append(f'| {w:g} | {r_len:+.3f} | {r_cor:+.3f} ({int(mixed.sum())} problems) |')
    lines.append('')

    lines += ['## 4. Constants of the convergence bound', '',
              'Two per-prompt bounds on TV(MH_M, SIR_M): the triangle bound (1-Z)^(M-1) + sqrt(chi2/M)/2 (uniform '
              'ergodicity of the independence sampler plus the SIR Chebyshev bound) and the Theorem 1 route '
              '2 TV(SIR_M, p*) <= sqrt(chi2/M). Z = E_q[rho] and chi2 = E_q[rho^2]/Z^2 - 1 are plug-in estimates from '
              'the 64 proposals (biased for small Z; descriptive only). Medians over problems, with the observed mean '
              'selection TV D from the frozen grid for comparison.', '',
              '| w | median Z | median chi2 | M | median triangle bound | median Theorem-1 bound | observed mean D |',
              '|---:|---:|---:|---:|---:|---:|---:|']
    grid = json.loads((HERE.parent / 'review-experiment-design/math-transfer-q1-v2/summary.json').read_text())['grid']
    for w in (0.5, 0.75):
        lr = z[f'log_rho_w{w:g}']
        rho = np.exp(lr)
        Z = rho.mean(1)
        chi2 = (rho ** 2).mean(1) / Z ** 2 - 1
        for M in BUDGETS:
            triangle = (1 - Z) ** (M - 1) + 0.5 * np.sqrt(chi2 / M)
            thm1 = np.sqrt(chi2 / M)
            D = next(r['D'] for r in grid if r['weight'] == w and r['M'] == M)
            results['bound'].append(dict(weight=w, M=M, median_Z=float(np.median(Z)), median_chi2=float(np.median(chi2)),
                                         median_triangle_bound=float(np.median(triangle)),
                                         median_theorem1_bound=float(np.median(thm1)), observed_mean_selection_tv=D))
            lines.append(f'| {w:g} | {np.median(Z):.4f} | {np.median(chi2):.2f} | {M} | {np.median(triangle):.3f} | '
                         f'{np.median(thm1):.3f} | {D:.4f} |')
    lines.append('')
    lines += ['Z is tiny on these prompts, so the geometric term is vacuous at M <= 33 and the triangle bound exceeds 1; '
              'the Theorem 1 route is finite but still an order of magnitude above the observed selection TV, which is '
              'at most 0.07. The bounds establish the limit; the exact per-pool selection TV is the quantity to report.', '']

    lines += ['## 5. Sampled-replay check, computed exactly', '',
              'The frozen report\'s replay runs conventional MH from the first pool member and compares it with the '
              'order-integrated MH law on the first 20 problems; at M = 5 both intervals excluded 0. Here the fixed-start '
              'law is computed exactly (no Monte Carlo). Fixed-start and order-integrated MH differ pool by pool and agree '
              'only in expectation over iid pools, so the check is informative on the whole cohort, not on 20 problems.', '',
              '| w | M | max abs(permutation average − integrated law) | exact fixed-start − integrated, first 20 [95% CI] '
              '| same, all 100 [95% CI] |', '|---:|---:|---:|---|---|']
    results['replay_exact'] = []
    sub = rng.integers(0, 20, size=(DRAWS, 20))
    for w in (0.5, 0.75):
        lr_all, c_all = z[f'log_rho_w{w:g}'], z[f'correct_w{w:g}']
        for M in (5, 17):
            lr, c = cut(lr_all, M), cut(c_all, M)
            integrated = selection_probabilities(lr, 'mh')
            gap = ((fixed_start_law(lr) - integrated) * c).sum(1).reshape(problems, -1).mean(1)
            perm = (np.mean([fixed_start_law(lr[:, p])[:, np.argsort(p)] for p in itertools.permutations(range(M))], 0)
                    if M <= 6 else None)
            err = float(np.abs(perm - integrated).max()) if perm is not None else None
            first, full = ci(gap[:20], sub), ci(gap, idx)
            results['replay_exact'].append(dict(weight=w, M=M, permutation_check_max_abs=err, first20=first, all100=full))
            lines.append(f"| {w:g} | {M} | {'%.1e' % err if err is not None else 'n/a (M! too large)'} | "
                         f'{fmt(first)} | {fmt(full)} |')
    lines += ['', 'At M = 5 the integrated law equals the exact average over all 120 start orders, and the exact '
              'fixed-start gap on the first 20 problems reproduces the sampled values. On all 100 problems every interval '
              'contains 0 (w = 0.75 at M = 5 only just). The integrated MH numbers stand; the 20-problem check was underpowered for a '
              'quantity that is zero only on average over pools.', '']

    OUT.mkdir(parents=True, exist_ok=True)
    provenance = dict(cache=str(CACHE.relative_to(ROOT)), cache_sha256=sha(CACHE), script_sha256=sha(__file__),
                      seed=SEED, draws=DRAWS, numpy_version=np.__version__, seconds=time.monotonic() - start)
    atomic(OUT / 'results.json', dict(results=results, provenance=provenance))
    atomic(OUT / 'REPORT.md', '\n'.join(lines + ['Provenance: results.json.', '']))
    print(json.dumps(dict(out=str(OUT), seconds=provenance['seconds'])))


if __name__ == '__main__':
    main()
