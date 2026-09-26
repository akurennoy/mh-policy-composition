"""CPU validation for LLM-REGULARISED-OBJECTIVE-EXPERIMENT.md.

Run with Python + numpy + matplotlib; never loads or downloads a model.
Coverage is pointwise; non-primary iterations are exploratory.
"""
import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import experiment as E
from harness.regularised_objective import RatioRecursion, fresh_chain, contributions, bootstrap

ITERATIONS = [0, 1, 2, 4, 8, 16]


def exact(prob):
    parts = E.sorted_kernel_parts(prob)
    order, u, q, rej = parts
    mu = q.copy()
    rec = RatioRecursion(u, u, masses=q)
    baseline = np.sum(q * (prob['logptilde'][order] - np.log(q)))
    curve, error = [], 0.0
    for n in range(17):
        scalar = np.sum(q * np.exp(rec.queries()) * (u - rec.queries())) - np.dot(q, u)
        # Full-state objective: E[log ptilde] + entropy(mu).
        direct = np.dot(mu, prob['logptilde'][order] - np.log(mu)) - baseline
        error = max(error, abs(scalar - direct), np.max(np.abs(mu - q * np.exp(rec.queries()))))
        if n in ITERATIONS:
            curve.append(direct)
        if n < 16:
            mu = E.mh_step_sorted(mu, q, u, rej)
            rec.step()
    assert error < 1e-10, error
    return np.array(curve), float(error)


def controls():
    E.dense_check()
    rng = np.random.default_rng(711)
    # Direct pairwise recursion, ties, near ties, extreme and out-of-range queries.
    for u in [np.array([-3., -3., -1., 0.]), np.array([-10000., -1000., 0.]), np.array([-1e-13, 0., 0.])]:
        x = np.r_[u, u.min()-100, u.max()+100]
        rec = RatioRecursion(u, x)
        f, g = np.ones(len(u)), np.ones(len(x))
        for _ in range(16):
            def update(z, old):
                rejection = (-np.expm1(np.minimum(0, u[None, :] - z[:, None]))).mean(1)
                incoming = (f[None, :] * np.exp(np.minimum(0, z[:, None] - u[None, :]))).mean(1)
                return old * rejection + incoming
            f, g = update(u, f), update(x, g)
            rec.step()
            np.testing.assert_allclose(np.exp(rec.queries()), g, rtol=2e-11, atol=1e-12)
    blocks = np.zeros((128, 17))
    states, acc = fresh_chain(blocks, rng.random((128, 16)))
    assert acc.all() and np.all(states == np.arange(17))
    np.testing.assert_allclose(contributions(np.zeros(256), blocks, ITERATIONS), 0, atol=1e-13)
    # Endpoint policy controls use the actual policy construction.
    for weights in ([1., 0.], [0., 1.]):
        p = E.build(dict(V=3, T=3, M=2, alpha=.5), rng, w_fixed=weights)
        np.testing.assert_allclose(exact(p)[0], 0, atol=1e-12)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=ROOT/'results/llm-regularised-validation')
    ap.add_argument('--trials', type=int, default=20)
    ap.add_argument('--bootstrap', type=int, default=100)
    ap.add_argument('--prompts', type=int, default=2)
    ap.add_argument('--replications', type=int, default=4)
    ap.add_argument('--seed', type=int, default=20260915)
    args = ap.parse_args()
    start = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    controls()
    rows, exact_errors = [], {}
    for ci, name in enumerate(['base', 'peaky', 'long']):
        cfg = next(c for c in E.CONFIGS if c['name'] == name)
        problems = [E.build(cfg, np.random.default_rng(100+p)) for p in range(args.prompts)]
        truth_and_error = [exact(p) for p in problems]
        truth = np.mean([v[0] for v in truth_and_error], axis=0)
        exact_errors[name] = max(v[1] for v in truth_and_error)
        cdfs = [np.cumsum(p['q']) for p in problems]
        for trial in range(args.trials):
            records = []
            raw = {}
            for p, (prob, cdf) in enumerate(zip(problems, cdfs)):
                reps = []
                for rep in range(args.replications):
                    rng = np.random.default_rng([args.seed, ci, trial, p, rep])
                    def draw(shape):
                        return prob['lrho'][np.minimum(np.searchsorted(cdf, rng.random(shape)), len(cdf)-1)]
                    fit, blocks = draw(2048), draw((128, 17))
                    uniforms = rng.random((128, 16))
                    states, accepts = fresh_chain(blocks, uniforms)
                    chain = np.take_along_axis(blocks, states, axis=1)
                    reps.append((fit, chain))
                    for key, value in dict(fit=fit, blocks=blocks, uniforms=uniforms, states=states, accepts=accepts).items():
                        raw[f'p{p}_r{rep}_{key}'] = value
                records.append(reps)
            np.savez_compressed(args.out/f'{name}-trial-{trial:03d}.npz', **raw)
            # Shared independent evaluation blocks and nested fitting draws isolate sensitivities.
            for rfit, m in [(256, 32), (512, 32), (1024, 32), (2048, 32), (256, 128), (2048, 128)]:
                subset = [[(f[:rfit], c[:m]) for f, c in reps] for reps in records]
                individual = np.array([[contributions(f, c, ITERATIONS).mean(0) for f, c in reps] for reps in subset])
                estimate = individual.mean(axis=(0, 1))
                boot = bootstrap(subset, ITERATIONS, args.bootstrap, np.random.default_rng([args.seed, ci, trial, rfit, m, 999]))
                lo, hi = np.quantile(boot, [.025, .975], axis=0)
                outside = np.mean([np.mean((c < f.min()) | (c > f.max())) for reps in subset for f, c in reps])
                for j, n in enumerate(ITERATIONS):
                    rows.append(dict(config=name, trial=trial, iteration=n, fit_size=rfit, blocks=m,
                                     truth=truth[j], estimate=estimate[j], lower=lo[j], upper=hi[j],
                                     covered=bool(lo[j]-1e-12 <= truth[j] <= hi[j]+1e-12),
                                     replication_sd=individual.mean(0)[:, j].std(ddof=1),
                                     outside_fit_range=outside))
            print(f'{name}: trial {trial+1}/{args.trials}', flush=True)
        del problems
    with (args.out/'estimates.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    summary = []
    for name in ['base', 'peaky', 'long']:
        for rfit, m in [(256,32), (512,32), (1024,32), (2048,32), (256,128), (2048,128)]:
            for n in ITERATIONS:
                cells = [r for r in rows if (r['config'], r['fit_size'], r['blocks'], r['iteration']) == (name, rfit, m, n)]
                errors = np.array([r['estimate']-r['truth'] for r in cells])
                summary.append(dict(config=name, fit_size=rfit, blocks=m, iteration=n,
                                    bias=float(errors.mean()), rmse=float(np.sqrt(np.mean(errors**2))),
                                    coverage=float(np.mean([r['covered'] for r in cells])),
                                    mean_half_width=float(np.mean([(r['upper']-r['lower'])/2 for r in cells]))))
    (args.out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    manifest = dict(status='enumerable_validation_only_llm_pending', arguments={**vars(args), 'out':str(args.out)},
                    iterations=ITERATIONS, exact_max_errors=exact_errors, elapsed_seconds=time.monotonic()-start,
                    interval='pointwise percentile bootstrap; refit; prompt resampling; fixed replication strata',
                    coverage_scope='conditional on fixed enumerable prompt set; preliminary at small trial counts',
                    llm_blockers=['No available Gemma checkpoint', 'NVIDIA driver unavailable'],
                    source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__), ROOT/'harness/regularised_objective.py']})
    (args.out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,3,figsize=(12,3.5))
    for ax, name in zip(axes, ['base','peaky','long']):
        for size in [256,2048]:
            vals = [r for r in rows if r['config']==name and r['fit_size']==size and r['blocks']==32]
            means = [np.mean([r['estimate'] for r in vals if r['iteration']==n]) for n in ITERATIONS]
            ax.plot(ITERATIONS,means,'o-',label=f'fit={size}')
        truth = [next(r['truth'] for r in rows if r['config']==name and r['iteration']==n) for n in ITERATIONS]
        ax.plot(ITERATIONS,truth,'k--',label='exact')
        ax.axhline(0,color='grey',lw=.5); ax.set(title=name,xlabel='MH proposals n (deployment cost n+1)',ylabel='Improvement (nats)')
        ax.legend()
    fig.tight_layout(); fig.savefig(args.out/'enumerable-curves.png',dpi=160)
    print(json.dumps(manifest,indent=2))


if __name__ == '__main__':
    main()
