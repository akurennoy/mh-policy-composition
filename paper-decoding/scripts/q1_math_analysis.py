"""Q1 MATH transfer screen: integrated MH-SIR accuracy shifts, opportunity bound B and frozen decision.

    python paper-decoding/scripts/q1_math_analysis.py [--config experiments/q1-math/math-transfer-q1.json]
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from statistics import NormalDist

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from harness.selection_alignment import pool_shifts  # noqa: E402
from scripts.certificates.common import atomic, sha  # noqa: E402
from scripts.output_evaluation.replay import bootstrap_means  # noqa: E402
from scripts.q1_math.manifest import load_frozen  # noqa: E402
from scripts.q1_math.records import batch_seconds, load_weight, missing_problems  # noqa: E402

BUDGETS = (1, 2, 3, 5, 9, 17, 33)
POOL_METRICS = ('net', 'B', 'P', 'N', 'D', 'mixed', 'mh_acc', 'sir_acc', 'd_length', 'd_invalid')
DIAG_METRICS = ('q_acc', 'invalid', 'boxed', 'body_boxed', 'readout_cap', 'cap', 'length', 'log_rho_sd',
                'ess_fraction', 'mixed64', 'gap_num', 'auc_num')
OUT = 'paper-decoding/review-experiment-design/{task}'


def pool_table(cand, M):
    """Per-problem means over floor(K/M) consecutive pools; identical pools for both methods."""
    lr, correct = cand['log_rho'], cand['correct']
    problems, k = lr.shape
    n = k // M
    if n < 1:
        raise ValueError(f'M={M} exceeds {k} proposals')

    def pools(a):
        return np.asarray(a, dtype=float)[:, :n * M].reshape(problems * n, M)

    s = pool_shifts(pools(lr), {'correct': pools(correct), 'length': pools(cand['length']),
                                'invalid': pools(cand['invalid'])})
    c = pools(correct)
    mixed = (c.min(1) == 0) & (c.max(1) == 1)
    d, tv = s['correct'], s['selection_tv']
    if np.any(np.abs(d) > mixed * tv + 1e-12):
        raise ArithmeticError('|d| <= I*D violated')
    per = {'net': d, 'B': mixed * tv, 'P': np.maximum(d, 0), 'N': np.maximum(-d, 0), 'D': tv, 'mixed': mixed,
           'mh_acc': s['mh_correct'], 'sir_acc': s['sir_correct'], 'd_length': s['length'],
           'd_invalid': s['invalid']}
    return {name: np.asarray(v, dtype=float).reshape(problems, n).mean(1) for name, v in per.items()}


def diagnostics(cand):
    lr, c = cand['log_rho'], cand['correct'].astype(bool)
    w = np.exp(lr - lr.max(1, keepdims=True))
    mixed = c.any(1) & ~c.all(1)
    gap = np.zeros(len(lr))
    auc = np.zeros(len(lr))
    for i in np.flatnonzero(mixed):
        pos, neg = lr[i, c[i]], lr[i, ~c[i]]
        gap[i] = pos.mean() - neg.mean()
        auc[i] = ((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())
    return {'q_acc': c.mean(1), 'invalid': cand['invalid'].mean(1), 'boxed': cand['boxed'].mean(1),
            'body_boxed': cand['body_boxed'].mean(1), 'readout_cap': cand['readout_cap'].mean(1),
            'cap': cand['cap'].mean(1), 'length': cand['length'].mean(1), 'log_rho_sd': lr.std(1),
            'ess_fraction': w.sum(1) ** 2 / (w ** 2).sum(1) / lr.shape[1], 'mixed64': mixed.astype(float),
            'gap_num': gap, 'auc_num': auc}


def sampled_replay(cand, M, problems, draws, seed):
    """Conventional fixed-order MH and SIR draws; per-problem sampled MH accuracy and MH-SIR accuracy."""
    rng = np.random.default_rng(seed)
    lr, c = cand['log_rho'][problems], cand['correct'][problems]
    n = lr.shape[1] // M
    lr = lr[:, :n * M].reshape(len(problems), n, M)
    c = c[:, :n * M].reshape(len(problems), n, M)
    cur = np.zeros((len(problems), n, draws), dtype=int)
    for j in range(1, M):
        accept = np.log(rng.random(cur.shape)) < lr[:, :, j, None] - np.take_along_axis(lr, cur, axis=2)
        cur = np.where(accept, j, cur)
    p = np.exp(lr - lr.max(2, keepdims=True))
    cdf = np.cumsum(p / p.sum(2, keepdims=True), axis=2)
    sir = np.minimum((rng.random(cur.shape)[..., None] > cdf[:, :, None, :]).sum(3), M - 1)
    mh_acc = np.take_along_axis(c, cur, axis=2).mean((1, 2))
    sir_acc = np.take_along_axis(c, sir, axis=2).mean((1, 2))
    return mh_acc, mh_acc - sir_acc


def classify(row, rule):
    if row['B_hi'] < rule['target']:
        return 'no_opportunity'
    if row['net'] >= rule['nominate_net'] and row['net_lo_adj'] > 0 and row['net_hi'] >= rule['target']:
        return 'nominate'
    if row['net_hi'] < rule['target']:
        return 'stop_alignment'
    return 'inconclusive'


def decide(rows, rule):
    cells = [r for r in rows if r['M'] >= 2]
    for r in cells:
        r['class'] = classify(r, rule)
    nominated = [r for r in cells if r['class'] == 'nominate']
    if nominated:
        best = max(nominated, key=lambda r: (r['net_lo_adj'], -r['M'], -r['weight']))
        return dict(decision='replicate', configuration=dict(weight=best['weight'], M=best['M']))
    open_cells = [r for r in cells if r['class'] == 'inconclusive']
    if open_cells:
        sizes = [dict(weight=r['weight'], M=r['M'], net=r['net'], total_problems=required_problems(r, rule))
                 for r in open_cells]
        best = max(sizes, key=lambda s: s['net'])
        return dict(decision='resolve_uncertainty', cell=dict(weight=best['weight'], M=best['M']),
                    total_problems=best['total_problems'],
                    extra_problems=max(0, best['total_problems'] - rule['screen_problems']), inconclusive_cells=sizes)
    if all(r['B'] < rule['target'] for r in cells):
        reason = 'opportunity'
    elif any(r['net_lo_adj'] > 0 for r in cells):
        reason = 'positive_subtarget'
    else:
        reason = 'alignment'
    return dict(decision='stop', reason=reason)


def required_problems(row, rule):
    """Total problems at which this cell's expected interval would resolve it, at its current SE."""
    se = (row['net_hi'] - row['net_lo']) / (2 * 1.96)
    n0 = rule['screen_problems']
    z_adj = NormalDist().inv_cdf(1 - 0.025 / rule['screen_cells'])
    options = []
    if row['net'] > 0 and se > 0:
        options.append(n0 * (z_adj * se / row['net']) ** 2)
    if row['net'] < rule['target'] and se > 0:
        options.append(n0 * (1.96 * se / (rule['target'] - row['net'])) ** 2)
    return math.ceil(min(options)) if options else n0


def _interval(draws):
    return np.percentile(draws, [2.5, 97.5], axis=0)


def analyse(data, weights, rule, bootstrap, seed, replay):
    problems = len(next(iter(data.values()))['prompt_ids'])
    pool = np.zeros((problems, len(weights), len(BUDGETS), len(POOL_METRICS)))
    diag = np.zeros((problems, len(weights), len(DIAG_METRICS)))
    replay_cols = []
    for a, w in enumerate(weights):
        for b, M in enumerate(BUDGETS):
            t = pool_table(data[w], M)
            pool[:, a, b] = np.column_stack([t[m] for m in POOL_METRICS])
        d = diagnostics(data[w])
        diag[:, a] = np.column_stack([d[m] for m in DIAG_METRICS])
    subset = np.arange(min(replay['problems'], problems))
    for a, w in enumerate(weights):
        for M in replay['budgets']:
            mh, diff = sampled_replay(data[w], M, subset, replay['draws_per_pool'], replay['seed'])
            integrated = pool_table({k: data[w][k][subset] for k in ('log_rho', 'correct', 'length', 'invalid')},
                                    M)['mh_acc']
            replay_cols.append(dict(weight=w, M=M, values=mh - integrated, sampled_diff=diff))
    flat = np.concatenate([pool.reshape(problems, -1), diag.reshape(problems, -1)], axis=1)
    draws = bootstrap_means(flat, bootstrap, rng_seed=seed)
    lo, hi = _interval(draws)
    point = flat.mean(0)
    k = pool[0].size
    screen_cells = len(weights) * (len(BUDGETS) - 1)
    # Nomination picks one of the screen cells, so its lower bound is Bonferroni-adjusted across them.
    lo_adj = np.percentile(draws, 100 * 0.025 / screen_cells, axis=0)

    def pool_stat(arr, a, b, m):
        return float(arr[:k].reshape(len(weights), len(BUDGETS), len(POOL_METRICS))[a, b, m])

    rows = []
    for a, w in enumerate(weights):
        for b, M in enumerate(BUDGETS):
            row = dict(weight=w, M=M, pools_per_problem=64 // M)
            for m, name in enumerate(POOL_METRICS):
                row[name] = pool_stat(point, a, b, m)
                row[f'{name}_lo'], row[f'{name}_hi'] = pool_stat(lo, a, b, m), pool_stat(hi, a, b, m)
            row['net_lo_adj'] = pool_stat(lo_adj, a, b, POOL_METRICS.index('net'))
            rows.append(row)
    decision = decide(rows, rule)
    diag_rows = []
    dpoint, dlo, dhi = (x[k:].reshape(len(weights), len(DIAG_METRICS)) for x in (point, lo, hi))
    ddraws = draws[:, k:].reshape(bootstrap, len(weights), len(DIAG_METRICS))
    for a, w in enumerate(weights):
        row = dict(weight=w)
        for m, name in enumerate(DIAG_METRICS):
            if name in ('gap_num', 'auc_num'):
                continue
            row[name], row[f'{name}_lo'], row[f'{name}_hi'] = dpoint[a, m], dlo[a, m], dhi[a, m]
        mix = DIAG_METRICS.index('mixed64')
        for name in ('gap', 'auc'):
            col = DIAG_METRICS.index(f'{name}_num')
            with np.errstate(invalid='ignore', divide='ignore'):
                ratio = ddraws[:, a, col] / ddraws[:, a, mix]
                row[name] = dpoint[a, col] / dpoint[a, mix] if dpoint[a, mix] else float('nan')
            row[f'{name}_lo'], row[f'{name}_hi'] = (np.nanpercentile(ratio, [2.5, 97.5])
                                                     if np.isfinite(ratio).any() else (float('nan'),) * 2)
        row['log_rho_sd_median'] = float(np.median(diag[:, a, DIAG_METRICS.index('log_rho_sd')]))
        row['ess_fraction_median'] = float(np.median(diag[:, a, DIAG_METRICS.index('ess_fraction')]))
        diag_rows.append({key: float(v) if isinstance(v, (np.floating, float)) else v for key, v in row.items()})
    replay_rows = []
    rdraws = bootstrap_means(np.column_stack([c['values'] for c in replay_cols]), bootstrap, rng_seed=seed + 1)
    rlo, rhi = _interval(rdraws)
    for i, c in enumerate(replay_cols):
        replay_rows.append(dict(weight=c['weight'], M=c['M'], sampled_minus_integrated=float(c['values'].mean()),
                                lo=float(rlo[i]), hi=float(rhi[i]), contains_zero=bool(rlo[i] <= 0 <= rhi[i]),
                                sampled_mh_minus_sir=float(c['sampled_diff'].mean())))
    return dict(rows=rows, decision=decision, diagnostics=diag_rows, replay=replay_rows,
                per_problem=pool, per_problem_diag=diag)


def pp(x):
    return f'{100 * x:+.2f}'


def readout_note(summary):
    r = summary.get('readout')
    if not r:
        return ''
    return (f" on the body; each body is followed by the forced suffix {r['suffix']!r} and a greedy read-off of at "
            f"most {r['cap']} tokens, which is what the grader reads (the read-off is not scored in rho)")


def report(summary, out):
    rule = summary['decision_rule']
    lines = ['# Q1 MATH transfer screen: MH vs SIR on the existing accuracy/brevity policies', '',
             f"{summary['problems']} frozen MATH train development problems (data/q1-math/screen.jsonl), "
             f"64 fresh proposals per problem at accuracy weights {', '.join(f'{w:g}' for w in summary['weights'])}, "
             f"cap {summary['cap']}{readout_note(summary)}. Differences are integrated MH minus SIR on identical pools, in percentage points "
             '(pp), with 95% paired whole-problem bootstrap intervals (10,000 draws). Intervals are pointwise '
             'and exploratory; selecting a configuration from this grid does not make them confirmatory.', '',
             'B is the mixed-pool selection-TV bound: |net| <= P + N <= B for these pools. It bounds the observed '
             'accuracy contrast; it is not an attainable gain, output TV or KL.', '',
             f"## Decision: {summary['decision']['decision']}", '', '```', json.dumps(summary['decision'], indent=2),
             '```', '',
             f"Frozen rule: target {pp(rule['target'])} pp; no_opportunity if B_hi < target; nominate if net >= "
             f"{pp(rule['nominate_net'])} pp, the Bonferroni-adjusted net_lo (12 screen cells) > 0 and net_hi >= "
             'target; stop_alignment if net_hi < target; otherwise inconclusive.', '']
    for w in summary['weights']:
        lines += [f'## w = {w:g}', '', '| M | net [95% CI] | B [95% CI] | P / N | mixed pools | MH / SIR accuracy '
                  '| Δ length (tokens) | Δ invalid | class |', '|---:|---|---|---|---:|---|---:|---:|---|']
        for r in (r for r in summary['grid'] if r['weight'] == w):
            lines.append(f"| {r['M']} | {pp(r['net'])} [{pp(r['net_lo'])}, {pp(r['net_hi'])}] | {100 * r['B']:.2f} "
                         f"[{100 * r['B_lo']:.2f}, {100 * r['B_hi']:.2f}] | {100 * r['P']:.2f} / {100 * r['N']:.2f} | "
                         f"{r['mixed']:.3f} | {100 * r['mh_acc']:.2f} / {100 * r['sir_acc']:.2f} | "
                         f"{r['d_length']:+.2f} | {pp(r['d_invalid'])} | {r.get('class', 'control')} |")
        lines.append('')
    lines += ['## Proposal diagnostics (per problem, then averaged)', '',
              '| w | q accuracy | invalid | boxed marker (graded / body) | read-off capped | cap-terminated | '
              'mean body length | problems mixed at 64 | median log-rho SD | median ESS/64 | '
              'correct − incorrect log rho (mixed problems) | AUC |',
              '|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|']
    for d in summary['diagnostics']:
        lines.append(f"| {d['weight']:g} | {100 * d['q_acc']:.1f} [{100 * d['q_acc_lo']:.1f}, {100 * d['q_acc_hi']:.1f}] | "
                     f"{100 * d['invalid']:.1f}% | {100 * d['boxed']:.1f}% / {100 * d['body_boxed']:.1f}% | "
                     f"{100 * d['readout_cap']:.1f}% | {100 * d['cap']:.1f}% | {d['length']:.0f} | "
                     f"{d['mixed64']:.2f} | {d['log_rho_sd_median']:.2f} | {d['ess_fraction_median']:.3f} | "
                     f"{d['gap']:+.2f} [{d['gap_lo']:+.2f}, {d['gap_hi']:+.2f}] | {d['auc']:.3f} "
                     f"[{d['auc_lo']:.3f}, {d['auc_hi']:.3f}] |")
    lines += ['', '## Sampled-replay consistency check', '',
              'Conventional fixed-order MH (start at the first pool member) on the first problems of the cohort. '
              'Sampled minus integrated MH accuracy is expected to contain 0.', '',
              '| w | M | sampled − integrated MH accuracy (pp) [95% CI] | contains 0 | sampled MH − SIR (pp) |',
              '|---:|---:|---|---|---:|']
    for r in summary['replay']:
        lines.append(f"| {r['weight']:g} | {r['M']} | {pp(r['sampled_minus_integrated'])} [{pp(r['lo'])}, {pp(r['hi'])}] "
                     f"| {'yes' if r['contains_zero'] else 'no'} | {pp(r['sampled_mh_minus_sir'])} |")
    lines += ['', '## Cost and provenance', '', '```', json.dumps(summary['cost'], indent=2), '```', '',
              f"Pilot sources changed since the manifest was frozen: {summary['manifest_drift'] or 'none'}.",
              'Hashes of inputs, records and sources: provenance.json. Per-problem contributions: '
              'problem-contributions.csv.', '']
    (out / 'REPORT.md').write_text('\n'.join(lines))


def plot(summary, out):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return 'skipped: matplotlib not installed'
    fig, axes = plt.subplots(1, len(summary['weights']), figsize=(5 * len(summary['weights']), 3.6), squeeze=False)
    for ax, w in zip(axes[0], summary['weights']):
        rows = [r for r in summary['grid'] if r['weight'] == w]
        m = [r['M'] for r in rows]
        for key, label in (('net', 'net MH − SIR'), ('B', 'mixed-pool bound B')):
            y = np.array([100 * r[key] for r in rows])
            err = np.array([[100 * (r[key] - r[f'{key}_lo']) for r in rows], [100 * (r[f'{key}_hi'] - r[key]) for r in rows]])
            ax.errorbar(m, y, yerr=err, marker='o', capsize=3, label=label)
        ax.axhline(100 * summary['decision_rule']['target'], ls='--', c='grey', lw=1, label='2 pp target')
        ax.set_xscale('log', base=2)
        ax.set_xticks(m, [str(x) for x in m])
        ax.set_xlabel('candidates M')
        ax.set_ylabel('accuracy (pp)')
        ax.set_title(f'w = {w:g}')
        twin = ax.twinx()
        twin.plot(m, [r['mixed'] for r in rows], ls=':', c='black', label='mixed-pool fraction')
        twin.set_ylim(0, 1)
        twin.set_ylabel('mixed-pool fraction')
    axes[0][0].legend(fontsize=8, loc='upper left')
    fig.tight_layout()
    fig.savefig(out / 'net-vs-M.png', dpi=150)
    plt.close(fig)
    return 'net-vs-M.png'


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='experiments/q1-math/math-transfer-q1.json')
    ap.add_argument('--root', type=Path, default=ROOT)
    ap.add_argument('--out', help=f'default {OUT}')
    a = ap.parse_args(argv)
    start = time.monotonic()
    config = json.loads((a.root / a.config).read_text())
    a.out = a.out or OUT.format(task=config['task'])
    if config['status'] != 'ready':
        print(f'{a.config} is not ready (run the feasibility step first)', file=sys.stderr)
        return 2
    try:
        manifest, drift = load_frozen(a.root, allow_drift=True, relative=config['manifest'])
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        return 2
    missing = {f'{w:g}': missing_problems(a.root, config, w) for w in config['weights']}
    if any(missing.values()):
        print(f'Generation records missing for {sum(map(len, missing.values()))} problem-weights: '
              f'{ {w: m[:3] for w, m in missing.items() if m} }', file=sys.stderr)
        return 2
    rule, boot = manifest['decision_rule'], manifest['bootstrap']
    tick = time.monotonic()
    data = {w: load_weight(a.root, config, w) for w in config['weights']}
    load_and_grade_seconds = time.monotonic() - tick
    result = analyse(data, config['weights'], rule, boot['draws'], boot['seed'], manifest['sampled_replay'])
    out = a.root / a.out
    out.mkdir(parents=True, exist_ok=True)
    ids = data[config['weights'][0]]['prompt_ids']
    np.savez_compressed(out / 'analysis-cache.npz', prompt_ids=np.array(ids), weights=np.array(config['weights']),
                        **{f'{name}_w{w:g}': data[w][name] for w in config['weights']
                           for name in ('log_rho', 'correct', 'length', 'invalid', 'cap', 'boxed', 'body_boxed',
                                        'readout_cap', 'steps', 'answers')})
    with (out / 'grid.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(result['rows'][0]) + (['class'] if 'class' not in result['rows'][0] else []))
        writer.writeheader()
        writer.writerows(result['rows'])
    with (out / 'problem-contributions.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['prompt_id', 'weight', 'M', *POOL_METRICS])
        for a_, w in enumerate(config['weights']):
            for b, M in enumerate(BUDGETS):
                for i, pid in enumerate(ids):
                    writer.writerow([pid, w, M, *result['per_problem'][i, a_, b].tolist()])
    tokens = {f'{w:g}': int(data[w]['length'].sum()) for w in config['weights']}
    steps = {f'{w:g}': int(data[w]['steps'].sum()) for w in config['weights']}
    cost = dict(generated_body_tokens=tokens, decode_steps_including_readout=steps,
                policy_evaluations_on_generated_tokens={w: 2 * t for w, t in steps.items()},
                charged_policy_evaluations={f'{w:g}': data[w]['charged_policy_evaluations'] for w in config['weights']},
                generation_seconds=batch_seconds(a.root / 'results/certificates' / config['task'], config['weights']),
                load_and_grade_seconds=load_and_grade_seconds,
                note='Each M charges the same generated candidates to MH and SIR; grading is evaluation cost. '
                     'Decode steps include the forced suffix and read-off when the design has one. Charged '
                     'evaluations count batch rows stepped until the longest row in the batch ends.')
    records_sha = {f'{w:g}': sha_tree(a.root / 'runs/certificates' / config['task'] / f'w{w:g}') for w in config['weights']}
    summary = dict(task=config['task'], problems=len(ids), weights=config['weights'], cap=config['cap'],
                   readout=config.get('readout'), budgets=list(BUDGETS), decision_rule=rule, decision=result['decision'], grid=result['rows'],
                   diagnostics=result['diagnostics'], replay=result['replay'], cost=cost, manifest_drift=drift)
    summary['plot'] = plot(summary, out)
    report(summary, out)
    atomic(out / 'summary.json', summary)
    atomic(out / 'provenance.json', dict(
        config=a.config, config_sha256=sha(a.root / a.config), manifest=config['manifest'],
        manifest_sha256=sha(a.root / config['manifest']), cohort_sha256=sha(a.root / config['prompts']),
        records_sha256=records_sha, analysis_cache_sha256=sha(out / 'analysis-cache.npz'),
        source_sha256={p: sha(ROOT / p) for p in ('paper-decoding/scripts/q1_math_analysis.py',
                                                  'scripts/q1_math/records.py', 'harness/math_grader.py',
                                                  'harness/forced_readout.py',
                                                  'harness/selection_alignment.py', 'harness/paired_objective.py',
                                                  'scripts/output_evaluation/replay.py')},
        generation_manifests=sorted(str(p.relative_to(a.root)) for p in
                                    (a.root / 'runs/certificates' / config['task']).glob('w*/manifest-shard*.json')),
        manifest_drift=drift, numpy_version=np.__version__, seconds=time.monotonic() - start))
    print(json.dumps(dict(decision=result['decision'], out=str(out))))
    return 0


def sha_tree(path):
    import hashlib
    h = hashlib.sha256()
    for f in sorted(Path(path).glob('*/batch-*.json')):
        h.update(f'{f.relative_to(path)}:{sha(f)}\n'.encode())
    return h.hexdigest()


if __name__ == '__main__':
    sys.exit(main())
