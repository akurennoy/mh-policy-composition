"""Describe binary brevity rewards on matched 1024-token validation samples."""
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/llm-regularised-threshold-check'
THRESHOLDS = [64, 128, 256, 512]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    raw = {}
    for policy in ['reference', 'correct', 'short']:
        folder = ROOT / 'runs/llm-regularised' / f'threshold-cap1024-{policy}'
        manifest = json.loads((folder / 'manifest-00.json').read_text())
        assert manifest['status'] == 'complete'
        assert manifest['arguments']['cap'] == 1024
        samples = [json.loads(s) for s in (folder / 'shard-00.jsonl').read_text().splitlines()]
        keys = [(s['prompt_id'], s['sample']) for s in samples]
        assert len(set(keys)) == len(keys)
        assert len(samples) == 128 * 4
        raw[policy] = samples
        if policy != 'reference':
            assert keys == [(s['prompt_id'], s['sample']) for s in raw['reference']]
        c = np.array([s['metrics']['correct'] for s in samples])
        length = np.array([s['metrics']['length'] for s in samples])
        for threshold in THRESHOLDS:
            b = length < threshold
            rows.append(dict(policy=policy, threshold=threshold, responses=len(samples),
                accuracy=float(c.mean()), below_threshold=float(b.mean()),
                correct_and_below=float((c * b).mean()),
                accuracy_below=float(c[b].mean()) if b.any() else None,
                accuracy_at_or_above=float(c[~b].mean()) if (~b).any() else None,
                mean_tokens=float(length.mean()),
                cap_rate=float(np.mean([s['termination'] == 'cap' for s in samples])),
                invalid_rate=float(np.mean([s['metrics']['invalid'] for s in samples]))))
            by_prompt = b.reshape(128, 4)
            rows[-1]['prompts_with_threshold_crossing'] = int(np.sum(by_prompt.any(1) & ~by_prompt.all(1)))
    with (OUT / 'metrics.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader(); writer.writerows(rows)
    # Paired prompt bootstrap: keep all four responses within each prompt.
    rng = np.random.default_rng(20260917)
    draws = rng.integers(128, size=(2000, 128))
    contrasts = []
    for policy, baseline in [('correct', 'reference'), ('short', 'reference'), ('short', 'correct')]:
        for threshold in THRESHOLDS:
            delta = np.array([[s['metrics']['correct'] - r['metrics']['correct'],
                               int(s['metrics']['length'] < threshold) - int(r['metrics']['length'] < threshold)]
                              for s, r in zip(raw[policy], raw[baseline])]).reshape(128, 4, 2).mean(1)
            low, high = np.quantile(delta[draws].mean(1), [.025, .975], axis=0)
            contrasts.append(dict(policy=policy, threshold=threshold, versus=baseline,
                accuracy_delta=float(delta[:, 0].mean()), accuracy_ci=[float(low[0]), float(high[0])],
                brevity_delta=float(delta[:, 1].mean()), brevity_ci=[float(low[1]), float(high[1])]))
    (OUT / 'summary.json').write_text(json.dumps(dict(metrics=rows, contrasts=contrasts,
        design='First 128 validation prompts; 4 samples each; cap 1024; existing continuous-length specialists; strict L < threshold; generated EOS counts as a token.',
        limitation='Exploratory policy comparison, not binary-reward training or a causal effect of length. Pointwise paired prompt bootstrap intervals.'), indent=2) + '\n')
    lines = ['# Binary brevity threshold check', '',
        '128 held-out validation prompts × 4 responses per existing policy; generation cap 1024.',
        'Brevity is the strict indicator L < threshold; L includes generated EOS.', '',
        '| Policy | Accuracy | Mean tokens | Cap rate | <64 | <128 | <256 | <512 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for policy in raw:
        group = [r for r in rows if r['policy'] == policy]
        first = group[0]
        lines.append(f"| {policy} | {first['accuracy']:.1%} | {first['mean_tokens']:.1f} | {first['cap_rate']:.1%} | " + ' | '.join(f"{r['below_threshold']:.1%}" for r in group) + ' |')
    comparison = next(r for r in contrasts if r['policy'] == 'short' and r['versus'] == 'correct' and r['threshold'] == 256)
    lines += ['',
        f"At threshold 256, brevity minus correctness specialist: accuracy difference {100*comparison['accuracy_delta']:.2f} percentage points (95% paired prompt bootstrap interval {100*comparison['accuracy_ci'][0]:.2f} to {100*comparison['accuracy_ci'][1]:.2f}); threshold pass-rate difference {100*comparison['brevity_delta']:.2f} points (interval {100*comparison['brevity_ci'][0]:.2f} to {100*comparison['brevity_ci'][1]:.2f}).",
        '', 'These specialists were trained with correctness or continuous length rewards at cap 512. This check measures threshold discrimination and observed policy trade-offs; it does not establish what binary-reward training would achieve. Conditional accuracy by length is descriptive, since problem difficulty also affects length.', '',
        'See metrics.csv for joint correctness/brevity, conditional accuracy, and counts of prompts with samples on both sides of each threshold; summary.json contains paired prompt bootstrap intervals. No official test data was used.']
    (OUT / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
