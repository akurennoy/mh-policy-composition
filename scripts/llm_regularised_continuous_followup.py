"""Finish the nested GSM8K fitting-pool pilot after an active fit-256 run.

No official-test generation: the resulting precision and sensitivity report
must inform the confirmatory design first.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/llm-regularised-continuous1024-pilot'
POOL = ROOT / 'runs/llm-regularised/estimator-pilot-continuous-cap1024-w0.5'


def evaluation_digest():
    digest = hashlib.sha256()
    count = 0
    for path in sorted(POOL.glob('gsm8k-train-*.jsonl')):
        for line in path.read_bytes().splitlines(keepends=True):
            if json.loads(line)['role'] == 'evaluation':
                digest.update(line)
                count += 1
    if count != 16 * 4 * 32 * 17:
        raise ValueError(f'Incomplete evaluation records: {count}')
    return dict(records=count, sha256=digest.hexdigest())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--after-pid', type=int, required=True)
    args = ap.parse_args()
    initial = json.loads((OUT / 'status.json').read_text())
    if initial['fit_size'] != 256:
        raise ValueError('Expected the initial fit-256 pilot')
    started = initial['started_unix']

    def save(stage, **extra):
        state = dict(stage=stage, updated_unix=time.time(),
                     original_started_unix=started, official_test_accessed=False, **extra)
        (OUT / 'followup-status.json').write_text(json.dumps(state, indent=2) + '\n')
        print(json.dumps(state), flush=True)

    try:
        save('waiting_for_fit256', after_pid=args.after_pid)
        while True:
            state = json.loads((OUT / 'status.json').read_text())
            if state['started_unix'] != started:
                raise RuntimeError('Pilot was replaced; refusing concurrent generation')
            if state['stage'] == 'failed':
                raise RuntimeError(f"Initial pilot failed: {state.get('error')}")
            if state['stage'] == 'pilot_complete':
                break
            os.kill(args.after_pid, 0)
            time.sleep(15)
        before = evaluation_digest()
        save('extending_fitting_pools', evaluation=before, fit_sizes=[256, 512, 1024, 2048])
        with (OUT / 'followup-generation.log').open('a', buffering=1) as log:
            subprocess.run([sys.executable, 'scripts/llm_regularised_continuous_pilot.py',
                            '--fit-size', '2048'], cwd=ROOT, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        after = evaluation_digest()
        if after != before:
            raise RuntimeError('Evaluation records changed during fitting augmentation')
        summary = json.loads((OUT / 'fit-2048/summary.json').read_text())
        rows = summary['fitting_sensitivity']
        primary = summary['primary']
        sensitivity = max(r['improvement'] for r in rows) - min(r['improvement'] for r in rows)
        lines = [
            '# GSM8K continuous-brevity MH validation pilot', '',
            'Both specialists and every pilot rollout use the 1024-token cap. '
            'Probability controls passed. Evaluation chains were preserved byte-for-byte '
            'while independent fitting pools were extended.', '',
            'Design: 16 validation prompts, four replications, 32 independent '
            'evaluation blocks, correctness weight 0.5. The designated endpoint is '
            'eight MH proposals (nine deployed rollouts).', '',
            '| Fitting samples per replication | Objective improvement (nats) | 95% interval |',
            '|---:|---:|---:|',
        ]
        lines += [f"| {r['fit_size']} | {r['improvement']:.5f} | [{r['lower']:.5f}, {r['upper']:.5f}] |" for r in rows]
        lines += ['', f"Fitting-size estimate range: {sensitivity:.5f} nats. "
                  f"Target CI half-width: {summary['target_ci_half_width']:.3f}; "
                  f"observed: {(primary['upper']-primary['lower'])/2:.5f}. "
                  f"Precision target met: {summary['precision_target_met']}.", '',
                  f"At eight proposals: correctness {primary['correct']:.2%}, "
                  f"mean length {primary['length']:.1f}, cap-hit rate "
                  f"{primary['cap_terminated']:.2%}, proposal acceptance "
                  f"{primary['acceptance']:.2%}.", '',
                  'These are exploratory validation results. The primary endpoint is '
                  'the implicit regularised objective; external accuracy and length are '
                  'secondary diagnostics. Intervals use 200 hierarchical bootstrap '
                  'draws with ratio refitting, and do not include fitting approximation '
                  'bias. No official-test prompts have been accessed. Confirmatory '
                  'sample size and compute budget still require assessment against '
                  'these precision and fitting-sensitivity results.', '']
        (OUT / 'REPORT.md').write_text('\n'.join(lines))
        save('pilot_sensitivity_complete', evaluation=after,
             precision_target_met=summary['precision_target_met'],
             fitting_estimate_range=sensitivity, primary=primary,
             next_step='Assess precision, sensitivity and cost before locking confirmatory design')
    except Exception as exc:
        save('failed', error=str(exc))
        raise


if __name__ == '__main__':
    main()
