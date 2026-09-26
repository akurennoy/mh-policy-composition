"""Run the complete enumerable follow-up with retained logs and command records."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=24)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    numerical = ('import sys; sys.path.insert(0, ".."); '
                 'from scripts.llm_regularised_validate import controls; '
                 'from scripts.exp55_matched_compute import verify_lre; '
                 'controls(); verify_lre()')
    stages = [('numerical-controls', ['-u', '-c', numerical])]
    for name, script, extra in [
        ('audit', 'audit.py', []),
        ('extra-controls', 'extra_controls.py', []),
        ('comparison-pilot', 'run_comparison.py', ['--stage', 'pilot']),
        ('estimator-pilot', 'run_estimator.py', ['--stage', 'pilot']),
        ('comparison-production', 'run_comparison.py', ['--stage', 'production']),
        ('estimator-small', 'run_estimator.py', ['--stage', 'small']),
        ('estimator-long', 'run_estimator.py', ['--stage', 'long']),
        ('refinement', 'refine_comparison.py', []),
        ('artifact-checks', 'validate_artifacts.py', []),
        ('oracle-decomposition', 'postprocess_estimator.py', []),
        ('estimator-artifact-checks', 'validate_estimator_artifacts.py', []),
        ('report', 'report.py', []),
    ]:
        if script in ['run_comparison.py', 'run_estimator.py']:
            extra = [*extra, '--workers', str(args.workers)]
        stages.append((name, ['-u', str(HERE / script), *extra]))
    if args.dry_run:
        for name, command in stages:
            print(f'{name}: {shlex.join([sys.executable, *command])}')
        return
    results = HERE / 'results'
    if not args.resume and any((results / name).exists()
                               for name in ['comparison', 'estimator']):
        parser.error('Existing experiment outputs found; use --resume or a fresh checkout')
    logs = results / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
           'MPLCONFIGDIR': str(results / '.matplotlib-cache')}
    record = dict(interpreter=sys.executable, working_directory=str(HERE.parent),
                  environment={k: env[k] for k in
                               ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MPLCONFIGDIR']},
                  executed=[])
    for name, command in stages:
        record['executed'].append(shlex.join([sys.executable, *command]))
        (results / 'commands.json').write_text(json.dumps(record, indent=2) + '\n')
        print(f'Running {name}; log: {logs / (name + ".log")}', flush=True)
        with (logs / f'{name}.log').open('a' if args.resume else 'w') as log:
            subprocess.run([sys.executable, *command], cwd=HERE.parent, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    print(f'Complete: {results / "RESULTS-MEMO.md"}')


if __name__ == '__main__':
    main()
