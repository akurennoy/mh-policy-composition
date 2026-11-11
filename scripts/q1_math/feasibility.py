"""Grade the separate feasibility run and fix the main screen's cap by the frozen rule.

    python scripts/q1_math/feasibility.py [--config experiments/q1-math/math-transfer-q1-feasibility.json]

The feasibility configuration names its manifest, and may name the main screen it releases
(`main`) and its report directory (`report`); the defaults are the v1 pilot's paths.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.certificates.common import atomic, sha  # noqa: E402
from scripts.q1_math.manifest import PATH as MANIFEST, load_frozen  # noqa: E402
from scripts.q1_math.records import batch_seconds, load_weight, missing_problems  # noqa: E402

FEASIBILITY_CAP = 2048
MAX_TRUNCATED = 0.05
MAIN = 'experiments/q1-math/math-transfer-q1.json'
OUT = 'results/q1-math/feasibility'


def choose_cap(lengths, cap_terminated, cap_used):
    """Frozen rule: the smallest of 1024/2048 truncating at most 5% of feasibility responses, else 4096."""
    if cap_used != FEASIBILITY_CAP:
        raise ValueError(f'Feasibility must run at cap {FEASIBILITY_CAP}')
    lengths, cap_terminated = np.asarray(lengths), np.asarray(cap_terminated, dtype=bool)
    if lengths.size == 0 or lengths.shape != cap_terminated.shape:
        raise ValueError('Matching non-empty feasibility lengths and terminations required')
    over_1024 = float(np.mean(lengths > 1024))
    over_2048 = float(np.mean(cap_terminated))
    cap = 1024 if over_1024 <= MAX_TRUNCATED else 2048 if over_2048 <= MAX_TRUNCATED else 4096
    # Keep batch x cap at the GSM8K run's memory footprint (128 x 1024).
    return dict(cap=cap, batch=64 if cap <= 2048 else 32, truncated_at_1024=over_1024,
                truncated_at_2048=over_2048, max_truncated=MAX_TRUNCATED, responses=int(lengths.size))


def apply_cap(main_path, choice):
    config = json.loads(Path(main_path).read_text())
    if config['status'] == 'ready':
        if (config['cap'], config['batch']) != (choice['cap'], choice['batch']):
            raise ValueError(f"Main screen already frozen at cap {config['cap']}, batch {config['batch']}")
        return config
    config.update(cap=choice['cap'], batch=choice['batch'], status='ready')
    Path(main_path).write_text(json.dumps(config, indent=2) + '\n')
    return config


def per_weight_report(d, readout):
    report = dict(accuracy=float(d['correct'].mean()), invalid=float(d['invalid'].mean()),
                  boxed_marker=float(d['boxed'].mean()), cap_terminated=float(d['cap'].mean()),
                  length_quantiles={q: float(np.quantile(d['length'], q / 100)) for q in (50, 90, 95, 99)},
                  problems_with_mixed_correctness=int(((d['correct'].min(1) == 0) & (d['correct'].max(1) == 1)).sum()))
    if readout is not None:
        report.update(body_boxed_marker=float(d['body_boxed'].mean()),
                      readout_cap_terminated=float(d['readout_cap'].mean()),
                      mean_decode_steps=float(d['steps'].mean()))
    return report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='experiments/q1-math/math-transfer-q1-feasibility.json')
    ap.add_argument('--root', type=Path, default=ROOT)
    ap.add_argument('--allow-drift', action='store_true')
    a = ap.parse_args(argv)
    config = json.loads((a.root / a.config).read_text())
    main_path, out = config.get('main', MAIN), config.get('report', OUT)
    manifest, drift = load_frozen(a.root, a.allow_drift, relative=config.get('manifest', MANIFEST))
    missing = {w: missing_problems(a.root, config, w) for w in config['weights']}
    if any(missing.values()):
        print(f'Feasibility records missing: {missing}', file=sys.stderr)
        return 2
    data = {w: load_weight(a.root, config, w) for w in config['weights']}
    lengths = np.concatenate([d['length'].ravel() for d in data.values()])
    capped = np.concatenate([d['cap'].ravel() for d in data.values()])
    choice = choose_cap(lengths, capped, config['cap'])
    per_weight = {f'{w:g}': per_weight_report(d, config.get('readout')) for w, d in data.items()}
    gate = manifest['feasibility_gate']
    released = all(v['invalid'] <= gate['max_invalid'] for v in per_weight.values())
    main_config = apply_cap(a.root / main_path, choice) if released else json.loads((a.root / main_path).read_text())
    out = a.root / out
    atomic(out / 'feasibility.json', dict(
        scope='Feasibility only: separate problems, never part of the efficacy cohort or decision.',
        config=a.config, config_sha256=sha(a.root / a.config), readout=config.get('readout'), cap_rule=choice,
        per_weight=per_weight, feasibility_gate=gate, released=released, manifest_drift=drift,
        generation_seconds=batch_seconds(a.root / 'results/certificates' / config['task'], config['weights']),
        main_config=main_path, main_config_sha256=sha(a.root / main_path), main_status=main_config['status']))
    print(json.dumps(dict(cap=choice['cap'], batch=choice['batch'], released=released, per_weight=per_weight)))
    if not released:
        print(f"Invalid-answer rate above {gate['max_invalid']:.0%}: main screen not released", file=sys.stderr)
        return 3
    return 0


if __name__ == '__main__':
    sys.exit(main())
