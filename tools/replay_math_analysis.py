"""Replay the MATH analyses of Appendix G.3 from the compact analysis caches, without model inference.

    python tools/replay_math_analysis.py --study screen        # first 100 problems, frozen screen analysis
    python tools/replay_math_analysis.py --study replication   # reserved 100 problems, frozen analysis
    python tools/replay_math_analysis.py --study exploratory   # post hoc screen analyses that chose the endpoint

Each study recomputes its analysis from the per-response log weights, correctness and lengths in
analysis-cache.npz and compares every numeric field with the archived output. Nothing archived is rewritten.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'paper-decoding/scripts')]
import q1_math_analysis  # noqa: E402
import review_math_exploratory  # noqa: E402

DESIGN = ROOT / 'paper-decoding/review-experiment-design'
MANIFEST = ROOT / 'experiments/q1-math/PILOT-MANIFEST-v2.json'
STUDIES = {'screen': 'math-transfer-q1-v2', 'replication': 'math-transfer-q1-v2-replication'}
FIELDS = ('log_rho', 'correct', 'length', 'invalid', 'cap', 'boxed', 'body_boxed', 'readout_cap', 'steps', 'answers')
TOLERANCE = 1e-9


def compare(left, right, where, state):
    if isinstance(left, dict) and isinstance(right, dict):
        assert left.keys() == right.keys(), (where, sorted(left.keys() ^ right.keys()))
        for key in left:
            compare(left[key], right[key], f'{where}.{key}', state)
    elif isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        assert len(left) == len(right), where
        for i, (a, b) in enumerate(zip(left, right)):
            compare(a, b, f'{where}[{i}]', state)
    elif isinstance(left, (int, float)) and isinstance(right, (int, float)) and not isinstance(left, bool):
        error = abs(left - right)
        assert error <= TOLERANCE * max(1.0, abs(right)), (where, left, right)
        state['checked'] += 1
        state['largest'] = max(state['largest'], error)
    else:
        assert left == right, (where, left, right)


def frozen(study):
    folder = DESIGN / STUDIES[study]
    cache = np.load(folder / 'analysis-cache.npz')
    archived = json.loads((folder / 'summary.json').read_text())
    manifest = json.loads(MANIFEST.read_text())
    weights = [float(w) for w in cache['weights']]
    data = {w: dict(prompt_ids=list(cache['prompt_ids']), **{name: cache[f'{name}_w{w:g}'] for name in FIELDS})
            for w in weights}
    result = q1_math_analysis.analyse(data, weights, manifest['decision_rule'], manifest['bootstrap']['draws'],
                                      manifest['bootstrap']['seed'], manifest['sampled_replay'])
    state = dict(checked=0, largest=0.0)
    for name in ('decision', 'diagnostics', 'replay'):
        compare(json.loads(json.dumps(result[name])), archived[name], name, state)
    compare(json.loads(json.dumps(result['rows'])), archived['grid'], 'grid', state)
    return state


def exploratory():
    archived = json.loads((review_math_exploratory.OUT / 'results.json').read_text())['results']
    with tempfile.TemporaryDirectory() as scratch:
        review_math_exploratory.OUT = Path(scratch)
        review_math_exploratory.main()
        replayed = json.loads((Path(scratch) / 'results.json').read_text())['results']
    state = dict(checked=0, largest=0.0)
    compare(replayed, archived, 'results', state)
    return state


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--study', choices=[*STUDIES, 'exploratory'], required=True)
    a = ap.parse_args()
    state = exploratory() if a.study == 'exploratory' else frozen(a.study)
    print(json.dumps(dict(study=a.study, status='passed', checked_numeric_fields=state['checked'],
                          largest_absolute_difference=state['largest'])))


if __name__ == '__main__':
    main()
