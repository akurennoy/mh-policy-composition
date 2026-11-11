"""Pre-registered endpoints E1-E4 of the MATH v2 replication (experiments/q1-math/REPLICATION-PREREGISTRATION.md).

Runs the frozen screen analysis (q1_math_analysis.py) unchanged on the replication configuration, then computes
the pre-registered endpoints from the analysis-cache.npz it writes. The endpoint definitions, the primary cell,
the bootstrap seed and the success criterion are fixed by the pre-registration and must not change.

    python paper-decoding/scripts/q1_math_replication_analysis.py --config experiments/q1-math/math-transfer-q1-v2-replication.json
    python paper-decoding/scripts/q1_math_replication_analysis.py --cache <analysis-cache.npz> --out <dir>   # endpoints only
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import q1_math_analysis  # noqa: E402
from review_math_exploratory import atomic, ci, per_problem, sha  # noqa: E402

PREREGISTRATION = 'experiments/q1-math/REPLICATION-PREREGISTRATION.md'
WEIGHTS = (0.5, 0.75)
BUDGETS = (2, 3, 5, 9, 17, 33)
PRIMARY = (0.5, 5)
DRAWS = 10_000
SEED = 20261110
SCALE = 1024            # brevity training scale: short = -tokens/1024
THRESHOLD = 1024        # E3 usefulness threshold in body tokens
SCREEN_E1 = 0.321       # screen primary-cell point estimate, units of 1e-2


def endpoints(cache):
    z = np.load(cache)
    problems = len(z['prompt_ids'])
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, problems, size=(DRAWS, problems))
    cells = []
    for w in WEIGHTS:
        lr, correct, length = z[f'log_rho_w{w:g}'], z[f'correct_w{w:g}'], z[f'length_w{w:g}']
        short = -length / SCALE
        reward = w * correct + (1 - w) * short
        useful = correct * (length <= THRESHOLD)
        for M in BUDGETS:
            s = per_problem(lr, {'reward': reward, 'correct': correct, 'short': short, 'length': length, 'useful': useful}, M)
            r, u, dl = ci(s['reward'], idx), ci(s['useful'], idx), ci(s['length'], idx)
            cells.append(dict(weight=w, M=M, d_reward=100 * r[0], d_reward_lo=100 * r[1], d_reward_hi=100 * r[2],
                              accuracy_part=100 * w * float(s['correct'].mean()),
                              length_part=100 * (1 - w) * float(s['short'].mean()),
                              d_length=dl[0], d_length_lo=dl[1], d_length_hi=dl[2],
                              d_useful_pp=100 * u[0], d_useful_lo=100 * u[1], d_useful_hi=100 * u[2],
                              mh_useful=100 * float((s['sir_useful'] + s['useful']).mean()),
                              sir_useful=100 * float(s['sir_useful'].mean())))
    primary = next(c for c in cells if (c['weight'], c['M']) == PRIMARY)
    e1 = dict(cell=dict(weight=PRIMARY[0], M=PRIMARY[1]), d_reward=primary['d_reward'],
              interval=[primary['d_reward_lo'], primary['d_reward_hi']],
              confirmed=bool(primary['d_reward'] > 0 and primary['d_reward_lo'] > 0),
              criterion='positive point estimate and 95% paired whole-problem bootstrap interval excluding 0')
    e2 = dict(positive_point_estimates=int(sum(c['d_reward'] > 0 for c in cells)),
              intervals_excluding_zero=int(sum(c['d_reward_lo'] > 0 or c['d_reward_hi'] < 0 for c in cells)),
              intervals_above_zero=int(sum(c['d_reward_lo'] > 0 for c in cells)), cells=len(cells))
    e3 = dict(threshold_tokens=THRESHOLD, positive_point_estimates=int(sum(c['d_useful_pp'] > 0 for c in cells)),
              intervals_above_zero=int(sum(c['d_useful_lo'] > 0 for c in cells)))
    e4 = dict(screen_d_reward=SCREEN_E1, screen_inside_replication_interval=bool(e1['interval'][0] <= SCREEN_E1 <= e1['interval'][1]),
              accuracy_part=primary['accuracy_part'], length_part=primary['length_part'],
              d_length_tokens=primary['d_length'], d_length_interval=[primary['d_length_lo'], primary['d_length_hi']])
    return dict(problems=problems, cells=cells, E1=e1, E2=e2, E3=e3, E4=e4)


def fmt(m, lo, hi, digits=3):
    return f'{m:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]'


def report(result, out, frozen_summary, source):
    e1, e2, e3, e4 = result['E1'], result['E2'], result['E3'], result['E4']
    verdict = 'CONFIRMED' if e1['confirmed'] else 'NOT CONFIRMED'
    lines = [f'# Pre-registered replication endpoints: E1 {verdict}', '',
             f"Pre-registration: {PREREGISTRATION}. Data: {source} ({result['problems']} problems x 64 proposals per weight). "
             f'All contrasts are integrated MH minus SIR on identical pools, as in the frozen screen analysis. Intervals '
             f'are 95% paired whole-problem bootstrap percentile intervals, {DRAWS:,} draws, seed {SEED}. Reward '
             f'r_w = w*correct + (1-w)*(-tokens/{SCALE}), reported in units of 1e-2 (accuracy counts 100).', '']
    if frozen_summary is not None:
        lines += ['## Frozen screen analysis on this cohort (not an endpoint)', '', '```',
                  json.dumps(frozen_summary['decision'], indent=2), '```', '']
    lines += [f"## E1 (primary, w = {e1['cell']['weight']:g}, M = {e1['cell']['M']}): {verdict}", '',
              f"Δr = {fmt(e1['d_reward'], *e1['interval'])} (1e-2 units). Criterion: {e1['criterion']}.", '',
              '## E2 (secondary, descriptive): Δr in all 12 cells', '',
              '| w | M | Δr [95% CI] | w·Δcorrect | (1-w)·Δshort | Δ tokens [95% CI] |', '|---:|---:|---|---:|---:|---|']
    for c in result['cells']:
        lines.append(f"| {c['weight']:g} | {c['M']} | {fmt(c['d_reward'], c['d_reward_lo'], c['d_reward_hi'])} | "
                     f"{c['accuracy_part']:+.3f} | {c['length_part']:+.3f} | "
                     f"{fmt(c['d_length'], c['d_length_lo'], c['d_length_hi'], 2)} |")
    lines += ['', f"Positive point estimates: {e2['positive_point_estimates']}/{e2['cells']}; intervals excluding 0: "
                  f"{e2['intervals_excluding_zero']}/{e2['cells']} (above 0: {e2['intervals_above_zero']}). No multiplicity "
                  'correction; descriptive only.', '',
              f'## E3 (secondary, descriptive): Δ of correct ∧ (tokens ≤ {THRESHOLD}), percentage points', '',
              '| w | M | Δ useful (pp) [95% CI] | MH / SIR useful (%) |', '|---:|---:|---|---|']
    for c in result['cells']:
        lines.append(f"| {c['weight']:g} | {c['M']} | {fmt(c['d_useful_pp'], c['d_useful_lo'], c['d_useful_hi'])} | "
                     f"{c['mh_useful']:.2f} / {c['sir_useful']:.2f} |")
    lines += ['', f"Positive point estimates: {e3['positive_point_estimates']}/{e2['cells']}; intervals above 0: "
                  f"{e3['intervals_above_zero']}/{e2['cells']}.", '',
              '## E4 (consistency with the screen)', '',
              f"Screen primary-cell estimate +{SCREEN_E1:.3f} lies {'inside' if e4['screen_inside_replication_interval'] else 'outside'} "
              f"the replication interval {fmt(e1['d_reward'], *e1['interval'])}. Decomposition at the primary cell: "
              f"accuracy part {e4['accuracy_part']:+.3f}, length part {e4['length_part']:+.3f}; Δ tokens "
              f"{fmt(e4['d_length_tokens'], *e4['d_length_interval'], 2)}.", '',
              '## Interpretation (fixed in advance)', '']
    if e1['confirmed']:
        lines.append('E1 is confirmed: the ρ-aligned shift of MH over SIR has a reliable sign on fresh problems. Its magnitude '
                     'is small in reward units, so this does not establish a practical accuracy gain.')
    else:
        lines.append('E1 is not confirmed: the exploratory weighted-reward finding did not replicate on fresh problems, and the '
                     'weighted reward is dropped from the referee reply.')
    lines += ['', 'Provenance: preregistered.json.', '']
    (out / 'PREREGISTERED.md').write_text('\n'.join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='experiments/q1-math/math-transfer-q1-v2-replication.json')
    ap.add_argument('--cache', help='skip the frozen analysis and read this analysis-cache.npz (testing)')
    ap.add_argument('--out', help='output directory; required with --cache')
    a = ap.parse_args(argv)
    start = time.monotonic()
    if a.cache:
        if not a.out:
            ap.error('--out is required with --cache')
        cache, out, frozen_summary, source = Path(a.cache), Path(a.out), None, a.cache
    else:
        config = json.loads((ROOT / a.config).read_text())
        rc = q1_math_analysis.main(['--config', a.config])
        if rc:
            return rc
        out = ROOT / q1_math_analysis.OUT.format(task=config['task'])
        cache = out / 'analysis-cache.npz'
        frozen_summary = json.loads((out / 'summary.json').read_text())
        source = f"{a.config} -> {cache.relative_to(ROOT)}"
    out.mkdir(parents=True, exist_ok=True)
    result = endpoints(cache)
    report(result, out, frozen_summary, source)
    result['provenance'] = dict(
        cache=str(cache), cache_sha256=sha(cache), preregistration=PREREGISTRATION,
        preregistration_sha256=sha(ROOT / PREREGISTRATION), script_sha256=sha(__file__),
        frozen_analysis_sha256=sha(HERE / 'q1_math_analysis.py'), seed=SEED, draws=DRAWS, scale=SCALE,
        threshold=THRESHOLD, screen_e1=SCREEN_E1, frozen_decision=None if frozen_summary is None else frozen_summary['decision'],
        numpy_version=np.__version__, seconds=time.monotonic() - start)
    atomic(out / 'preregistered.json', result)
    print(json.dumps(dict(E1=result['E1'], out=str(out))))
    return 0


if __name__ == '__main__':
    sys.exit(main())
