"""Freeze a Q1 MATH pilot manifest once, before any efficacy generation.

    python scripts/q1_math/manifest.py [--version 2]            # write once; refuses to change it
    python scripts/q1_math/manifest.py [--version 2] --check    # list pilot sources changed since freezing

Version 1 is the original pilot (closed: its feasibility gate failed on 2026-11-07). Version 2
adds the forced boxed read-off and a fresh feasibility cohort; everything else is unchanged.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from harness.math_grader import GRADER_VERSION  # noqa: E402
from scripts.certificates.common import sha  # noqa: E402

PATH = 'experiments/q1-math/PILOT-MANIFEST.json'
SOURCES = ['harness/math_grader.py', 'harness/selection_alignment.py', 'harness/paired_objective.py',
           'harness/gemma_product.py', 'scripts/certificates/generate.py', 'scripts/certificates/run.py',
           'scripts/certificates/common.py', 'scripts/output_evaluation/replay.py',
           'scripts/q1_math/prepare.py', 'scripts/q1_math/records.py', 'scripts/q1_math/feasibility.py',
           'scripts/q1_math/manifest.py', 'paper-decoding/scripts/q1_math_analysis.py',
           'experiments/q1-math/math-transfer-q1-feasibility.json']
DATA = ['data/q1-math/source.json', 'data/q1-math/cohorts.json', 'data/q1-math/screen.jsonl',
        'data/q1-math/replication.jsonl', 'data/q1-math/feasibility.jsonl']
DESIGN = ['paper-decoding/docs/Q1-MATH-PILOT-HANDOFF.md', 'paper-decoding/REVIEW-EXPERIMENT-DESIGN.md',
          'paper-decoding/review-experiment-design/review-2026-11-07/REVIEW.md']
VERSIONS = {
    1: dict(path=PATH, main='experiments/q1-math/math-transfer-q1.json', sources=SOURCES, data=DATA, design=DESIGN),
    2: dict(path='experiments/q1-math/PILOT-MANIFEST-v2.json', main='experiments/q1-math/math-transfer-q1-v2.json',
            sources=[s for s in SOURCES if not s.startswith('experiments/')]
            + ['harness/forced_readout.py', 'scripts/q1_math/generate.py',
               'experiments/q1-math/math-transfer-q1-v2-feasibility.json'],
            data=DATA + ['data/q1-math/feasibility-v2.jsonl', 'data/q1-math/cohorts-v2.json'],
            design=['paper-decoding/REVIEW-EXPERIMENT-DESIGN.md', 'experiments/q1-math/V2-FORCED-READOUT.md'],
            predecessor=dict(
                manifest=PATH, git_revision='627befc69ef50e80d7221bc9209f5f00b4abe713',
                outcome='feasibility gate failed on 2026-11-07: invalid answers 90.6% (w=0.5) and 98.4% '
                        '(w=0.75) because the policies rarely emit \\boxed{} or #### on MATH prompts; the '
                        'screen was never released and no screen problem was generated',
                feasibility_cohort_use='data/q1-math/feasibility.jsonl was also used for the marker '
                                       'ablation and forced-suffix diagnostics that motivated v2; it is '
                                       'retired and replaced by data/q1-math/feasibility-v2.jsonl'),
            readout=dict(
                suffix='\nFinal answer: $\\boxed{', cap=48, decoding='greedy under the same product',
                mechanism='after the body ends (sampled EOS, which is scored but not fed, or the cap), the '
                          'suffix is teacher-forced and the product decodes greedily for at most 48 tokens '
                          'or until EOS (harness/forced_readout.py, scripts/q1_math/generate.py)',
                target='the readout is a deterministic function of (prompt, body) and contributes nothing '
                       'to log rho, log q or log pi, so the sequence-level target over bodies, the proposal '
                       'and the MH acceptance ratio are those of v1; the readout only serves the grader',
                graded_text='body + suffix + readout (scripts/q1_math/records.py graded_text); the grader '
                            'takes the last \\boxed{}, which is the readout unless it is unterminated, in '
                            'which case the body is parsed as in v1 and an absent answer is invalid',
                diagnostic='on 4 v1 feasibility problems x 8 recorded bodies x 2 weights the forced suffix '
                           'restated a correct answer in 64/64 cases; forcing "\\n#### " worked in 16/64')),
}
DECISION_RULE = dict(
    target=0.02, nominate_net=0.01, screen_problems=100, screen_cells=12,
    interval='95% percentile interval, 10,000 paired whole-problem bootstrap draws',
    cells='each accuracy weight w in {0.5, 0.75} and budget M in {2, 3, 5, 9, 17, 33}; M=1 is a control',
    net_lo_adj='lower 0.025/12 percentile of the net bootstrap (Bonferroni across the 12 screen cells), '
               'because nomination selects one cell from the grid',
    no_opportunity='B_hi < target',
    nominate='net >= nominate_net and net_lo_adj > 0 and net_hi >= target',
    stop_alignment='B_hi >= target and net_hi < target (the net gain is convincingly below the practical target)',
    inconclusive='any other cell',
    overall=['replicate: any nominate cell; choose the largest net_lo_adj, ties to smaller M then smaller w',
             'resolve_uncertainty: else any inconclusive cell; for each, with se = (net_hi - net_lo)/3.92, the '
             'total problems at which the expected adjusted lower bound clears 0 (needs net > 0: '
             'n = screen_problems * (z_adj se / net)^2, z_adj = Phi^-1(1 - 0.025/screen_cells)) or the expected '
             'upper bound falls below target (n = screen_problems * (1.96 se / (target - net))^2), whichever '
             'is smaller; report every inconclusive cell and recommend the cell with the largest net',
             'stop: otherwise; reason opportunity if every cell has B below target at its point estimate, else '
             'positive_subtarget if some cell has net_lo_adj > 0, else alignment'])
FEASIBILITY_GATE = dict(max_invalid=0.25, rule='if the invalid-answer rate exceeds 25% at either weight, the '
                        'main screen is not released; report and stop rather than change the prompt or grader')


def build(root, version=1):
    v = VERSIONS[version]
    main = json.loads((root / v['main']).read_text())
    if main['status'] != 'draft' or main['cap'] is not None:
        raise ValueError('Freeze the manifest before the feasibility step fixes the cap')
    if (version == 2) != isinstance(main.get('readout'), dict):
        raise ValueError('Version 2 requires a readout block in the main configuration; version 1 forbids it')
    dirty = subprocess.run(['git', 'status', '--porcelain', '--', *v['sources'], *v['data']], cwd=root,
                           capture_output=True, text=True).stdout.splitlines()
    task = main['task']
    manifest = dict(
        pilot=task, version=version, stage='initial development screen', status='frozen before any generation',
        policies=dict(base=main['base'], adapters=main['adapters'], specialists=main['specialists'],
                      hashes='recorded by the generator in runs/certificates/'
                             f'{task}/w*/manifest-shard*.json on the execution host'),
        git_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
        dirty_sources_at_freeze=dirty,
        source_sha256={p: sha(root / p) for p in v['sources']},
        data_sha256={p: sha(root / p) for p in v['data']},
        design_sha256={p: sha(root / p) for p in v['design']},
        main_config_draft=main,
        prompt_template=main['prompt_template'],
        grader=dict(version=GRADER_VERSION, path='harness/math_grader.py',
                    convention='last \\boxed{}/\\fbox{} answer, else a final "#### <answer>" line; '
                               'normalised string or exact rational equality; no answer = incorrect and invalid'),
        generation=dict(weights=main['weights'], proposals_per_problem=64, seed=main['seed'],
                        proposal='full-vocabulary local product (harness/gemma_product.py), thinking disabled',
                        cap_rule='feasibility at cap 2048 on the feasibility cohort (8 problems x 8 '
                                 'proposals x 2 weights); cap 1024 if <= 5% exceed 1024 tokens, else 2048 if '
                                 '<= 5% are cap-terminated at 2048, else 4096 (scripts/q1_math/feasibility.py)'),
        pools=dict(budgets=[1, 2, 3, 5, 9, 17, 33],
                   construction='floor(64/M) disjoint pools of consecutive proposal indices; remainder unused; '
                                'identical pools for MH and SIR; MH starts at the pool\'s first proposal and '
                                'makes M-1 independence proposals; selection integrated over order and acceptance'),
        weighting='pool contributions averaged within a problem, then problems averaged equally',
        bootstrap=dict(draws=10000, seed=20261107, unit='problem; all pools, weights and budgets resampled together'),
        sampled_replay=dict(problems=20, description='first 20 screen problems in cohort order',
                            budgets=[5, 17], draws_per_pool=200, seed=20261107),
        decision_rule=DECISION_RULE, feasibility_gate=FEASIBILITY_GATE,
        reserved=dict(replication='data/q1-math/replication.jsonl (100 problems, untouched by this screen)',
                      confirmation='MATH-500, subject to a power calculation from paired problem-level variance'),
        math500_prior_use='MATH-500 was used by exp66/exp67 (Qwen powered-target tier, EXP64-67-RESULTS.md). '
                          'It did not inform this configuration, but it must not be described as untouched.')
    if version == 2:
        manifest['predecessor'] = v['predecessor']
        manifest['readout'] = {**v['readout'], **main['readout']}
        manifest['generation']['proposal'] += '; body followed by the forced boxed read-off (harness/forced_readout.py)'
        manifest['generation']['cap_rule'] = manifest['generation']['cap_rule'].replace(
            'the feasibility cohort', 'data/q1-math/feasibility-v2.jsonl') + '; the cap counts body tokens only'
        manifest['grader']['convention'] = ('graded text = body + forced suffix + greedy readout; then ' +
                                            manifest['grader']['convention'])
        manifest['screen_cohort'] = 'data/q1-math/screen.jsonl, unchanged from v1 and never generated under v1'
    return manifest


def write_once(path, value):
    text = json.dumps(value, indent=2) + '\n'
    if path.exists() and path.read_text() != text:
        raise ValueError(f'{path} is frozen; it would change')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def changed_sources(root, frozen):
    current = {p: sha(root / p) if (root / p).exists() else None for p in frozen['source_sha256']}
    return sorted(p for p, h in frozen['source_sha256'].items() if current[p] != h)


def load_frozen(root, allow_drift=False, relative=PATH):
    """The frozen manifest and its source drift; refuses a missing manifest, or drift unless allowed."""
    path = Path(root) / relative
    if not path.exists():
        raise FileNotFoundError(f'{relative} is not frozen yet: run scripts/q1_math/manifest.py first')
    frozen = json.loads(path.read_text())
    drift = changed_sources(Path(root), frozen)
    if drift and not allow_drift:
        raise ValueError(f'Pilot sources changed since freezing: {drift} (rerun with --allow-drift to record it)')
    return frozen, drift


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--version', type=int, default=1, choices=sorted(VERSIONS))
    a = ap.parse_args(argv)
    relative = VERSIONS[a.version]['path']
    path = ROOT / relative
    if a.check:
        changed = changed_sources(ROOT, json.loads(path.read_text()))
        print(json.dumps(dict(manifest=relative, changed_since_freeze=changed)))
        return 1 if changed else 0
    if path.exists():
        print(f'{relative} already frozen; use --check', file=sys.stderr)
        return 0
    write_once(path, build(ROOT, a.version))
    print(f'Wrote {relative}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
