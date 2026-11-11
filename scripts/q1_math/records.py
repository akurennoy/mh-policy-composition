"""Load and verify immutable Q1 MATH generation records; grade them with the frozen grader."""
import json
from pathlib import Path

import numpy as np

from harness.math_grader import extract_answer, grade, normalize

IDENTITY_TOL = 1e-6


def cohort(root, config):
    rows = [json.loads(s) for s in (Path(root) / config['prompts']).read_text().splitlines()]
    if len(rows) != config['prompt_count'] or len({r['prompt_id'] for r in rows}) != len(rows):
        raise ValueError('Cohort size or prompt IDs do not match the configuration')
    return rows


def proposals_per_problem(config):
    return config['replications'] * config['groups_per_replication'] * (config['n_max'] + 1)


def weight_dir(root, config, weight):
    return Path(root) / 'runs/certificates' / config['task'] / f'w{weight:g}'


def missing_problems(root, config, weight):
    base = weight_dir(root, config, weight)
    return [p['prompt_id'] for p in cohort(root, config) if not any((base / p['prompt_id']).glob('batch-*.json'))]


def graded_text(row, readout):
    """The text the grader sees. With a readout design: body, forced suffix, greedy readout."""
    r = row.get('readout')
    if readout is None:
        if r is not None:
            raise ValueError('Record carries a readout but the configuration has none')
        return row['text']
    if r is None or r['suffix'] != readout['suffix'] or r['cap'] != int(readout['cap']):
        raise ValueError('Record readout does not match the configured suffix and cap')
    if r['termination'] not in ('eos', 'cap') or not 1 <= len(r['token_ids']) <= r['cap']:
        raise ValueError('Invalid readout termination or length')
    return row['text'] + r['suffix'] + r['text']


def decode_steps(row, readout):
    """Decoder steps the row occupied: body tokens, plus the forced suffix and readout when present."""
    if readout is None:
        return len(row['token_ids'])
    return len(row['token_ids']) + len(row['readout']['suffix_token_ids']) + len(row['readout']['token_ids'])


def load_weight(root, config, weight):
    """Graded (P, K) arrays in cohort order; refuses incomplete, duplicated or inconsistent records."""
    problems, k = cohort(root, config), proposals_per_problem(config)
    base = weight_dir(root, config, weight)
    readout = config.get('readout')
    weights = np.array([weight, 1 - weight])
    names = ('log_rho', 'correct', 'length', 'invalid', 'cap', 'boxed', 'body_boxed', 'readout_cap', 'steps')
    fields = {n: np.zeros((len(problems), k)) for n in names}
    answers = np.full((len(problems), k), '', dtype=object)
    for i, p in enumerate(problems):
        rows = [r for f in sorted((base / p['prompt_id']).glob('batch-*.json')) for r in json.loads(f.read_text())]
        if sorted(r['proposal'] for r in rows) != list(range(k)) or any(r['prompt_id'] != p['prompt_id'] for r in rows):
            raise ValueError(f"{p['prompt_id']} at w={weight:g}: expected proposals 0..{k - 1}")
        for r in sorted(rows, key=lambda r: r['proposal']):
            j = r['proposal']
            error = float(weights @ np.asarray(r['log_pi'])) - r['log_q'] - r['log_rho']
            if len(r['log_pi']) != 2 or abs(error) > IDENTITY_TOL:
                raise ValueError(f"{r['rollout_id']}: log-probability identity violated ({error:.3g})")
            text = graded_text(r, readout)
            g = grade(text, p['gold'], r['token_ids'], config['cap'], r['termination'])
            fields['log_rho'][i, j] = r['log_rho']
            fields['correct'][i, j] = g['correct']
            fields['length'][i, j] = g['length']
            fields['invalid'][i, j] = g['invalid']
            fields['cap'][i, j] = g['cap_terminated']
            fields['boxed'][i, j] = g['marker'] == 'boxed'
            fields['body_boxed'][i, j] = extract_answer(r['text'])[1] == 'boxed'
            fields['readout_cap'][i, j] = readout is not None and r['readout']['termination'] == 'cap'
            fields['steps'][i, j] = decode_steps(r, readout)
            answer = extract_answer(text)[0]
            answers[i, j] = '' if answer is None else normalize(answer)
    if not np.all(np.isfinite(fields['log_rho'])):
        raise ValueError('Non-finite log rho')
    batch = config['batch']
    # The decoder keeps stepping finished rows until its whole batch ends, so charge batch x longest row.
    charged = sum(2 * len(chunk) * chunk.max() for row in fields['steps']
                  for chunk in (row[s:s + batch] for s in range(0, k, batch)))
    return dict(prompt_ids=[p['prompt_id'] for p in problems], answers=answers.astype(str),
                charged_policy_evaluations=int(charged), **fields)


def batch_seconds(log_dir, task_weights):
    """Per-weight generation seconds from run.py's per-GPU status logs, when present."""
    out = {}
    for w in task_weights:
        total, found = 0.0, False
        for log in sorted(Path(log_dir).glob(f'w{w:g}-gpu*.log')):
            for line in log.read_text(errors='replace').splitlines():
                if line.startswith('{') and '"batch_seconds"' in line:
                    total += json.loads(line)['batch_seconds']
                    found = True
        out[f'{w:g}'] = total if found else None
    return out
