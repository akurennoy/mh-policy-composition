import json
from pathlib import Path

import numpy as np

READOUT = {'suffix': '\nFinal answer: $\\boxed{', 'cap': 48}


def make_tree(root, task='synthetic-q1', problems=6, proposals=64, weights=(0.5, 0.75), cap=1024,
              log_rho=None, correct=None, length=None, invalid=None, seed=0, readout=None):
    """Synthetic config, cohort and generate.py-shaped records satisfying the log-probability identity.

    log_rho/correct/length: callables (weight, problem, proposal, rng) -> value.
    With `readout`, the body carries no marker and the answer lives in the record's readout block,
    as scripts/q1_math/generate.py writes it; an invalid row has an unterminated readout.
    """
    root, rng = Path(root), np.random.default_rng(seed)
    log_rho = log_rho or (lambda w, i, j, r: r.normal())
    correct = correct or (lambda w, i, j, r: int(r.random() < 0.5))
    length = length or (lambda w, i, j, r: int(r.integers(20, 200)))
    invalid = invalid or (lambda w, i, j, r: False)
    cohort = [dict(prompt_id=f'math-train-x-{i:05d}', question=f'Q{i}', answer=f'\\boxed{{{i + 1}}}', gold=str(i + 1))
              for i in range(problems)]
    (root / 'data').mkdir(parents=True, exist_ok=True)
    (root / 'data/cohort.jsonl').write_text(''.join(json.dumps(p) + '\n' for p in cohort))
    config = dict(task=task, status='ready', prompts='data/cohort.jsonl', prompt_count=problems,
                  weights=list(weights), cap=cap, replications=1, groups_per_replication=1,
                  n_max=proposals - 1, batch=proposals)
    if readout is not None:
        config['readout'] = readout
    (root / 'config.json').write_text(json.dumps(config))
    for w in weights:
        for i, p in enumerate(cohort):
            rows = []
            for j in range(proposals):
                lr, ok, n = float(log_rho(w, i, j, rng)), int(correct(w, i, j, rng)), int(length(w, i, j, rng))
                termination = 'cap' if n >= cap else 'eos'
                n = min(n, cap)
                log_pi = rng.normal(-50, 5, size=2).tolist()
                answer = p['gold'] if ok else str(int(p['gold']) + 1000)
                bad = invalid(w, i, j, rng)
                row = dict(rollout_id=f"{p['prompt_id']}:{j}", prompt_id=p['prompt_id'], proposal=j,
                           token_ids=list(range(n)), termination=termination,
                           log_rho=lr, log_q=w * log_pi[0] + (1 - w) * log_pi[1] - lr, log_pi=log_pi)
                if readout is None:
                    row['text'] = 'no final answer' if bad else f'work \\boxed{{{answer}}}'
                else:
                    row['text'] = f'work, so the answer is {answer}'
                    row['readout'] = dict(suffix=readout['suffix'], suffix_token_ids=[10, 11, 12], cap=readout['cap'],
                                          token_ids=[1, 2, 3] if not bad else list(range(readout['cap'])),
                                          text='unterminated' if bad else f'{answer}}}$',
                                          termination='cap' if bad else 'eos')
                rows.append(row)
            path = root / 'runs/certificates' / task / f'w{w:g}' / p['prompt_id'] / 'batch-0000.json'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(rows))
    return config
