"""Pin MATH train/MATH-500 and freeze outcome-independent Q1 pilot cohorts.

Run once, before any generation:
    uv run --no-project --with pyarrow python scripts/q1_math/prepare.py
Re-running verifies every hash and refuses to change a frozen file.

The v2 feasibility cohort (`feasibility-v2.jsonl`, `cohorts-v2.json`) is the next 8 problems in the
same frozen ordering after the v1 cohorts; the v1 files are re-verified, never rewritten.
"""
import hashlib
import json
import sys
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from harness.math_grader import GRADER_VERSION, is_equiv, last_boxed  # noqa: E402

OUT = ROOT / 'data/q1-math'
SEED = 20261107
SIZES = {'screen': 100, 'replication': 100, 'feasibility': 8}
EXTRA_SIZES = {'feasibility-v2': 8}  # appended slices of the same ordering; v1 files unchanged
MATH_REPO, MATH_REVISION = 'EleutherAI/hendrycks_math', '21a5633873b6a120296cce3e2df9d5550074f4a3'
MATH_TRAIN = {
    'algebra': '73347f5b55869f21ff094361025dbd12d291e971aa4d72142eacee10438e449f',
    'counting_and_probability': 'd37ae017930df41678edee50dcde18c17fb06afaff9eb505c1b95f1002bfcb31',
    'geometry': '9dbf5e5b55499e696e0ba72da9d85d4f0be3acbf7eaa6cb014b0fc78bb63784f',
    'intermediate_algebra': '0c87f3798ebdfb915b1f9b6fc13c1a8d064c3cb91631ccbe85b83ed5d71150f6',
    'number_theory': '81c08649149b39811f2d1d7ddf5dfccf6c4c8044a2e169cfb24db09160c941f4',
    'prealgebra': '765b526fb5c0b8385cb7be2c16bf4f6f28cf71f2bc15c826abfbb5fa7f8616cc',
    'precalculus': '28bb1ff95525c8d32521509bef91de76339659f5467a381e6e8deea204538f0e',
}
MATH500_REPO, MATH500_REVISION = 'HuggingFaceH4/MATH-500', '6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be'
MATH500_SHA256 = '35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132'


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def normalize_question(text):
    return ' '.join(text.split())


def gold_answer(solution):
    if sum(solution.count(k) for k in ('\\boxed', '\\fbox')) != 1:
        return None
    gold = last_boxed(solution)
    return gold if gold and gold.strip() else None


def select_cohorts(rows, excluded_questions, seed, sizes):
    """Outcome-independent cohorts: exclusions use only question text and gold format."""
    counts = Counter(normalize_question(r['question']) for r in rows)
    excluded = Counter()
    eligible = []
    for r in rows:
        q = normalize_question(r['question'])
        gold = gold_answer(r['answer'])
        if gold is None:
            excluded['gold_not_single_box'] += 1
        elif q in excluded_questions:
            excluded['external_overlap'] += 1
        elif counts[q] > 1:
            excluded['duplicate_question'] += 1
        else:
            eligible.append({**r, 'gold': gold})
    eligible.sort(key=lambda r: sha256(f"{seed}|{r['prompt_id']}".encode()))
    if sum(sizes.values()) > len(eligible):
        raise ValueError(f'{len(eligible)} eligible problems < {sum(sizes.values())} requested')
    cohorts, start = {}, 0
    for name, size in sizes.items():
        cohorts[name] = eligible[start:start + size]
        start += size
    reasons = ('gold_not_single_box', 'external_overlap', 'duplicate_question')
    return cohorts, dict(eligible=len(eligible), excluded={k: excluded[k] for k in reasons})


def _fetch(repo, revision, path, expected):
    target = OUT / 'raw' / revision[:12] / path
    if not target.exists():
        url = f'https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}'
        data = urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'q1-math-pilot'}),
                                      timeout=120).read()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    data = target.read_bytes()
    if sha256(data) != expected:
        raise ValueError(f'Hash mismatch for {repo}@{revision}/{path}')
    return data


def _write_frozen(path, text):
    if path.exists() and path.read_text() != text:
        raise ValueError(f'Frozen file would change: {path}')
    path.write_text(text)
    return sha256(text.encode())


def load_math_train():
    import io
    import pyarrow.parquet as pq
    rows = []
    for subject, expected in MATH_TRAIN.items():
        table = pq.read_table(io.BytesIO(_fetch(MATH_REPO, MATH_REVISION,
                                                f'{subject}/train-00000-of-00001.parquet', expected)))
        for i, r in enumerate(table.to_pylist()):
            rows.append(dict(prompt_id=f'math-train-{subject}-{i:05d}', question=r['problem'],
                             answer=r['solution'], level=r['level'], type=r['type']))
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_math_train()
    math500 = [json.loads(s) for s in _fetch(MATH500_REPO, MATH500_REVISION, 'test.jsonl',
                                               MATH500_SHA256).decode().splitlines()]
    gsm_train = [json.loads(s)['question'] for s in
                 (ROOT / 'data/llm-regularised/specialist-training.jsonl').read_text().splitlines()]
    excluded = {normalize_question(r['problem']) for r in math500} | {normalize_question(q) for q in gsm_train}
    every, report = select_cohorts(rows, excluded, SEED, {**SIZES, **EXTRA_SIZES})
    cohorts = {name: every[name] for name in SIZES}
    extra = {name: every[name] for name in EXTRA_SIZES}
    # Independent grader check: MATH-500 ships a separately written final answer per problem.
    agree = sum(is_equiv(gold_answer(r['solution']), r['answer']) for r in math500
                if gold_answer(r['solution']) is not None)
    single = sum(gold_answer(r['solution']) is not None for r in math500)
    self_equiv = all(is_equiv(r['gold'], r['gold']) for v in every.values() for r in v)
    if not self_equiv:
        raise ValueError('A cohort gold answer is not equivalent to itself after normalisation')
    hashes = {}
    for name, members in cohorts.items():
        hashes[f'{name}.jsonl'] = _write_frozen(OUT / f'{name}.jsonl',
                                                ''.join(json.dumps(r) + '\n' for r in members))
    source = dict(math_train=dict(repo=MATH_REPO, revision=MATH_REVISION, split='train',
                                  files={f'{s}/train-00000-of-00001.parquet': h for s, h in MATH_TRAIN.items()},
                                  rows=len(rows)),
                  math500=dict(repo=MATH500_REPO, revision=MATH500_REVISION, file='test.jsonl',
                               sha256=MATH500_SHA256, rows=len(math500)),
                  gsm8k_specialist_training=dict(path='data/llm-regularised/specialist-training.jsonl',
                                                 rows=len(gsm_train)))
    cohort_report = dict(
        seed=SEED, sizes=SIZES, order='sha256(f"{seed}|{prompt_id}") ascending', **report,
        exclusion_rules=['gold solution must contain exactly one \\boxed/\\fbox',
                         'question (whitespace-normalised) must not appear in MATH-500 or GSM8K specialist training',
                         'questions duplicated within MATH train are dropped entirely'],
        grader=dict(version=GRADER_VERSION, math500_single_box=single, math500_box_matches_answer=agree,
                    math500_rows=len(math500)),
        composition={name: dict(level=dict(sorted(Counter(r['level'] for r in v).items())),
                                type=dict(sorted(Counter(r['type'] for r in v).items())))
                     for name, v in cohorts.items()},
        ids={name: [r['prompt_id'] for r in v] for name, v in cohorts.items()},
        training_provenance_limits='Specialists were trained on GSM8K train only (split-manifest.json); '
                                   'Gemma-4 pretraining data are not auditable for MATH exposure.',
        sha256=hashes)
    _write_frozen(OUT / 'source.json', json.dumps(source, indent=2) + '\n')
    _write_frozen(OUT / 'cohorts.json', json.dumps(cohort_report, indent=2) + '\n')
    extra_hashes = {f'{name}.jsonl': _write_frozen(OUT / f'{name}.jsonl', ''.join(json.dumps(r) + '\n' for r in members))
                    for name, members in extra.items()}
    extra_report = dict(
        seed=SEED, sizes=EXTRA_SIZES, order=cohort_report['order'],
        position='the slices immediately after the v1 cohorts (screen, replication, feasibility) in the same ordering',
        reason='v1 feasibility problems were spent on the failed gate and its diagnostics; v2 needs unseen ones',
        eligible=report['eligible'], excluded=report['excluded'], exclusion_rules=cohort_report['exclusion_rules'],
        grader=dict(version=GRADER_VERSION),
        composition={name: dict(level=dict(sorted(Counter(r['level'] for r in v).items())),
                                type=dict(sorted(Counter(r['type'] for r in v).items())))
                     for name, v in extra.items()},
        ids={name: [r['prompt_id'] for r in v] for name, v in extra.items()},
        disjoint_from_v1=all(not {r['prompt_id'] for r in v} & {r['prompt_id'] for c in cohorts.values() for r in c}
                             for v in extra.values()),
        sha256=extra_hashes)
    if not extra_report['disjoint_from_v1']:
        raise ValueError('v2 feasibility cohort overlaps a v1 cohort')
    _write_frozen(OUT / 'cohorts-v2.json', json.dumps(extra_report, indent=2) + '\n')
    print(json.dumps(dict(rows=len(rows), **report, math500_box_matches_answer=f'{agree}/{single}',
                          extra={k: len(v) for k, v in extra.items()})))


if __name__ == '__main__':
    main()
