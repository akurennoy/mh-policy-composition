"""Fetch only original GSM8K training data and freeze problem-ID splits."""
import hashlib
import json
import urllib.request
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'data/llm-regularised'
URL = 'https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT/'original-train.jsonl'
    if not target.exists():
        target.write_bytes(urllib.request.urlopen(URL, timeout=60).read())
    raw = target.read_bytes()
    problems = [dict(json.loads(line), prompt_id=f'gsm8k-train-{i:05d}') for i,line in enumerate(raw.decode().splitlines())]
    order = np.random.default_rng(20260915).permutation(len(problems))
    validation = [problems[i] for i in order[:1000]]
    training = [problems[i] for i in order[1000:5000]]
    for name, rows in [('specialist-training',training), ('validation',validation), ('pilot',validation[:16])]:
        (OUT/f'{name}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    manifest = dict(source=URL, source_sha256=hashlib.sha256(raw).hexdigest(), seed=20260915,
                    original_training_count=len(problems), specialist_training_count=len(training),
                    validation_count=len(validation), pilot_count=16, official_test_accessed=False,
                    validation_ids=[r['prompt_id'] for r in validation],
                    specialist_training_ids=[r['prompt_id'] for r in training])
    (OUT/'split-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print({k:v for k,v in manifest.items() if not k.endswith('_ids')})


if __name__ == '__main__': main()
