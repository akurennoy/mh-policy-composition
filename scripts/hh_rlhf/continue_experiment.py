"""Immutable JSON and output-degeneration checks used by specialist training."""
import json, collections
from scripts.certificates.common import atomic

def frozen_json(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f'Frozen artifact changed: {path}')
    else:
        atomic(path, value)

def degeneration(rows):
    repeated = 0
    for row in rows:
        ids = row['token_ids']
        if len(ids) >= 32:
            counts = collections.Counter(tuple(ids[i:i+4]) for i in range(len(ids)-3))
            repeated += max(counts.values())*4 > len(ids)/2
    empty = sum(not r['text'].strip() for r in rows)
    return dict(empty=empty, repetitive=repeated, count=len(rows),
                passed=empty/len(rows) <= .01 and repeated/len(rows) <= .01)
