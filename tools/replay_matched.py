"""Reaggregate manuscript matched-budget tables from per-batch histogram caches."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'paper-decoding/enumerable-follow-up'),str(ROOT)]
from report import comparisons
comparisons()
print('Regenerated matched-budget tables and sensitivity figures.')
