"""Refresh claim/report artifacts while the independent CPU/GPU jobs run."""
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/llm-regularised-expanded-probe'
validation=ROOT/'results/llm-regularised-paired-validation/summary.json'
previous=None
while True:
    try:
        state=json.loads((OUT/'status.json').read_text())
        v=json.loads(validation.read_text()) if validation.exists() else {}
        marker=(state['stage'],len(v.get('results',[])),v.get('complete',False))
        if marker!=previous:
            subprocess.run([sys.executable,'scripts/llm_regularised_claims.py'],cwd=ROOT,check=True)
            print(marker,flush=True);previous=marker
        if state['stage']=='failed' or (state['stage']=='complete' and v.get('complete')):break
    except json.JSONDecodeError:
        pass  # Producers can be replacing their small status files.
    time.sleep(30)
