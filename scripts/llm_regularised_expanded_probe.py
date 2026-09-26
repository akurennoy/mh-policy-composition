"""Frozen larger-prompt probe and selected 4096-draw sensitivity extension."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/llm-regularised-expanded-probe'
RUN=ROOT/'runs/llm-regularised'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    common=['scripts/llm_regularised_pilot_rollouts.py','--cap','1024',
            '--correct-training',str(RUN/'training/binary1024-correct-beta0.1-r16'),
            '--short-training',str(RUN/'training/brevity1024-short-beta0.1-r16')]
    ids=json.loads((OUT/'sensitivity-prompts.json').read_text())
    selected=[a for pid in ids for a in ['--prompt-id',pid]]
    stages=[('expanded-generation',common+['--fit-size','256','--blocks','8',
             '--prompts',str(OUT/'prompts.jsonl'),'--out',str(RUN/'expanded-probe-cap1024-w0.5')]),
            ('sensitivity-generation',common+['--fit-size','4096','--out',
             str(RUN/'estimator-pilot-continuous-cap1024-w0.5')]+selected)]
    manifest=dict(started_unix=time.time(),commands={name:[[sys.executable,*cmd,'--shard',str(gpu),'--shards','2'] for gpu in [0,1]] for name,cmd in stages},
        git_revision='anonymous-release',
        hardware=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],text=True).strip(),
        packages=sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions()),
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                       [Path(__file__),ROOT/'scripts/llm_regularised_pilot_rollouts.py',ROOT/'harness/gemma_product.py',ROOT/'harness/gsm_rewards.py',ROOT/'paper-decoding/GSM8K-OUTSTANDING.md',OUT/'prompts.jsonl',OUT/'sensitivity-prompts.json']},
        official_test_accessed=False)
    (OUT/'execution-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    def status(stage,**kwargs):
        (OUT/'status.json').write_text(json.dumps(dict(stage=stage,updated_unix=time.time(),**kwargs),indent=2)+'\n')
        print(stage,flush=True)
    try:
        for name,cmd in stages:
            status(name); jobs=[]
            try:
                for gpu in [0,1]:
                    log=(OUT/f'{name}-gpu{gpu}.log').open('a',buffering=1)
                    env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'HF_HUB_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false'}
                    p=subprocess.Popen([sys.executable,*cmd,'--shard',str(gpu),'--shards','2'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                    jobs.append((p,log))
                while any(p.poll() is None for p,_ in jobs):
                    if any(p.poll() not in (None,0) for p,_ in jobs):raise RuntimeError(f'{name} failed')
                    time.sleep(5)
                if any(p.returncode for p,_ in jobs):raise RuntimeError(f'{name} failed')
            finally:
                for p,log in jobs:
                    if p.poll() is None:p.terminate();p.wait()
                    log.close()
        status('analysis')
        with (OUT/'analysis.log').open('a') as log:
            subprocess.run([sys.executable,'scripts/llm_regularised_paired_analysis.py','--expanded'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        status('complete',next_step='Review validation gates and supported-claim ledger; co-author replication remains external')
        subprocess.run([sys.executable,'scripts/llm_regularised_claims.py'],cwd=ROOT,check=True)
    except Exception as exc:
        status('failed',error=str(exc));raise


if __name__=='__main__':main()
