"""Train and evaluate cap-1024 binary-128 and continuous brevity variants."""
import argparse
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/llm-regularised'
OUT=ROOT/'results/llm-regularised-brevity-variants1024'
POOL=RUN/'binary1024-training-candidates'


def worker(reward):
    name=f'brevity1024-{reward}-beta0.1-r16'
    directory=RUN/'training'/name
    if not (directory/'complete.json').exists():
        args=['scripts/llm_regularised_train.py','--candidates',str(POOL),'--reward',reward,
              '--batch','4','--accumulation','8','--run-name',name]
        checkpoints=sorted(directory.glob('step-*/training_state.pt'),key=lambda p:int(p.parent.name.split('-')[1]))
        if checkpoints:args+=['--resume',str(checkpoints[-1].parent)]
        subprocess.run([sys.executable,*args],cwd=ROOT,check=True)
    folder=RUN/f'brevity1024-validation-{reward}'
    manifest=folder/'manifest-00.json'
    if not manifest.exists() or json.loads(manifest.read_text()).get('status')!='complete':
        subprocess.run([sys.executable,'scripts/llm_regularised_candidates.py','--split','validation',
            '--cap','1024','--batch','128','--samples','4','--limit','128',
            '--adapter',str(directory/'adapter'),'--run-name',folder.name],cwd=ROOT,check=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--worker',choices=['short128','short']);args=ap.parse_args()
    if args.worker:
        worker(args.worker);return
    OUT.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(ROOT))
    from llm_regularised_train import preferences
    counts={r:preferences(POOL,r,20260915,10000)[1] for r in ['short128','short']}
    state=dict(stage='training_and_validation',started_unix=time.time(),cap=1024,
        rewards={'short128':'int(L < 128)','short':'-L/1024'},preference_counts=counts,
        seed=20260915,beta=.1,rank=16,lr=5e-6,batch=4,accumulation=8,epochs=1,
        validation_prompts=128,validation_samples=4,official_test_accessed=False)
    def save(**updates):
        state.update(updates,updated_unix=time.time())
        (OUT/'status.json').write_text(json.dumps(state,indent=2)+'\n');print(json.dumps(updates),flush=True)
    save(preference_counts=counts)
    jobs=[]
    try:
        for gpu,reward in enumerate(['short128','short']):
            if not counts[reward]['selected_pairs']:raise RuntimeError(f'No preferences for {reward}')
            log=(OUT/f'{reward}.log').open('a',buffering=1)
            env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'HF_HUB_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false'}
            p=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--worker',reward],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            jobs.append((p,log,reward))
        while any(p.poll() is None for p,_,_ in jobs):
            if any(p.poll() not in (None,0) for p,_,_ in jobs):raise RuntimeError('A variant worker failed; see logs')
            time.sleep(5)
        if any(p.returncode for p,_,_ in jobs):raise RuntimeError('A variant worker failed; see logs')
        save(stage='analysis')
        subprocess.run([sys.executable,'scripts/llm_regularised_brevity_variants_report.py'],cwd=ROOT,check=True)
        save(stage='complete',report=str(OUT/'REPORT.md'))
    except Exception as exc:
        save(stage='failed',error=str(exc));raise
    finally:
        for p,log,_ in jobs:
            if p.poll() is None:os.killpg(p.pid,signal.SIGTERM);p.wait()
            log.close()


if __name__=='__main__':main()
