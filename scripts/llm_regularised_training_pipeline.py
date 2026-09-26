"""Two-B200 generation/training pilot, with saved status and validation gates.

Stops before estimator/test evaluation: specialist quality must be assessed
and the regularised-objective estimator still needs broader coverage validation.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/llm-regularised'
STATUS=ROOT/'results/llm-regularised-validation/llm-pilot-status.json'
PYTHON=sys.executable


def main():
    RUN.mkdir(parents=True,exist_ok=True)
    status=dict(stage='starting',started_unix=time.time(),gpus=[0,1],generation_cap=512,
                reasoning_mode=False,beta=.1,rank=16,epochs=1,learning_rate=5e-6,
                stop_before='estimator pilot and official test evaluation')
    def save(**values):
        status.update(values); status['updated_unix']=time.time()
        STATUS.write_text(json.dumps(status,indent=2)+'\n')
        print(json.dumps(status),flush=True)
    def stage(name, commands):
        save(stage=name)
        jobs=[]
        try:
            for gpu,args in commands:
                env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'HF_HUB_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false'}
                log=(RUN/f'{name}-gpu{gpu}.log').open('a',buffering=1)
                process=subprocess.Popen([PYTHON,*args],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                jobs.append((process,log,gpu))
            while any(p.poll() is None for p,_,_ in jobs):
                failed=[gpu for p,_,gpu in jobs if p.poll() not in (None,0)]
                if failed: raise RuntimeError(f'{name} failed on GPU {failed}')
                time.sleep(5)
            for p,_,gpu in jobs:
                if p.returncode: raise RuntimeError(f'{name} failed on GPU {gpu}')
        finally:
            for p,log,_ in jobs:
                if p.poll() is None:
                    p.terminate(); p.wait()
                log.close()
    try:
        stage('candidate-generation',[(gpu,['scripts/llm_regularised_candidates.py','--split','specialist-training',
              '--cap','512','--batch','128','--shard',str(gpu),'--shards','2']) for gpu in [0,1]])
        from llm_regularised_train import preferences
        folder=RUN/'specialist-training-cap512'
        counts={reward:preferences(folder,reward,20260915,10000)[1] for reward in ['correct','short']}
        save(preference_counts=counts)
        # A deficient correctness dataset is reported; ties are never padded.
        if min(c['selected_pairs'] for c in counts.values()) < 500:
            save(stage='needs_training_design_review',reason='Fewer than 500 informative pairs for a specialist')
            return
        stage('specialist-training',[(gpu,['scripts/llm_regularised_train.py','--candidates',str(folder),
              '--reward',reward]) for gpu,reward in enumerate(['correct','short'])])
        stage('specialist-validation',[(gpu,['scripts/llm_regularised_candidates.py','--split','pilot',
              '--cap','512','--batch','64','--adapter',str(RUN/f'training/{reward}-beta0.1-r16/adapter'),
              '--run-name',f'validation-{reward}']) for gpu,reward in enumerate(['correct','short'])])
        metrics={}
        for name,folder_name in [('reference','pilot-cap512'),('correct','validation-correct'),('short','validation-short')]:
            rows=[json.loads(line) for line in (RUN/folder_name/'shard-00.jsonl').read_text().splitlines()]
            metrics[name]={k:sum(r['metrics'][k] for r in rows)/len(rows) for k in ['correct','length','invalid','empty','cap_terminated']}
            metrics[name]['responses']=len(rows)
        save(stage='specialists_ready_for_validation_review',validation_metrics=metrics,
             reason='Review accuracy/length trade-off and invalid rates before locking specialists; no test evaluation has run')
    except Exception as exc:
        save(stage='failed',error=str(exc))
        raise


if __name__=='__main__': main()
