"""Run the two-GPU HH development cap/scoring pilot, resumably."""
import json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.certificates.common import atomic,sha
OUT=ROOT/'results/certificates/hh-rlhf'

def command(args,gpu=0,logname='pilot-score.log'):
    with (OUT/logname).open('a') as log:
        subprocess.run([sys.executable,*args],cwd=ROOT,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'HF_HUB_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false'},stdout=log,stderr=subprocess.STDOUT,check=True)

def generate(split,cap):
    jobs=[]
    try:
        for gpu in [0,1]:
            log=(OUT/f'{split}-cap{cap}-gpu{gpu}.log').open('a')
            cmd=[sys.executable,'scripts/hh_rlhf/candidates.py','--split',split,'--cap',str(cap),'--shard',str(gpu),'--shards','2']
            p=subprocess.Popen(cmd,cwd=ROOT,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'HF_HUB_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false'},stdout=log,stderr=subprocess.STDOUT);jobs.append((p,log))
        while any(p.poll() is None for p,_ in jobs):
            if any(p.poll() not in (None,0) for p,_ in jobs):raise RuntimeError('Candidate worker failed; inspect logs')
            time.sleep(5)
        if any(p.returncode for p,_ in jobs):raise RuntimeError('Candidate worker failed')
    finally:
        for p,log in jobs:
            if p.poll() is None:p.terminate();p.wait()
            log.close()

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    atomic(OUT/'stages/pilot-launch.json',dict(command=sys.argv,source_sha256={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'scripts/hh_rlhf').glob('*.py')},started_unix=time.time()))
    try:
        for cap in [256,128]:
            atomic(OUT/'status.json',dict(stage='pilot-generation',cap=cap,updated_unix=time.time()))
            generate('pilot',cap)
            folder=f'runs/certificates/hh-rlhf/candidates/reference-pilot-cap{cap}'
            atomic(OUT/'status.json',dict(stage='pilot-reward-scoring',cap=cap,updated_unix=time.time()))
            command(['scripts/hh_rlhf/score.py','--folder',folder],logname=f'pilot-score-cap{cap}.log')
            summary=json.loads((ROOT/folder/'scored/summary.json').read_text())
            if set(summary['counts'].values())!={512}:raise ValueError('Incomplete pilot scoring')
            rate=max(summary['overflow'][n]/summary['counts'][n] for n in summary['counts'])
            if rate<=.01:break
        decision=dict(cap=cap,overflow_rate=rate,counts=summary['counts'],source='128 development prompts x 4 reference responses',
            cap_gate_passed=rate<=.01,manual_reward_audit_pending=True)
        atomic(OUT/'stages/pilot.json',decision)
        atomic(OUT/'status.json',dict(stage='pilot-complete-awaiting-review',decision=decision,updated_unix=time.time()))
    except Exception as e:
        atomic(OUT/'status.json',dict(stage='failed',error=str(e),updated_unix=time.time()));raise
if __name__=='__main__':main()
