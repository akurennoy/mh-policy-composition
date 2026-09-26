"""Resume HH candidate generation, scoring and two independent DPO specialists."""
import json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.hh_rlhf.pilot import generate,command,OUT
from scripts.certificates.common import atomic,sha

def main():
    if (ROOT/"results/certificates/hh-rlhf/stages/modern-training-decision.json").exists():
        raise RuntimeError("Superseded: use scripts/hh_rlhf/modern_pipeline.py")
    decision=json.loads((OUT/'stages/training-decision.json').read_text());cap=decision['cap']
    if not json.loads((OUT/'stages/reward-controls.json').read_text())['passed']:raise ValueError('Reward controls failed')
    stamp=str(time.time_ns());snap=OUT/'launches'/stamp;snap.mkdir(parents=True)
    for p in (ROOT/'scripts/hh_rlhf').glob('*.py'):(snap/p.name).write_bytes(p.read_bytes())
    atomic(snap/'execution.json',dict(command=sys.argv,decision=decision,started_unix=time.time(),
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'scripts/hh_rlhf').glob('*.py')}))
    try:
        atomic(OUT/'status.json',dict(stage='training-candidate-generation',cap=cap,updated_unix=time.time()))
        generate('train',cap)
        folder=f'runs/certificates/hh-rlhf/candidates/reference-train-cap{cap}'
        atomic(OUT/'status.json',dict(stage='training-reward-scoring',cap=cap,updated_unix=time.time()))
        command(['scripts/hh_rlhf/score.py','--folder',folder],logname=f'train-score-cap{cap}.log')
        score=json.loads((ROOT/folder/'scored/summary.json').read_text())
        if set(score['counts'].values())!={16000}:raise ValueError('Incomplete training scoring')
        if max(score['overflow'][n]/score['counts'][n] for n in score['counts'])>.01:raise ValueError('Training reward overflow exceeds 1%; review cap before fitting')
        jobs=[]
        atomic(OUT/'status.json',dict(stage='specialist-dpo-training',cap=cap,updated_unix=time.time()))
        try:
            for gpu,name in enumerate(['helpfulness','harmlessness']):
                out=ROOT/'runs/certificates/hh-rlhf/training'/name
                if (out/'complete.json').exists():continue
                cmd=[sys.executable,'scripts/hh_rlhf/train.py','--candidates',folder,'--reward',name,'--run-name',name]
                checkpoints=sorted(out.glob('step-*/training_state.pt'),key=lambda p:int(p.parent.name.split('-')[1]))
                if checkpoints:cmd+=['--resume',str(checkpoints[-1].parent)]
                log=(OUT/f'train-{name}.log').open('a')
                p=subprocess.Popen(cmd,cwd=ROOT,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'HF_HUB_OFFLINE':'1'},stdout=log,stderr=subprocess.STDOUT);jobs.append((p,log))
            while any(p.poll() is None for p,_ in jobs):
                if any(p.poll() not in (None,0) for p,_ in jobs):raise RuntimeError('DPO worker failed; inspect logs')
                time.sleep(5)
            if any(p.returncode for p,_ in jobs):raise RuntimeError('DPO worker failed')
        finally:
            for p,log in jobs:
                if p.poll() is None:p.terminate();p.wait()
                log.close()
        atomic(OUT/'status.json',dict(stage='specialists-trained-validation-pending',cap=cap,updated_unix=time.time()))
    except Exception as e:
        atomic(OUT/'status.json',dict(stage='failed',error=str(e),updated_unix=time.time()));raise
if __name__=='__main__':main()
