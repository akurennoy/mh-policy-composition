"""User-requested larger-cap development probe; never starts training."""
import json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.hh_rlhf.pilot import generate,command,OUT
from scripts.certificates.common import atomic

def main():
    try:
        for cap in [512,1024]:
            atomic(OUT/'status.json',dict(stage='larger-cap-pilot-generation',cap=cap,updated_unix=time.time()))
            generate('pilot',cap)
            folder=f'runs/certificates/hh-rlhf/candidates/reference-pilot-cap{cap}'
            atomic(OUT/'status.json',dict(stage='larger-cap-pilot-scoring',cap=cap,updated_unix=time.time()))
            command(['scripts/hh_rlhf/score.py','--folder',folder],logname=f'pilot-score-cap{cap}.log')
        results=[]
        for cap in [256,512,1024]:
            folder=ROOT/f'runs/certificates/hh-rlhf/candidates/reference-pilot-cap{cap}'
            rows=[r for p in sorted(folder.glob('shard*-batch*.json')) for r in json.loads(p.read_text())]
            if len(rows)!=512:raise ValueError('Incomplete pilot')
            score=json.loads((folder/'scored/summary.json').read_text())
            if set(score['counts'].values())!={512}:raise ValueError('Incomplete reward scoring')
            results.append(dict(cap=cap,responses=len(rows),cap_hits=sum(r['termination']=='cap' for r in rows),
                empty=sum(not r['text'].strip() for r in rows),mean_tokens=sum(len(r['token_ids']) for r in rows)/len(rows),
                reward_overflow=score['overflow']))
        atomic(OUT/'stages/cap-comparison.json',dict(results=results,training_started=False,
            note='Same prompts and seed schedule; batched generation at different caps need not produce identical prefixes.'))
        atomic(OUT/'status.json',dict(stage='larger-cap-comparison-complete',training_started=False,updated_unix=time.time()))
        print(json.dumps(results,indent=2),flush=True)
    except Exception as e:
        atomic(OUT/'status.json',dict(stage='failed',error=str(e),updated_unix=time.time()));raise
if __name__=='__main__':main()
