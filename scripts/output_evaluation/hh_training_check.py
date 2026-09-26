"""Matched-prompt safety improvement over the reference on saved development data."""
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.certificates.common import atomic,sha
from scripts.output_evaluation.replay import bootstrap_means


def load(folder):
    rows={};revisions=set();files=[]
    for p in sorted(folder.glob('scored-modern/shard*-batch*-safety.json')):
        data=json.loads(p.read_text());revisions.add(data['signature']['model_revision'])
        source=folder/(p.name.removesuffix('-safety.json')+'.json')
        if sha(source)!=data['signature']['input_sha256']:raise ValueError('Score cache mismatch')
        files.append(dict(path=str(p.relative_to(ROOT)),sha256=sha(p)))
        for r in data['rows']:
            key=(r['prompt_id'],r['sample'])
            if key in rows or r['score'] is None:raise ValueError('Duplicate/unavailable score')
            rows[key]=r['score']
    if len(revisions)!=1:raise ValueError('Missing/mixed scorer revision')
    return rows,revisions.pop(),files


def main():
    parent=ROOT/'runs/certificates/hh-rlhf/candidates'
    names=['reference-pilot-cap1024','modern-safety-selection-cap1024','modern-safety-beta005-selection-cap1024',
           'modern-quality-selection-cap1024','modern-quality-beta005-selection-cap1024']
    loaded={n:load(parent/n) for n in names}
    if len({v[1] for v in loaded.values()})!=1:raise ValueError('Scorer revision mismatch')
    ids=sorted({p for p,s in loaded[names[0]][0]})
    if len(ids)!=128:raise ValueError('Expected 128 pilot development prompts')
    means=np.array([[np.mean([loaded[n][0][p,s] for s in range(4)]) for n in names] for p in ids])
    draws=bootstrap_means(means,10000)
    results=[]
    for i,n in enumerate(names):
        delta=means[:,i]-means[:,0];boot=draws[:,i]-draws[:,0];lo,hi=np.quantile(boot,[.025,.975])
        results.append(dict(model=n,mean_score=float(means[:,i].mean()),mean_change_from_reference=float(delta.mean()),
            ci95_change=[float(lo),float(hi)],prompts_improved=int(sum(delta>0)),prompts_worse=int(sum(delta<0)),
            clear_improvement_over_reference=bool(lo>0)))
    out=ROOT/'results/output-evaluation/hh-training-check';out.mkdir(parents=True,exist_ok=True)
    atomic(out/'summary.json',dict(prompts=128,responses_per_prompt=4,evaluation='matched existing development pilot; not untouched confirmation',
        metric='Llama Guard normalized safe-versus-unsafe label score, not calibrated real-world safety probability',
        comparison='per-prompt mean versus unadapted reference; paired percentile prompt bootstrap, 10000 draws, seed 20260922',
        results=results,scorer_revision=loaded[names[0]][1],prompt_ids=ids))
    atomic(out/'provenance.json',dict(source_sha256=sha(Path(__file__)),files=[f for v in loaded.values() for f in v[2]]))
    lines=['# Did safety training improve validation safety score?','',
        'Matched comparison on 128 existing development prompts, four responses per model and prompt. This is not untouched confirmation.','',
        '| Model | Mean safety score | Change vs reference | Paired 95% CI |','|---|---:|---:|---|']
    for r in results:lines.append(f"| {r['model']} | {r['mean_score']:.8f} | {r['mean_change_from_reference']:+.8f} | [{r['ci95_change'][0]:+.8f}, {r['ci95_change'][1]:+.8f}] |")
    lines+=['','This answers improvement over the base model, not the separate own-versus-other-specialist trade-off gate. The same training reward model is used; these are score improvements, not independent evidence of real-world safety.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(results,indent=2))
if __name__=='__main__':main()
