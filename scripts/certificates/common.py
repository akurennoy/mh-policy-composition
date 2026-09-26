"""Portable manifests, atomic records and exact certificate aggregation."""
import hashlib,json,math,os
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    with tmp.open('w') as f:
        json.dump(value,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    tmp.replace(path)

def freeze(config):
    c=json.loads(Path(config).read_text())
    if c['status']!='ready':raise ValueError('Task configuration is not ready')
    paths=[c['prompts'],*[str(Path(a)/'adapter_model.safetensors') for a in c['adapters']],
           *[str(Path(a)/'adapter_config.json') for a in c['adapters']],
           *[str(Path(c['base'])/n) for n in ['config.json','tokenizer.json','chat_template.jinja']]]
    paths += [str(p.relative_to(ROOT)) for p in sorted((ROOT/c['base']).glob('*.safetensors'))]
    paths += ['harness/gemma_product.py','harness/gsm_rewards.py','harness/objective_certificate.py',
              'harness/regularised_objective.py','scripts/certificates/common.py','scripts/certificates/generate.py']
    paths += ['experiments/certificates/PROTOCOL.md']
    frozen=dict(config=c,sha256={p:sha(ROOT/p) for p in paths})
    frozen['namespace']=hashlib.sha256(json.dumps(frozen,sort_keys=True).encode()).hexdigest()
    return frozen

def curve(blocks,cap,alpha,comparisons):
    from harness.objective_certificate import pool_gaps
    if blocks.ndim!=3 or not np.isfinite(blocks).all():raise ValueError('Invalid blocks')
    flat=blocks.reshape(-1,blocks.shape[-1]);penalty=cap*math.sqrt(math.log(comparisons/alpha)/(2*len(flat)))
    rows=[]
    for n in range(blocks.shape[-1]):
        g=pool_gaps(flat[:,:n+1]);clipped=np.minimum(g,cap)
        rows.append(dict(n=n,mean=float(g.mean()),clipped_mean=float(clipped.mean()),
                         clipped_fraction=float((g>cap).mean()),lower=max(0.,float(clipped.mean())-penalty) if n else 0.))
    return dict(rows=rows,groups=len(flat),prompts=len(blocks),penalty=penalty,
                cap=cap,alpha=alpha,comparisons=comparisons,scope='Joint fixed-prompt bound across three tasks, three weights and n=1..16')
