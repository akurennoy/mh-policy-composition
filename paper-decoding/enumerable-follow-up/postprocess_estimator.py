"""Decompose fitting bias using oracle density on the same held-out chains."""
import json,sys,time,multiprocessing
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
from run_estimator import OUT,ITER,E,get,ROOT
from run_comparison import save_json
from harness.regularised_objective import fresh_chain
ORACLES={}
def oracle(path):
 info=json.loads(Path(path).read_text());name=info['config'];seed=info['policy_seed'];dest=OUT/'oracle'/f'{name}-{seed}.npz';dest.parent.mkdir(exist_ok=True)
 if dest.exists():return
 cfg=next(c for c in E.CONFIGS if c['name']==name);p=E.build(cfg,np.random.default_rng(seed))
 order,u,q,rej=E.sorted_kernel_parts(p);mu=q.copy();values=[]
 unique,idx=np.unique(u,return_index=True)
 for n in range(17):
  if n in ITER:values.append((np.log(mu)-np.log(q))[idx])
  if n<16:mu=E.mh_step_sorted(mu,q,u,rej)
 np.savez(dest,u=unique,logf=np.array(values).T)
def getoracle(name,seed):
 key=(name,seed)
 if key not in ORACLES:
  z=np.load(OUT/'oracle'/f'{name}-{seed}.npz');ORACLES[key]=(z['u'],z['logf'])
 return ORACLES[key]
def decompose(path):
 path=Path(path);dest=path.with_name(path.stem+'-oracle.json')
 if dest.exists():return
 data=json.loads(path.read_text());name,kind,trial,boots=data['task'];raw=np.load(path.with_suffix('.npz'));means={32:[],128:[]}
 for p,seed in enumerate(raw['policy_seeds']):
  u,lf=getoracle(name,int(seed))
  for rep in range(4):
   blocks=raw[f'p{p}_r{rep}_blocks'];states,_=fresh_chain(blocks,raw[f'p{p}_r{rep}_uniforms']);chain=np.take_along_axis(blocks,states,axis=1)
   query=chain[:,ITER];idx=np.searchsorted(u,query)
   assert np.array_equal(u[idx],query)
   scores=query-lf[idx,np.arange(len(ITER))[None,:]]-chain[:,0,None]
   for m in means:means[m].append(scores[:m].mean(0))
 means={m:np.mean(v,axis=0) for m,v in means.items()}
 rows=[]
 for row in data['rows']:
  j=ITER.index(row['iteration']);oc=float(means[row['blocks']][j])
  rows.append({**row,'oracle_chain_estimate':oc,'fitting_distortion':row['estimate']-oc,'oracle_sampling_error':oc-row['truth']})
 save_json(dest,dict(rows=rows))
def main():
 profiles=list((OUT/'profiles').glob('*.json'))
 with ProcessPoolExecutor(max_workers=12,mp_context=multiprocessing.get_context('spawn')) as pool:
  for f in as_completed([pool.submit(oracle,str(p)) for p in profiles]):f.result()
  paths=[p for k in ['single','population'] for p in (OUT/k).glob('*/dataset-*.json') if not p.stem.endswith('-oracle')]
  for i,f in enumerate(as_completed([pool.submit(decompose,str(p)) for p in paths]),1):
   f.result()
   if i%50==0:print(f'oracle decomposition {i}/{len(paths)}',flush=True)
if __name__=='__main__':main()
