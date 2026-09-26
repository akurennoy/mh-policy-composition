"""Checkpointed structured follow-up; imports unchanged legacy samplers."""
import argparse, json, os, sys, time, multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import experiment as E
import exp55_matched_compute as S
OUT=HERE/'results/comparison'
NAMES=['q','mh','sir','max_rho','smc_every','smc_adaptive','same_space_re','length_space_re','target']
CONFIGS=['base','peaky','long']
CHUNK=10000
CACHE={}

def save_json(path,value):
 path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)

def setup(name,seed):
 folder=OUT/f'{name}-seed{seed}';folder.mkdir(parents=True,exist_ok=True)
 if (folder/'problem.npz').exists():return
 cfg=next(c for c in E.CONFIGS if c['name']==name)
 pb=S.build_full(cfg,seed)
 lab,target=S.bin_map(pb,32)
 np.savez_compressed(folder/'bin-cache.npz',target_bins=target)
 order=np.argsort(pb['lrho']);edges=np.searchsorted(np.cumsum(pb['pstar'][order]),np.linspace(0,1,33)[1:-1])
 np.savez(folder/'problem.npz',**pb,bin_map=lab,target_bins=target,score_sort_order=order,bin_edges=edges)
 save_json(folder/'instance.json',dict(config=cfg,policy_seed=seed,binning='legacy np.argsort default quicksort; cumulative exact target mass; ties may be split; saved order authoritative',bins=32))
 parts=E.sorted_kernel_parts(pb);order,lr,q,rej=parts;mu=q.copy();exact=[]
 for k in range(36):
  if k in [0,8,17,35]:
   b=np.bincount(lab[order],weights=mu,minlength=32)
   exact.append(dict(iteration=k,budget=k+1,full_tv=float(np.abs(mu-pb['pstar'][order]).sum()/2),binned_tv=float(np.abs(b-target).sum()/2),mass=float(mu.sum())))
  if k<35:mu=E.mh_step_sorted(mu,q,lr,rej)
 save_json(folder/'exact-controls.json',exact)

def load(name,seed):
 key=(name,seed)
 if key not in CACHE:
  z=np.load(OUT/f'{name}-seed{seed}/problem.npz');p={k:z[k] for k in z.files}
  for k in ['V','T','S']:p[k]=int(p[k])
  p['target_cdf']=np.cumsum(p['pstar']);CACHE[key]=p
 return CACHE[key]

def sampler(pb,method,budget):
 if method=='q':return lambda n,r:S.draw_q(pb,n,r)[0]
 if method=='mh':return lambda n,r:S.draw_mh(pb,n,budget-1,r)
 if method=='sir':return lambda n,r:S.draw_sir(pb,n,budget,r)
 if method=='max_rho':return lambda n,r:S.draw_bon(pb,n,budget,r)
 if method=='smc_every':return lambda n,r:S.draw_smc(pb,n,budget,r)
 if method=='smc_adaptive':return lambda n,r:S.draw_smc(pb,n,budget,r,adaptive=True)
 if method=='same_space_re':
  assert budget%3==0
  return lambda n,r:S.draw_re(pb,n,[1.,.5,0.],budget//3-1,r)
 if method=='length_space_re':
  pairs,init,per=S.lre_pairs_for_budget(pb['T'],2,budget)
  assert init+per*pairs==budget*pb['T']
  return lambda n,r:S.draw_lre(pb,n,2,pairs,r)
 if method=='target':return lambda n,r:np.searchsorted(pb['target_cdf'],r.random(n)).clip(0,pb['S']-1)
 raise ValueError(method)

def parameters(T,method,b):
 cost=1 if method=='q' else (None if method=='target' else b)
 d=dict(actual_decodes=cost,token_evaluations=None if cost is None else cost*T,initialisation_charged=True)
 if method=='mh':d.update(initial_q=1,fresh_proposals=b-1)
 if method in ['sir','max_rho']:d.update(candidates=b,selection='categorical rho weights' if method=='sir' else 'first maximum in candidate order')
 if method.startswith('smc'):d.update(particles=b,resampling='multinomial',resampling_schedule='every nonterminal step' if method=='smc_every' else 'ESS < P/2 at nonterminal steps',returned_particles=1,final_selection='categorical final weights')
 if method=='same_space_re':d.update(betas=[1.,.5,0.],sweeps=b//3-1,order='all local updates then adjacent swaps in increasing replica index',returned_replica=0)
 if method=='length_space_re':
  pairs,init,per=S.lre_pairs_for_budget(T,2,b)
  d.update(chunk_length=2,ladder=list(range(0,T+1,2)),pairs=pairs,initial_tokens=init,tokens_per_pair=per,order='even edges then odd edges',returned_replica='full length')
 return d

def job(task):
 name,seed,budget,method,batch,maximum=task
 folder=OUT/f'{name}-seed{seed}'
 dest=folder/f'b{budget}-{method}-batch{batch}.json'
 if dest.exists():
  old=json.loads(dest.read_text())
  if old['maximum']==maximum:return dict(skipped=True,task=task)
  raise ValueError('Existing job settings differ')
 tick=time.monotonic();pb=load(name,seed)
 entropy=[20260916,CONFIGS.index(name),seed,budget,NAMES.index(method),batch]
 rng=np.random.default_rng(entropy);fn=sampler(pb,method,budget)
 counts=np.zeros(pb['S'],dtype=np.int64);rows=[]
 for done in range(CHUNK,maximum+1,CHUNK):
  ids=fn(CHUNK,rng);np.add.at(counts,ids,1)
  if done in [10000,100000,1000000]:
   bins=np.bincount(pb['bin_map'],weights=counts,minlength=32).astype(np.int64)
   rows.append(dict(n=done,bin_counts=bins.tolist(),binned_tv=S.tv_from_counts(bins,pb['target_bins']),empirical_full_tv=S.tv_from_counts(counts,pb['pstar']),elapsed_seconds=time.monotonic()-tick))
 assert counts.sum()==maximum
 data=dict(config=name,policy_seed=seed,budget=budget,method=method,batch=batch,maximum=maximum,seed_sequence=entropy,chunk=CHUNK,nested_sample_sizes=True,parameters=parameters(pb['T'],method,budget),rows=rows,elapsed_seconds=time.monotonic()-tick)
 save_json(dest,data)
 return dict(task=task,seconds=data['elapsed_seconds'])

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['pilot','production'],default='pilot');ap.add_argument('--workers',type=int,default=24);a=ap.parse_args()
 OUT.mkdir(parents=True,exist_ok=True)
 tasks=[]
 if a.stage=='pilot':
  for name in CONFIGS:
   setup(name,0)
   for method in NAMES:tasks.append((name,0,9,method,99,10000))
 else:
  for name in CONFIGS:
   for seed in range(3 if name=='long' else 10):
    setup(name,seed)
    for budget in ([9,18,36] if seed==0 else [9]):
     for method in NAMES:
      for batch in range(8):tasks.append((name,seed,budget,method,batch,1000000 if seed==0 and budget==9 else 100000))
 start=time.monotonic()
 save_json(OUT/f'{a.stage}-status.json',dict(status='running',jobs=len(tasks),workers=a.workers))
 with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
  futures=[pool.submit(job,t) for t in tasks]
  for i,f in enumerate(as_completed(futures),1):
   result=f.result();print(json.dumps(dict(completed=i,total=len(tasks),**result)),flush=True)
   save_json(OUT/f'{a.stage}-status.json',dict(status='running',completed=i,total=len(tasks),elapsed_seconds=time.monotonic()-start))
 save_json(OUT/f'{a.stage}-status.json',dict(status='complete',completed=len(tasks),total=len(tasks),elapsed_seconds=time.monotonic()-start))
if __name__=='__main__':main()
