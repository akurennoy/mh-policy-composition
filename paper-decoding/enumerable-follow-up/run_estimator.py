"""Single-instance and prompt-population coverage against enumerable truth."""
import argparse,json,sys,time,multiprocessing
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import experiment as E
from harness.regularised_objective import RatioRecursion,contributions,fresh_chain,bootstrap
from llm_regularised_validate import controls
from run_comparison import save_json
OUT=HERE/'results/estimator'; ITER=[0,1,2,4,8,16]; CELLS=[(256,32),(512,32),(1024,32),(2048,32),(256,128),(2048,128)]
CACHE={}

def profile(task):
 name,seed=task;folder=OUT/'profiles';folder.mkdir(parents=True,exist_ok=True);stem=folder/f'{name}-{seed}'
 if stem.with_suffix('.json').exists():return json.loads(stem.with_suffix('.json').read_text())
 cfg=next(c for c in E.CONFIGS if c['name']==name);p=E.build(cfg,np.random.default_rng(seed))
 order,u,q,rej=E.sorted_kernel_parts(p); lp=p['logpstar'][order]; lpt=p['logptilde'][order]
 # Uniform reference: weighted implicit reward = log ptilde + log S;
 # subtracting reference KL cancels both log S terms.
 baseline=float(np.dot(q,lpt-np.log(q)));kl0=E.kl_fwd(q,lp)
 rec=RatioRecursion(u,u,masses=q);mu=q.copy();references=[];truth=[]
 for n in range(17):
  direct=float(np.dot(mu,lpt-np.log(mu))-baseline)
  kldiff=kl0-E.kl_fwd(mu,lp)
  scalar=float(np.sum(q*np.exp(rec.queries())*(u-rec.queries()))-np.dot(q,u))
  references.append(dict(n=n,direct=direct,kl_difference=kldiff,scalar=scalar,identity_residual=direct-kldiff,scalar_residual=scalar-direct,mass_residual=float(mu.sum()-1),density_max_error=float(np.max(np.abs(mu-q*np.exp(rec.queries()))))))
  if n in ITER:truth.append(direct)
  if n<16:mu=E.mh_step_sorted(mu,q,u,rej);rec.step()
 greedy=np.zeros(len(q));greedy[np.flatnonzero(order==p['greedy_idx'])[0]]=1.
 gbase=-E.kl_fwd(greedy,lp);greedy_rows=[]
 for n in range(17):
  val=-E.kl_fwd(greedy,lp)
  greedy_rows.append(dict(n=n,improvement_over_own_initial=val-gbase,improvement_over_q=val+kl0))
  if n<16:greedy=E.mh_step_sorted(greedy,q,u,rej)
 stationarity=float(np.max(np.abs(E.mh_step_sorted(np.exp(lp),q,u,rej)-np.exp(lp))))
 deltas=np.diff([r['direct'] for r in references]);gdeltas=np.diff([r['improvement_over_own_initial'] for r in greedy_rows])
 assert max(abs(r['identity_residual']) for r in references)<1e-10
 assert max(abs(r['scalar_residual']) for r in references)<1e-10
 assert min(deltas)>-1e-10 and min(gdeltas)>-1e-10 and stationarity<1e-10
 np.save(str(stem)+'-cdf.npy',np.cumsum(p['q']));np.save(str(stem)+'-u.npy',p['lrho'])
 result=dict(config=name,policy_seed=seed,truth=truth,sampled=references,greedy=greedy_rows,sampled_increments=deltas.tolist(),greedy_increments=gdeltas.tolist(),stationarity_residual=stationarity)
 save_json(stem.with_suffix('.json'),result);return result

def get(name,seed):
 key=(name,seed)
 if key not in CACHE:
  stem=OUT/'profiles'/f'{name}-{seed}'
  CACHE[key]=(np.load(str(stem)+'-cdf.npy',mmap_mode='r'),np.load(str(stem)+'-u.npy',mmap_mode='r'))
 return CACHE[key]

def dataset(task):
 name,kind,trial,boots=task
 dest=OUT/kind/name/f'dataset-{trial:03d}.json';dest.parent.mkdir(parents=True,exist_ok=True)
 if dest.exists():return dict(skipped=True,task=task)
 tick=time.monotonic();ci=['base','peaky','long'].index(name);ki=['single','population'].index(kind)
 rng=np.random.default_rng([20260916,ci,ki,trial,717])
 chosen=[100] if kind=='single' else (300+rng.integers(16,size=16)).tolist()
 population=[100] if kind=='single' else list(range(300,316))
 truth=np.mean([json.loads((OUT/'profiles'/f'{name}-{seed}.json').read_text())['truth'] for seed in population],axis=0)
 records=[];raw={'policy_seeds':np.array(chosen)}
 for p,seed in enumerate(chosen):
  cdf,u=get(name,seed);reps=[]
  for rep in range(4):
   r=np.random.default_rng([20260916,ci,ki,trial,p,rep,909])
   def draw(shape):return np.asarray(u[np.searchsorted(cdf,r.random(shape)).clip(0,len(cdf)-1)])
   fit=draw(2048);blocks=draw((128,17));uniforms=r.random((128,16));states,accepted=fresh_chain(blocks,uniforms)
   chain=np.take_along_axis(blocks,states,axis=1);reps.append((fit,chain))
   for key,val in dict(fit=fit,blocks=blocks,uniforms=uniforms).items():raw[f'p{p}_r{rep}_{key}']=val
  records.append(reps)
 np.savez_compressed(dest.with_suffix('.npz'),**raw)
 rows=[]
 for rfit,m in CELLS:
  subset=[[(f[:rfit],c[:m]) for f,c in reps] for reps in records]
  estimate=np.mean([[contributions(f,c,ITER).mean(0) for f,c in reps] for reps in subset],axis=(0,1))
  boot=bootstrap(subset,ITER,boots,np.random.default_rng([20260916,ci,ki,trial,rfit,m,919]))
  lo,hi=np.quantile(boot,[.025,.975],axis=0)
  outside=np.mean([np.mean((c<f.min())|(c>f.max())) for reps in subset for f,c in reps])
  for j,n in enumerate(ITER):
   rows.append(dict(kind=kind,config=name,trial=trial,iteration=n,fit_size=rfit,blocks=m,truth=float(truth[j]),estimate=float(estimate[j]),lower=float(lo[j]),upper=float(hi[j]),covered=bool(lo[j]-1e-10<=truth[j]<=hi[j]+1e-10),outside_fit_range=float(outside)))
  raw[f'bootstrap_fit{rfit}_blocks{m}']=boot
 np.savez_compressed(dest.with_suffix('.npz'),**raw)
 save_json(dest,dict(task=task,rows=rows,elapsed_seconds=time.monotonic()-tick))
 return dict(task=task,seconds=time.monotonic()-tick)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['pilot','small','long'],default='pilot');ap.add_argument('--workers',type=int,default=24);a=ap.parse_args()
 OUT.mkdir(parents=True,exist_ok=True);controls();start=time.monotonic()
 names=['base','peaky'] if a.stage!='long' else ['long']
 trials=2 if a.stage=='pilot' else 100;boots=10 if a.stage=='pilot' else 100
 # Pilot is saved separately to avoid confusing incomplete bootstrap precision with production.
 global_cache_dir=OUT
 if a.stage=='pilot':
  tasks=[]
 else:tasks=[(name,kind,trial,boots) for name in names for kind in ['single','population'] for trial in range(trials)]
 with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
  for f in as_completed([pool.submit(profile,(name,s)) for name in names for s in [100,*range(300,316)]]):f.result()
  if a.stage=='pilot':
   save_json(OUT/'pilot-status.json',dict(status='numerical_profiles_passed',names=names,profile_count=34));return
  save_json(OUT/f'{a.stage}-status.json',dict(status='running',total=len(tasks),workers=a.workers))
  for done,f in enumerate(as_completed([pool.submit(dataset,t) for t in tasks]),1):
   result=f.result();print(json.dumps(dict(completed=done,total=len(tasks),**result)),flush=True)
   save_json(OUT/f'{a.stage}-status.json',dict(status='running',completed=done,total=len(tasks),elapsed_seconds=time.monotonic()-start))
 save_json(OUT/f'{a.stage}-status.json',dict(status='complete',completed=len(tasks),total=len(tasks),elapsed_seconds=time.monotonic()-start))
if __name__=='__main__':main()
