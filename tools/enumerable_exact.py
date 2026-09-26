"""Deterministic MH/SIR curves using the original policy RNG streams."""
import argparse,csv,json,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import experiment as E
from harness.llm_tree import sir_laws,kl
OUT=ROOT/'results/enumerable-exact';BUDGETS=[k+1 for k in E.KS]
def case(args):
 ci,rep,include_sir=args;cfg=E.CONFIGS[ci];path=OUT/f'{cfg["name"]}-{rep:02d}.json'
 if path.exists():
  old=json.loads(path.read_text())
  if old['includes_sir']==include_sir:return old
 prob=E.build(cfg,np.random.default_rng([20260720,ci,rep]));parts=E.sorted_kernel_parts(prob)
 mh=E.exact_kls(prob,E.KS,'sample',parts);greedy=E.exact_kls(prob,E.KS,'greedy',parts)
 lr,inverse=np.unique(prob['lrho'],return_inverse=True);q=np.bincount(inverse,weights=prob['q']);q/=q.sum();logp=np.log(q)+lr;logp-=np.logaddexp.reduce(logp)
 sir,diagnostic=sir_laws(q,lr,BUDGETS,1e-13) if include_sir else ({},{})
 rows=[dict(budget=m,mh_kl=mh[m-1][0],greedy_kl=greedy[m-1][0],sir_kl=kl(sir[m],logp) if include_sir else None) for m in BUDGETS]
 result=dict(config=cfg['name'],rep=rep,policy_seed=[20260720,ci,rep],includes_sir=include_sir,rows=rows,quadrature=diagnostic);path.write_text(json.dumps(result,indent=2)+'\n');return result
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=2);ap.add_argument('--mh-only',action='store_true');ap.add_argument('--smoke',action='store_true');a=ap.parse_args();OUT.mkdir(parents=True,exist_ok=True)
 tasks=[(ci,r,not a.mh_only) for ci,c in enumerate(E.CONFIGS) for r in range(c['R'])]
 if a.smoke:tasks=[(3,0,not a.mh_only)]
 with ProcessPoolExecutor(max_workers=a.workers) as pool:
  results=[]
  for row in pool.map(case,tasks):results.append(row);print(row['config'],row['rep'],'complete',flush=True)
 ref=list(csv.DictReader((ROOT/'reference-results/enumerable-exact/results.csv').open()));index={(r['config'],int(r['rep']),r['init'],int(r['k'])):float(r['kl_exact']) for r in ref};worst=0.
 for r in results:
  for v in r['rows']:
   for key,init in [('mh_kl','sample'),('greedy_kl','greedy')]:
    err=abs(v[key]-index[r['config'],r['rep'],init,v['budget']-1]);worst=max(worst,err);assert err<1e-10,(r['config'],r['rep'],key,err)
 summary=[]
 for c in E.CONFIGS:
  rs=[r for r in results if r['config']==c['name']]
  if not rs:continue
  for i,m in enumerate(BUDGETS):
   s=dict(config=c['name'],budget=m,replications=len(rs))
   for key in ['mh_kl','greedy_kl','sir_kl']:
    vals=[r['rows'][i][key] for r in rs]
    if vals[0] is not None:s[key]=float(np.mean(vals));s[key+'_sd']=float(np.std(vals,ddof=1)) if len(vals)>1 else 0.
   summary.append(s)
 (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');(OUT/'verification.json').write_text(json.dumps(dict(cases=len(results),maximum_mh_reference_error=worst,smoke=a.smoke,includes_sir=not a.mh_only),indent=2)+'\n')
if __name__=='__main__':main()
