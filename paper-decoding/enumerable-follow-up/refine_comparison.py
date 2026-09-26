"""Diagnostic extension of the small base-seed-5 apparent reversal.

Selected after the main run; not a prespecified confirmatory comparison.
Same original streams/chunks; nested prefixes verified against saved counts.
"""
import json,multiprocessing,time
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from run_comparison import HERE,OUT,CHUNK,load,sampler,save_json
DEST=HERE/'results/refinement';DEST.mkdir(exist_ok=True)
def run(task):
 method,batch=task;dest=DEST/f'base-seed5-{method}-batch{batch}.json'
 if dest.exists():return
 old=json.loads((OUT/'base-seed5'/f'b9-{method}-batch{batch}.json').read_text())
 p=load('base',5);r=np.random.default_rng(old['seed_sequence']);fn=sampler(p,method,9);counts=np.zeros(p['S'],dtype=np.int64);rows=[];tick=time.monotonic()
 for done in range(CHUNK,1000001,CHUNK):
  np.add.at(counts,fn(CHUNK,r),1)
  if done in [10000,100000,1000000]:
   bins=np.bincount(p['bin_map'],weights=counts,minlength=32).astype(np.int64)
   if done<=100000:assert bins.tolist()==next(x['bin_counts'] for x in old['rows'] if x['n']==done)
   rows.append(dict(n=done,bin_counts=bins.tolist(),binned_tv=float(np.abs(bins/done-p['target_bins']).sum()/2)))
 save_json(dest,dict(config='base',policy_seed=5,budget=9,method=method,batch=batch,seed_sequence=old['seed_sequence'],rows=rows,elapsed_seconds=time.monotonic()-tick,reason='Post-hoc diagnostic sample-size extension of base-seed-5 same-space RE versus MH; no parameter tuning.'))
if __name__=='__main__':
 with ProcessPoolExecutor(max_workers=12,mp_context=multiprocessing.get_context('spawn')) as pool:
  for f in as_completed([pool.submit(run,(m,b)) for m in ['mh','same_space_re'] for b in range(8)]):f.result()
 print('Base-seed-5 refinement complete; nested counts verified.')
