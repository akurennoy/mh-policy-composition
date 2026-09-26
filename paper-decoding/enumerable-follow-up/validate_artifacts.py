import hashlib,json
from pathlib import Path
import numpy as np
from run_comparison import OUT,HERE,CONFIGS,NAMES,save_json
seen=set();jobs=0;rows=0
for f in OUT.glob('*-seed*/b*-batch*.json'):
 d=json.loads(f.read_text())
 if d['batch']==99:continue
 key=tuple(d['seed_sequence']);assert key not in seen;seen.add(key)
 z=np.load(f.parent/'problem.npz');lab=z['bin_map'];target=z['target_bins']
 assert len(lab)==int(z['S']) and lab.min()>=0 and lab.max()<32
 np.testing.assert_allclose(np.bincount(lab,weights=z['pstar'],minlength=32),target,rtol=0,atol=1e-15)
 old=np.zeros(32,dtype=int)
 for r in d['rows']:
  counts=np.array(r['bin_counts']);assert counts.sum()==r['n'];assert np.all(counts>=old);old=counts
  tv=np.abs(counts/r['n']-target).sum()/2
  assert abs(tv-r['binned_tv'])<1e-15
  rows+=1
 jobs+=1
for name in CONFIGS:
 for method in NAMES:
  files=list((OUT/f'{name}-seed0').glob(f'b9-{method}-batch*.json'));files=[f for f in files if 'batch99' not in f.name]
  assert len(files)==8,(name,method,len(files))
  for f in files:
   d=json.loads(f.read_text());assert [r['n'] for r in d['rows']]==[10000,100000,1000000]
assert jobs==2088,jobs
save_json(HERE/'results/artifact-checks.json',dict(status='passed',independent_streams=len(seen),production_jobs=jobs,saved_count_rows=rows,checks=['all primary cells have eight batches and three nested sample sizes','nonnegative nested integer counts with exact totals','saved bin mappings reproduce target bin masses','TV recomputed from counts agrees','all task seed sequences unique']))
print(f'Validated {jobs} jobs, {rows} count rows, {len(seen)} unique random streams.')
