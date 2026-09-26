"""CPU end-to-end controlled smoke check; does not touch scientific outputs."""
import importlib,json,sys,tempfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
a=importlib.import_module('scripts.certificates.analyse')
with tempfile.TemporaryDirectory(prefix='certificate-analysis-') as directory:
 root=Path(directory);a.ROOT=root
 for rel in ['scripts/certificates/analyse.py','scripts/certificates/common.py','harness/objective_certificate.py','harness/regularised_objective.py']:
  target=root/rel;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((ROOT/rel).read_bytes())
 c=dict(task='controlled',status='ready',weights=[.25,.5,.75],prompts='prompts.jsonl',prompt_count=2,
        replications=4,groups_per_replication=2,n_max=16,certificate_cap=10.,alpha=.05,family_comparisons=144,cap=1024)
 (root/'config.json').write_text(json.dumps(c));(root/'prompts.jsonl').write_text('\n'.join(json.dumps(dict(prompt_id=f'p{i}')) for i in range(2)))
 seed=0
 for w in c['weights']:
  folder=root/'runs/certificates/controlled'/f'w{w:g}';folder.mkdir(parents=True)
  (folder/'manifest-shard0.json').write_text(json.dumps(dict(shards=1,config=c,weight=w,namespace='test',sha256={})))
  for i in range(2):
   rows=[]
   for r in range(4):
    for b in range(2):
     for n in range(17):
      seed+=1
      rows.append(dict(replication=r,block=b,proposal=n,seed=seed,prompt_id=f'p{i}',rollout_id=f'test:{seed}',log_pi=[-1.,-1.],log_q=-1.,log_rho=0.,token_ids=[1],acceptance_uniform=.5 if n else None))
   p=folder/f'p{i}';p.mkdir();(p/'batch-0000.json').write_text(json.dumps(rows))
 sys.argv=['analyse.py','--config','config.json'];a.main()
 result=json.loads((root/'results/certificates/controlled/summary.json').read_text())
 assert result['complete'] and not result['objective_estimates_included']
 assert len(result['results'])==3
 for r in result['results']:
  np.testing.assert_allclose(r['acceptance']['cumulative'],1)
  assert all(row['lower']==0 and abs(row['mean'])<1e-12 for row in r['certificate']['rows'])
 assert (root/'results/certificates/controlled/certificate-weights.pdf').stat().st_size>1000
 # Missing candidate must fail, rather than silently plot a partial final study.
 p=root/'runs/certificates/controlled/w0.25/p0/batch-0000.json';rows=json.loads(p.read_text());p.write_text(json.dumps(rows[:-1]))
 try:a.main()
 except ValueError as e:assert 'Incomplete/duplicate' in str(e)
 else:raise AssertionError('Incomplete cohort accepted')
 print('PASS: all-weight analysis, exact equal-policy rates/certificates, PDF generation, incomplete-cohort rejection')
