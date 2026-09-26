"""Validate complete coverage-study records and oracle error decomposition."""
import json
from pathlib import Path
import numpy as np
from run_estimator import OUT,ITER,CELLS
from run_comparison import HERE,save_json
from harness.regularised_objective import fresh_chain
count=0;maximum_residual=0.;profile_errors=[]
for p in (OUT/'profiles').glob('*.json'):
 d=json.loads(p.read_text())
 for r in d['sampled']:
  assert abs(r['identity_residual'])<1e-10 and abs(r['scalar_residual'])<1e-10 and abs(r['mass_residual'])<1e-10
  profile_errors.append(abs(r['scalar_residual']))
 assert min(d['sampled_increments'])>=-1e-10 and min(d['greedy_increments'])>=-1e-10
for kind in ['single','population']:
 for name in ['base','peaky','long']:
  for trial in range(100):
   f=OUT/kind/name/f'dataset-{trial:03d}.json';data=json.loads(f.read_text());raw=np.load(f.with_suffix('.npz'))
   assert data['task']==[name,kind,trial,100]
   assert len(data['rows'])==36 and len(raw['policy_seeds'])==(1 if kind=='single' else 16)
   keys={(r['fit_size'],r['blocks'],r['iteration']) for r in data['rows']};assert keys=={(fit,m,n) for fit,m in CELLS for n in ITER}
   for fit,m in CELLS:
    boot=raw[f'bootstrap_fit{fit}_blocks{m}'];assert boot.shape==(100,6) and np.isfinite(boot).all();np.testing.assert_allclose(boot[:,0],0,atol=1e-12)
    lo,hi=np.quantile(boot,[.025,.975],axis=0)
    rows=sorted([r for r in data['rows'] if r['fit_size']==fit and r['blocks']==m],key=lambda r:r['iteration'])
    np.testing.assert_allclose([r['lower'] for r in rows],lo,rtol=0,atol=1e-15);np.testing.assert_allclose([r['upper'] for r in rows],hi,rtol=0,atol=1e-15)
   for p in range(len(raw['policy_seeds'])):
    for rep in range(4):
     fit=raw[f'p{p}_r{rep}_fit'];blocks=raw[f'p{p}_r{rep}_blocks'];unif=raw[f'p{p}_r{rep}_uniforms']
     assert fit.shape==(2048,) and blocks.shape==(128,17) and unif.shape==(128,16)
     assert np.isfinite(fit).all() and np.isfinite(blocks).all() and np.all((unif>=0)&(unif<1))
     states,acc=fresh_chain(blocks,unif)
     assert np.all(states[:,0]==0) and np.all(states<=np.arange(17))
   oracle=json.loads(f.with_name(f.stem+'-oracle.json').read_text())
   for r in oracle['rows']:
    residual=(r['estimate']-r['truth'])-(r['fitting_distortion']+r['oracle_sampling_error'])
    maximum_residual=max(maximum_residual,abs(residual));assert abs(residual)<1e-12
   count+=1
assert count==600
save_json(HERE/'results/estimator-artifact-checks.json',dict(status='passed',datasets=count,design_cells_per_dataset=36,bootstrap_draws_per_design=100,maximum_oracle_error_decomposition_residual=maximum_residual,maximum_exact_scalar_identity_residual=max(profile_errors),exact_profiles=51))
print(f'Validated {count} complete datasets, saved bootstrap intervals, raw chain shapes, and oracle decomposition.')
