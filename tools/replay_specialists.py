"""Replay the specialist contrasts from compact prompt-level metric caches."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import t
ROOT=Path(__file__).resolve().parents[1]
p=ROOT/'results/llm-regularised-selected-validation1024'
z=np.load(p/'metrics-cache.npz');ref=json.loads((p/'summary.json').read_text())
rng=np.random.default_rng(20260917);worst=0.
for row in ref['metrics']:
 worst=max(worst,max(abs(z[row['policy']].mean(0)[i]-row[k]) for i,k in enumerate(['accuracy','mean_tokens','below128','below256','cap_rate','invalid_rate','empty_rate'])))
for row,start in zip(ref['contrasts'],[0,128]):
 delta=(z['continuous']-z['accuracy'])[start:];draws=rng.integers(len(delta),size=(2000,len(delta)));ci=np.quantile(delta[draws].mean(1),[.025,.975],axis=0)
 for i,k in enumerate(['accuracy','mean_tokens','below128','below256','cap_rate','invalid_rate','empty_rate']):
  worst=max(worst,abs(delta[:,i].mean()-row[k+'_delta']),float(np.max(abs(ci[:,i]-row[k+'_ci']))))
p=ROOT/'results/output-evaluation/gpt2-specialists-trimmed';z=np.load(p/'metrics-cache.npz')
for split in ['selection','confirmation']:
 ref=json.loads((p/f'{split}.json').read_text())
 for reward,other in [('helpfulness','harmlessness'),('harmlessness','helpfulness')]:
  delta=(z[f'{split}_{reward}_{reward}']-z[f'{split}_{other}_{reward}']).mean(1)
  mean=delta.mean();radius=t.ppf(.975,len(delta)-1)*delta.std(ddof=1)/np.sqrt(len(delta));r=ref['contrasts'][reward]
  worst=max(worst,abs(mean-r['mean']),float(np.max(abs(np.array([mean-radius,mean+radius])-r['ci95']))))
assert worst<1e-10,worst
print(json.dumps(dict(specialist_contrasts_verified=True,maximum_error=worst)))
