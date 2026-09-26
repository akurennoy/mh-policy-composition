"""Recompute certificate curves and chronological MH acceptance from compact pools."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.certificates.common import curve
from harness.regularised_objective import fresh_chain

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--task',choices=['gsm8k','hh-rlhf-gpt2'],required=True);a=ap.parse_args()
 folder=ROOT/'results/certificates'/a.task;meta=json.loads((folder/'cache-provenance.json').read_text());raw=(folder/'certificate-cache.npz').read_bytes();assert hashlib.sha256(raw).hexdigest()==meta['cache_sha256'];c=meta['config']
 z=np.load(folder/'certificate-cache.npz',allow_pickle=False);reference=json.loads((ROOT/'reference-results/certificates'/a.task/'summary.json').read_text());checked=0;largest=0.
 for wi,w in enumerate(z['weights']):
  original=next(r for r in reference['results'] if r['weight']==float(w));block=z['log_rho'][wi];cert=curve(block,c['certificate_cap'],c['alpha'],c['family_comparisons'])
  for left,right in zip(cert['rows'],original['certificate']['rows']):
   for key in ['mean','clipped_mean','clipped_fraction','lower']:
    err=abs(left[key]-right[key]);largest=max(largest,err);assert err<1e-12,(w,key,err);checked+=1
  rates=[];counts=[]
  for p in range(block.shape[0]):
   _,accepted=fresh_chain(block[p],z['uniforms'][wi,p]);rates.append(accepted.mean(0));counts.append(accepted.sum(0))
  rates=np.array(rates);np.testing.assert_allclose(rates,original['acceptance']['per_prompt'],rtol=0,atol=1e-15);np.testing.assert_array_equal(np.sum(counts,axis=0),original['acceptance']['accepted_per_step']);checked+=rates.size
 result=dict(task=a.task,status='passed',checked_numeric_fields=checked,maximum_certificate_error=largest,cache_sha256=meta['cache_sha256'])
 (folder/'compact-replay-verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
