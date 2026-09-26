import hashlib,json,os,platform,subprocess,sys,time
from pathlib import Path
import numpy as np
from run_comparison import ROOT,HERE,OUT,CONFIGS,NAMES,S,E,sampler,parameters,save_json
class Count:
 def __init__(self,array):self.array=array;self.count=0
 def __getitem__(self,key):self.count+=np.asarray(key).size;return self.array[key]
def main():
 (HERE/'results').mkdir(parents=True,exist_ok=True)
 rows=[]
 for name in CONFIGS:
  cfg=next(c for c in E.CONFIGS if c['name']==name)
  p=S.build_full(cfg,0)
  for b in [9,18,36]:
   for method in NAMES:
    if method=='target':continue
    counter=Count(p['logqloc']);pb={**p,'logqloc':counter}
    ids=sampler(pb,method,b)(7,np.random.default_rng(55))
    expected=parameters(p['T'],method,b)['token_evaluations']*7
    assert counter.count==expected,(name,b,method,counter.count,expected)
    assert len(ids)==7 and np.all((ids>=0)&(ids<p['S']))
    rows.append(dict(config=name,budget=b,method=method,observed_conditional_evaluations=counter.count,expected=expected,independent_runs=7))
 save_json(HERE/'results/compute-audit.json',rows)
 print('All 72 instrumented sampler cost checks passed.',flush=True)
if __name__=='__main__':main()
