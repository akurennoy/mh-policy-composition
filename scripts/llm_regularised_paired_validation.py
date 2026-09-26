"""Exact finite-weight validation of paired, integrated objective measurements."""
import argparse
import itertools
import json
import math
from pathlib import Path
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from harness.paired_objective import paired_contributions


def exact(q,u,n):
    q=np.asarray(q);u=np.asarray(u);k=len(q);m=n+1
    kernel=q[None,:]*np.exp(np.minimum(0,u[None,:]-u[:,None]))
    kernel[np.diag_indices(k)]+=1-kernel.sum(1)
    mh=q@np.linalg.matrix_power(kernel,n)
    sir=np.zeros(k)
    for counts in itertools.product(range(m+1),repeat=k-1):
        if sum(counts)>m:continue
        counts=np.array([*counts,m-sum(counts)])
        probability=math.factorial(m)
        for c in counts:probability/=math.factorial(int(c))
        probability*=np.prod(q**counts)
        r=counts*np.exp(u-u.max());sir+=probability*r/r.sum()
    def obj(law):return np.dot(law,u-np.log(law/q))-np.dot(q,u)
    a,b=obj(mh),obj(sir)
    return np.array([a,b,a-b])


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--trials',type=int,default=100)
    ap.add_argument('--bootstrap',type=int,default=200)
    args=ap.parse_args();out=ROOT/'results/llm-regularised-paired-validation';out.mkdir(exist_ok=True)
    cases=[('near',np.array([.5,.5]),np.log([1,1.1])),
           ('broad',np.array([.8,.15,.05]),np.log([1,10,1000])),
           ('rare',np.array([.999,.001]),np.log([1,1000000]))]
    result=[];start=time.time()
    for ci,(name,q,u) in enumerate(cases):
        truth=exact(q,u,8)
        for size in [256,1024,4096]:
            cells=[]
            for trial in range(args.trials):
                rng=np.random.default_rng([20260918,ci,size,trial])
                fit=rng.choice(u,size=size,p=q);blocks=rng.choice(u,size=(32,9),p=q)
                mean=paired_contributions(fit,blocks,8).mean(0)
                boot=[]
                for _ in range(args.bootstrap):
                    f=fit[rng.integers(size,size=size)];b=blocks[rng.integers(32,size=32)]
                    boot.append(paired_contributions(f,b,8).mean(0))
                lo,hi=np.quantile(boot,[.025,.975],axis=0)
                cells.append(dict(trial=trial,estimate=mean.tolist(),lower=lo.tolist(),upper=hi.tolist()))
                np.savez_compressed(out/f'{name}-fit{size}-trial{trial}.npz',fit=fit,blocks=blocks)
            errors=np.array([r['estimate'] for r in cells])-truth
            coverage=np.mean([(np.array(r['lower'])-1e-12<=truth)&(truth<=np.array(r['upper'])+1e-12) for r in cells],axis=0)
            summary=dict(case=name,fit_size=size,truth=truth.tolist(),bias=errors.mean(0).tolist(),
                         bias_mc_se=(errors.std(0,ddof=1)/np.sqrt(args.trials)).tolist(),coverage=coverage.tolist(),
                         labels=['MH','SIR','MH-SIR'],trials=args.trials,bootstrap=args.bootstrap)
            (out/f'{name}-fit{size}.json').write_text(json.dumps(dict(summary=summary,trials=cells),indent=2)+'\n')
            result.append(summary);print(json.dumps(summary),flush=True)
            # Conservative gate: require all cases/fit sizes, and account for MC error.
            bias_ok=all(abs(r['bias'][2])+1.96*r['bias_mc_se'][2]<.01 for r in result)
            coverage_ok=all(r['coverage'][2]>=.95-1.96*np.sqrt(.95*.05/args.trials) for r in result)
            (out/'summary.json').write_text(json.dumps(dict(results=result,complete=len(result)==9,
                bias_gate=bias_ok,coverage_gate=coverage_ok,
                confirmatory_fitted_difference_supported=len(result)==9 and bias_ok and coverage_ok,
                gate='All cases and fitting sizes: upper MC bound on absolute paired bias < .01 nats and coverage compatible with .95; conservative screening, not universal validity',
                elapsed_seconds=time.time()-start),indent=2)+'\n')


if __name__=='__main__':main()
