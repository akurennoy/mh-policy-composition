"""Repeated coverage study with randomly sampled enumerable prompts.

The estimand averages over a finite uniform population of independently built
paper-policy configurations. Dataset prompts are sampled with replacement.
This exercises prompt resampling as well as fitting/evaluation randomness.
"""
import argparse
import csv
import json
import math
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import experiment as E
from harness.regularised_objective import contributions,fresh_chain,bootstrap
ITERATIONS=[0,1,2,4,8,16]


def build_profile(job):
    out,name,profile=job
    folder=Path(out)/'population'; folder.mkdir(parents=True,exist_ok=True)
    cfg=next(c for c in E.CONFIGS if c['name']==name)
    seed=300+profile
    prob=E.build(cfg,np.random.default_rng(seed))
    kls=E.exact_kls(prob,ITERATIONS,'sample',E.sorted_kernel_parts(prob))
    truth=[0. if n==0 else kls[0][0]-kls[n][0] for n in ITERATIONS]
    stem=folder/f'{name}-{profile:02d}'
    np.save(str(stem)+'-cdf.npy',np.cumsum(prob['q']))
    np.save(str(stem)+'-u.npy',prob['lrho'])
    result=dict(config=name,profile=profile,policy_seed=seed,truth=truth)
    Path(str(stem)+'.json').write_text(json.dumps(result)+'\n')
    return result


CACHE={}

def get_profile(out,name,p):
    key=(out,name,p)
    if key not in CACHE:
        stem=Path(out)/'population'/f'{name}-{p:02d}'
        CACHE[key]=(np.load(str(stem)+'-cdf.npy',mmap_mode='r'),np.load(str(stem)+'-u.npy',mmap_mode='r'))
    return CACHE[key]


def dataset(job):
    out,name,ci,trial,settings,truth=job
    rng=np.random.default_rng([20260915,ci,trial,717])
    chosen=rng.integers(settings['population'],size=settings['prompts'])
    records=[]; raw={'population_indices':chosen}
    for p,index in enumerate(chosen):
        cdf,u=get_profile(out,name,int(index)); reps=[]
        for rep in range(settings['replications']):
            draws=np.random.default_rng([20260915,ci,trial,p,rep,909])
            def draw(shape): return np.asarray(u[np.minimum(np.searchsorted(cdf,draws.random(shape)),len(cdf)-1)])
            fit=draw(2048); blocks=draw((128,17)); uniforms=draws.random((128,16))
            states,accept=fresh_chain(blocks,uniforms)
            chain=np.take_along_axis(blocks,states,axis=1)
            reps.append((fit,chain))
            key=f'p{p}_r{rep}_'
            for label,value in dict(fit=fit,blocks=blocks,uniforms=uniforms).items(): raw[key+label]=value
        records.append(reps)
    np.savez_compressed(Path(out)/f'{name}-dataset-{trial:03d}.npz',**raw)
    rows=[]
    for rfit,m in [(256,32),(2048,32),(256,128),(2048,128)]:
        subset=[[(f[:rfit],c[:m]) for f,c in reps] for reps in records]
        estimates=np.array([[contributions(f,c,ITERATIONS).mean(0) for f,c in reps] for reps in subset])
        mean=estimates.mean((0,1))
        boot=bootstrap(subset,ITERATIONS,settings['bootstrap'],np.random.default_rng([20260915,ci,trial,rfit,m,919]))
        lo,hi=np.quantile(boot,[.025,.975],axis=0)
        for j,n in enumerate(ITERATIONS):
            rows.append(dict(config=name,dataset=trial,iteration=n,fit_size=rfit,blocks=m,
                             truth=truth[j],estimate=mean[j],lower=lo[j],upper=hi[j],
                             covered=bool(lo[j]-1e-10<=truth[j]<=hi[j]+1e-10),
                             replication_sd=float(estimates.mean(0)[:,j].std(ddof=1))))
    return rows


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=ROOT/'results/llm-regularised-population-validation')
    ap.add_argument('--datasets',type=int,default=64)
    ap.add_argument('--bootstrap',type=int,default=100)
    ap.add_argument('--population',type=int,default=16)
    ap.add_argument('--prompts',type=int,default=16)
    ap.add_argument('--replications',type=int,default=4)
    ap.add_argument('--workers',type=int,default=16)
    args=ap.parse_args(); settings={**vars(args),'out':str(args.out)}
    args.out.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    manifest=dict(status='running',settings=settings,iterations=ITERATIONS,
                  estimand='uniform mean over fixed finite population; sampled dataset prompts with replacement',
                  bootstrap='pointwise percentile; prompts plus independent fitting and whole chain resampling; fixed replication strata')
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    names=['base','peaky','long']
    context=multiprocessing.get_context('spawn')
    profiles=[]; rows=[]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=context) as executor:
        jobs=[(str(args.out),name,p) for name in names for p in range(args.population)]
        for future in as_completed([executor.submit(build_profile,job) for job in jobs]):
            profiles.append(future.result())
        truths={name:np.mean([p['truth'] for p in profiles if p['config']==name],axis=0).tolist() for name in names}
        print(json.dumps(dict(populations_built=True,truths=truths)),flush=True)
        jobs=[(str(args.out),name,ci,trial,settings,truths[name]) for ci,name in enumerate(names) for trial in range(args.datasets)]
        with (args.out/'estimates.csv').open('w',buffering=1) as f:
            writer=None
            for done,future in enumerate(as_completed([executor.submit(dataset,job) for job in jobs]),1):
                batch=future.result(); rows.extend(batch)
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=batch[0].keys()); writer.writeheader()
                writer.writerows(batch); f.flush()
                print(json.dumps(dict(completed_datasets=done,total=len(jobs),elapsed_seconds=time.monotonic()-start)),flush=True)
    summary=[]
    for name in names:
        for rfit,m in [(256,32),(2048,32),(256,128),(2048,128)]:
            for n in ITERATIONS:
                cells=[r for r in rows if (r['config'],r['fit_size'],r['blocks'],r['iteration'])==(name,rfit,m,n)]
                errors=np.array([r['estimate']-r['truth'] for r in cells]); coverage=np.mean([r['covered'] for r in cells]); count=len(cells)
                z=1.96; denominator=1+z*z/count
                center=(coverage+z*z/(2*count))/denominator
                half=z*math.sqrt(coverage*(1-coverage)/count+z*z/(4*count*count))/denominator
                summary.append(dict(config=name,fit_size=rfit,blocks=m,iteration=n,bias=float(errors.mean()),
                                    rmse=float(np.sqrt(np.mean(errors**2))),coverage=float(coverage),
                                    coverage_wilson_lower=center-half,coverage_wilson_upper=center+half,
                                    bias_mc_se=float(errors.std(ddof=1)/np.sqrt(count))))
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    manifest.update(status='complete',elapsed_seconds=time.monotonic()-start,truths=truths)
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps([r for r in summary if r['iteration']==8],indent=2))


if __name__=='__main__':main()
