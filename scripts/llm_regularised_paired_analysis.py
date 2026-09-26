"""Audited paired priority-MH/SIR analysis, including an expanded prompt probe."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from harness.paired_objective import paired_contributions,selection_probabilities
from harness.objective_certificate import pool_gaps
from harness.regularised_objective import fresh_chain
from harness.gsm_rewards import rewards
RUN=ROOT/'runs/llm-regularised';OUT=ROOT/'results/llm-regularised-expanded-probe'
NAMES=['MH','SIR','MH-SIR'];METRICS=['correct','length','cap_terminated','invalid','empty']


def read_records(folder,ids,fit_size):
    manifest=json.loads(next(folder.glob('manifest-shard*.json')).read_text())
    frozen=manifest['frozen'];blocks=frozen['blocks'];reps=frozen['replications']
    prompts={r['prompt_id']:r for r in map(json.loads,(ROOT/'data/llm-regularised/validation.jsonl').read_text().splitlines())}
    records=[];audit=[];seeds=set()
    for pid in ids:
        path=folder/f'{pid}.jsonl';raw=path.read_bytes();rows=list(map(json.loads,raw.splitlines()))
        if len({r['rollout_id'] for r in rows})!=len(rows):raise ValueError('Duplicate rollout')
        for r in rows:
            if r['seed'] in seeds:raise ValueError('Duplicate seed')
            seeds.add(r['seed'])
            if not r['rollout_id'].startswith(manifest['namespace']+':'):raise ValueError('Namespace mismatch')
            if abs(np.dot(frozen['weights'],r['log_pi'])-r['log_q']-r['log_rho'])>1e-8:raise ValueError('Probability identity')
            expected=rewards(r['text'],prompts[pid]['answer'],r['token_ids'],frozen['cap'],r['termination'])
            if expected!=r['metrics']:raise ValueError('Saved metric mismatch')
        group=[]
        for rep in range(reps):
            f=sorted([r for r in rows if r['replication']==rep and r['role']=='fit' and r['fit_index']<fit_size],key=lambda r:r['fit_index'])
            e=sorted([r for r in rows if r['replication']==rep and r['role']=='evaluation'],key=lambda r:(r['block'],r['proposal']))
            if [r['fit_index'] for r in f]!=list(range(fit_size)):raise ValueError('Missing fitting draws')
            if [(r['block'],r['proposal']) for r in e]!=[(b,n) for b in range(blocks) for n in range(17)]:raise ValueError('Missing evaluation draws')
            uniforms=np.array([r['acceptance_uniform'] for r in e if r['proposal']>0]).reshape(blocks,16)
            group.append(dict(uniforms=uniforms,fit=np.array([r['log_rho'] for r in f]),
                              blocks=np.array([r['log_rho'] for r in e]).reshape(blocks,17),
                              metrics=np.array([[r['metrics'][k] for k in METRICS] for r in e]).reshape(blocks,17,len(METRICS))))
        records.append(group)
        audit.append(dict(prompt_id=pid,raw_records=len(rows),sha256=hashlib.sha256(raw).hexdigest(),path=str(path.relative_to(ROOT))))
    return records,audit


def acceptance_summary(records, count=2000):
    """Replay saved chronological chains; prompt-cluster intervals, no fitting."""
    accepted=[[fresh_chain(r['blocks'],r['uniforms'])[1] for r in reps] for reps in records]
    per_prompt=np.array([np.mean([a.mean(0) for a in reps],axis=0) for reps in accepted])
    rng=np.random.default_rng(20260919)
    boot=per_prompt[rng.integers(len(records),size=(count,len(records)))].mean(1)
    cumulative=np.cumsum(per_prompt.mean(0))/np.arange(1,17)
    boot_cumulative=np.cumsum(boot,axis=1)/np.arange(1,17)
    totals=sum((a.sum(0) for reps in accepted for a in reps),np.zeros(16,dtype=int))
    chains=sum(len(a) for reps in accepted for a in reps)
    return dict(method='Saved-uniform chronological independence MH, initialized with proposal 0 from q',
        definition='Accepted proposals / attempted transitions; initialization excluded; no burn-in',
        weighting='Equal prompt weights; average replications and blocks within prompt',
        steps=list(range(1,17)),per_step=per_prompt.mean(0).tolist(),cumulative=cumulative.tolist(),
        per_step_lower=np.quantile(boot,.025,axis=0).tolist(),
        per_step_upper=np.quantile(boot,.975,axis=0).tolist(),
        cumulative_lower=np.quantile(boot_cumulative,.025,axis=0).tolist(),
        cumulative_upper=np.quantile(boot_cumulative,.975,axis=0).tolist(),
        accepted_per_step=totals.tolist(),attempted_per_step=[chains]*16,
        interval_scope='Pointwise 95% prompt-cluster percentile bootstrap; no fitting dependence',
        bootstrap=count,per_prompt=per_prompt.tolist(),sir='Not applicable: no accept/reject transitions')


def summarize(records,label,size,count):
    out=OUT/label;out.mkdir(parents=True,exist_ok=True)
    iterations=[0,1,2,4,8,16]
    curve=np.array([np.mean([paired_contributions(r['fit'],r['blocks'],n).mean(0) for reps in records for r in reps],axis=0) for n in iterations])
    for reps in records:
        for r in reps:
            u=r['blocks'][:,:9];m=r['metrics'][:,:9]
            a=[(selection_probabilities(u,method)[:,:,None]*m).sum(1) for method in ['mh','sir']]
            r['_task']=np.stack([a[0],a[1],a[0]-a[1]],axis=1)
    rng=np.random.default_rng([20260918,size,997]);boot=[];task_boot=[]
    for b in range(count):
        means=[];task_means=[]
        for p in rng.integers(len(records),size=len(records)):
            for r in records[p]:
                f=r['fit'][rng.integers(size,size=size)]
                indices=rng.integers(len(r['blocks']),size=len(r['blocks']))
                v=r['blocks'][indices]
                means.append(paired_contributions(f,v,8).mean(0))
                task_means.append(r['_task'][indices].mean(0))
        boot.append(np.mean(means,axis=0))
        task_boot.append(np.mean(task_means,axis=0))
        if (b+1)%100==0:print(label,'bootstrap',b+1,flush=True)
    low,high=np.quantile(boot,[.025,.975],axis=0)
    # Exact priority and proportional selection for response-level metrics.
    task=[];gaps=[];outside=[];per_prompt=[]
    for reps in records:
        prompt=[];pg=[]
        for r in reps:
            u=r['blocks'][:,:9];m=r['metrics'][:,:9]
            vals=[(selection_probabilities(u,method)[:,:,None]*m).sum(1).mean(0) for method in ['mh','sir']]
            task.append([*vals,vals[0]-vals[1]])
            pg.append(np.array([pool_gaps(r['blocks'][:,:n+1]).mean() for n in range(17)]))
            prompt.append(paired_contributions(r['fit'],r['blocks'],8).mean(0))
            outside.append(np.mean((u<r['fit'].min())|(u>r['fit'].max())))
        per_prompt.append(np.mean(prompt,axis=0));gaps.append(np.mean(pg,axis=0))
    # Equal-weight fixed prompts with possibly unequal groups: weighted Hoeffding.
    squared_weight_sum=sum(1/(len(records)**2*len(reps)**2*len(r['blocks'])) for reps in records for r in reps)
    clipped=[]
    for reps in records:
        clipped.append(np.mean([[np.minimum(pool_gaps(r['blocks'][:,:n+1]),10).mean() for n in range(17)] for r in reps],axis=0))
    penalty=10*np.sqrt(np.log(16/.05)*squared_weight_sum/2)
    cert=np.mean(gaps,axis=0);certlo=np.maximum(0,np.mean(clipped,axis=0)-penalty);certlo[0]=0
    # Diagnose arbitrary disjoint competitor grouping without changing evaluation pools.
    grouping=[]
    for seed in range(10):
        rr=np.random.default_rng([20260918,seed,11])
        grouping.append(np.mean([paired_contributions(rr.permutation(r['fit']),r['blocks'],8).mean(0) for reps in records for r in reps],axis=0).tolist())
    summary=dict(label=label,prompts=len(records),fit_size=size,iterations=iterations,curve=curve.tolist(),
        acceptance=acceptance_summary(records),
        primary=dict(budget=8,labels=NAMES,estimate=curve[4].tolist(),lower=low.tolist(),upper=high.tolist()),
        metrics=dict(names=METRICS,labels=NAMES,means=np.mean(task,axis=0).tolist(),
                     lower=np.quantile(task_boot,.025,axis=0).tolist(),upper=np.quantile(task_boot,.975,axis=0).tolist()),
        per_prompt=np.asarray(per_prompt).tolist(),outside_fit_range=float(np.mean(outside)),
        grouping_estimates=grouping,certificate=dict(mean=cert.tolist(),lower=certlo.tolist(),cap=10,alpha=.05,
        scope='Simultaneous over n=1,...,16 for this fixed prompt cohort only'),
        bootstrap=count,interval_scope='Prompt/fitting/group paired bootstrap at n=8 only; finite fitting bias excluded',
        objective_claim='Exploratory unless controlled bias/coverage and fitting-sensitivity gates pass',official_test_accessed=False)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    np.savez_compressed(out/'bootstrap.npz',primary=np.array(boot))
    os.environ.setdefault('MPLCONFIGDIR','/tmp/regularised-mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(6.4,4.4),layout='constrained')
    fig.suptitle('Exploratory fitted objectives; bias/coverage not certified',fontsize=9)
    for j,color in enumerate(['#0072B2','#009E73']):
        ax.plot(iterations,curve[:,j],'o-',color=color,label=NAMES[j]+' integrated estimate')
        ax.errorbar([8],[curve[4,j]],yerr=[[curve[4,j]-low[j]],[high[j]-curve[4,j]]],color=color,capsize=3)
    ax.plot(range(17),cert,'--',color='#D55E00',label='Certificate empirical mean')
    ax.plot(range(17),certlo,':',color='.25',label='95% bound, fixed prompts')
    ax.set(xlabel='Extra candidates n (M=n+1)',ylabel=r'$\Delta J/\beta$ (nats)',title=f'{label}: {len(records)} validation prompts')
    ax.legend(fontsize=8);ax.grid(alpha=.15)
    for ext in ['pdf','png','svg']:fig.savefig(out/f'objective.{ext}',dpi=250)
    plt.close(fig)
    (out/'caption.txt').write_text('Integrated priority MH and proportional SIR on shared independent proposal pools. Error bars are nominal paired refit-bootstrap 95% intervals at n=8 only. Controlled rare-weight coverage checks failed, so these fitted-objective intervals do not support confirmatory claims. Other budgets are exploratory point estimates. Certificate bounds are simultaneous over budgets, conditional on this fixed prompt cohort, not population-prompt bounds. Fitting bias is not included.\n')
    return summary


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--expanded',action='store_true');ap.add_argument('--bootstrap',type=int,default=500)
    args=ap.parse_args();OUT.mkdir(exist_ok=True)
    original=[json.loads(s)['prompt_id'] for s in (ROOT/'data/llm-regularised/pilot.jsonl').read_text().splitlines()]
    pool=RUN/'estimator-pilot-continuous-cap1024-w0.5'
    records,audit=read_records(pool,original,256)
    summaries=[summarize(records,'pilot16-integrated-fit256',256,args.bootstrap)]
    if args.expanded:
        ids=[json.loads(s)['prompt_id'] for s in (OUT/'prompts.jsonl').read_text().splitlines()]
        new,checks=read_records(RUN/'expanded-probe-cap1024-w0.5',ids,256);audit+=checks
        summaries.append(summarize(new,'new48-integrated-fit256',256,args.bootstrap))
        summaries.append(summarize(records+new,'combined64-integrated-fit256',256,args.bootstrap))
        selected=json.loads((OUT/'sensitivity-prompts.json').read_text())
        for size in [256,1024,4096]:
            subset,checks=read_records(pool,selected,size);audit+=checks
            summaries.append(summarize(subset,f'sensitivity4-fit{size}',size,args.bootstrap))
    (OUT/'record-audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    (OUT/'paired-results.json').write_text(json.dumps(summaries,indent=2)+'\n')
    sources=[Path(__file__),ROOT/'harness/paired_objective.py',ROOT/'harness/regularised_objective.py',ROOT/'harness/objective_certificate.py']
    (OUT/'analysis-provenance.json').write_text(json.dumps(dict(command=sys.argv,source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}),indent=2)+'\n')


if __name__=='__main__':main()
