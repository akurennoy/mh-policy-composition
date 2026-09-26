"""Analyse independent Gemma fitting pools and fresh-proposal blocks.

No target normaliser, reward-only proxy, monotonicity fitting or improvement
clipping. Intervals refit the ratio in every bootstrap draw.
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from harness.regularised_objective import contributions,fresh_chain
from harness.objective_certificate import certificate_curve
ITERATIONS=[0,1,2,4,8,16]
METRICS=['correct','length','invalid','empty','cap_terminated','short256','short128','short']


def load_records(folder,fit_size):
    manifests=[json.loads(p.read_text()) for p in sorted(folder.glob('manifest-shard*.json'))]
    if not manifests or any(m['frozen']!=manifests[0]['frozen'] for m in manifests):
        raise ValueError('Missing or inconsistent generation manifests')
    frozen=manifests[0]['frozen']; namespace=manifests[0]['namespace']
    if frozen['replications']!=4 or frozen['blocks']!=32 or frozen['n_max']!=16:
        raise ValueError('Unsupported pilot design')
    prompts=[json.loads(s) for s in (ROOT/'data/llm-regularised/pilot.jsonl').read_text().splitlines()]
    records=[]; total_rollouts=0; total_tokens=0; all_seeds=set()
    for prompt in prompts:
        raw=[json.loads(s) for s in (folder/f"{prompt['prompt_id']}.jsonl").read_text().splitlines()]
        if len({r['rollout_id'] for r in raw})!=len(raw): raise ValueError('Duplicate rollout IDs')
        for row in raw:
            if not row['rollout_id'].startswith(namespace+':'): raise ValueError('Mismatched rollout namespace')
            if row['seed'] in all_seeds: raise ValueError('Reused rollout seed')
            all_seeds.add(row['seed'])
        total_rollouts+=len(raw); total_tokens+=sum(len(r['token_ids']) for r in raw)
        reps=[]
        for rep in range(4):
            fitting=sorted([r for r in raw if r['replication']==rep and r['role']=='fit' and r['fit_index']<fit_size],key=lambda r:r['fit_index'])
            if [r['fit_index'] for r in fitting]!=list(range(fit_size)): raise ValueError('Incomplete fitting pool')
            evaluation=sorted([r for r in raw if r['replication']==rep and r['role']=='evaluation'],key=lambda r:(r['block'],r['proposal']))
            if [(r['block'],r['proposal']) for r in evaluation]!=[(b,n) for b in range(32) for n in range(17)]:
                raise ValueError('Incomplete evaluation blocks')
            blocks=np.array([r['log_rho'] for r in evaluation]).reshape(32,17)
            uniforms=np.array([r['acceptance_uniform'] for r in evaluation if r['proposal']>0]).reshape(32,16)
            states,accepted=fresh_chain(blocks,uniforms)
            metrics=np.array([[int(len(r['token_ids'])<int(k.removeprefix('short'))) if k in ('short128','short256') else r['metrics'][k] for k in METRICS] for r in evaluation],dtype=float).reshape(32,17,len(METRICS))
            chain_metrics=np.take_along_axis(metrics,states[:,:,None],axis=1)
            reps.append(dict(fit=np.array([r['log_rho'] for r in fitting]), proposals=blocks,
                             chain=np.take_along_axis(blocks,states,axis=1),metrics=chain_metrics,
                             accepted=accepted,states=states,uniforms=uniforms))
        records.append(reps)
    return records,prompts,frozen,dict(available_rollouts=total_rollouts,available_generated_tokens=total_tokens)


def estimate(records,fit_size):
    objective=[]; metric_values=[]; paired=[]
    for reps in records:
        for r in reps:
            objective.append(contributions(r['fit'][:fit_size],r['chain'],ITERATIONS).mean(0))
            m=r['metrics'][:,ITERATIONS,:]
            metric_values.append(m.mean(0)); paired.append((m-r['metrics'][:,0,None,:]).mean(0))
    return np.mean(objective,axis=0),np.mean(metric_values,axis=0),np.mean(paired,axis=0)


def resample(records,fit_size,count,rng):
    curves=[]; task=[]
    for _ in range(count):
        obj=[]; met=[]
        for p in rng.integers(len(records),size=len(records)):
            for r in records[p]:
                fit=r['fit'][:fit_size]; fit=fit[rng.integers(fit_size,size=fit_size)]
                index=rng.integers(len(r['chain']),size=len(r['chain']))
                obj.append(contributions(fit,r['chain'][index],ITERATIONS).mean(0))
                chosen=r['metrics'][index]
                met.append((chosen[:,ITERATIONS,:]-chosen[:,0,None,:]).mean(0))
        curves.append(np.mean(obj,axis=0)); task.append(np.mean(met,axis=0))
    return np.asarray(curves),np.asarray(task)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--folder',type=Path,default=ROOT/'runs/llm-regularised/estimator-pilot-w0.5')
    ap.add_argument('--fit-size',type=int,choices=[256,512,1024,2048],default=256)
    ap.add_argument('--bootstrap',type=int,default=200)
    ap.add_argument('--delta-min',type=float,default=.05)
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    records,prompts,frozen,cost=load_records(args.folder,args.fit_size)
    out=args.out or ROOT/f'results/llm-regularised-pilot/fit-{args.fit_size}'
    out.mkdir(parents=True,exist_ok=True)
    certificate=certificate_curve(np.array([np.concatenate([r['proposals'] for r in reps]) for reps in records]))
    (out/'certificate.json').write_text(json.dumps(certificate,indent=2)+'\n')
    rows=[]; detail=[]
    for size in [s for s in [256,512,1024,2048] if s<=args.fit_size]:
        means,task,task_difference=estimate(records,size)
        boot,task_boot=resample(records,size,args.bootstrap,np.random.default_rng([20260915,size,111]))
        low,high=np.quantile(boot,[.025,.975],axis=0)
        task_low,task_high=np.quantile(task_boot,[.025,.975],axis=0)
        for j,n in enumerate(ITERATIONS):
            rep_means=np.array([[contributions(r['fit'][:size],r['chain'],[n]).mean() for r in reps] for reps in records])
            row=dict(fit_size=size,iteration=n,improvement=float(means[j]),lower=float(low[j]),upper=float(high[j]),
                     prompts=len(records),blocks=32,replications=4,algorithm_rollouts=n+1,
                     fitting_evaluation_rollouts=len(records)*4*(size+32*17),
                     replication_sd=float(rep_means.mean(0).std(ddof=1)),
                     acceptance=float(np.mean([r['accepted'][:,:n].mean() for reps in records for r in reps])) if n else None,
                     outside_fit_range=float(np.mean([((r['chain'][:,n]<r['fit'][:size].min())|(r['chain'][:,n]>r['fit'][:size].max())).mean() for reps in records for r in reps])))
            for k,metric in enumerate(METRICS):
                row[metric]=float(task[j,k]); row[metric+'_paired_difference']=float(task_difference[j,k])
                row[metric+'_difference_lower']=float(task_low[j,k]);row[metric+'_difference_upper']=float(task_high[j,k])
            cert=certificate['rows'][n]
            row.update(certificate_mean=cert['mean'],certificate_lower=cert['lower'],certificate_clipped_mean=cert['clipped_mean'])
            rows.append(row)
            for p,reps in enumerate(records):
                for rep,r in enumerate(reps):
                    detail.append(dict(prompt_id=prompts[p]['prompt_id'],replication=rep,fit_size=size,iteration=n,
                                       improvement=float(rep_means[p,rep])))
    for name,data in [('curve.csv',rows),('per-prompt-replication.csv',detail)]:
        with (out/name).open('w') as f:
            w=csv.DictWriter(f,fieldnames=data[0].keys());w.writeheader();w.writerows(data)
    for p,reps in enumerate(records):
        np.savez_compressed(out/f"{prompts[p]['prompt_id']}.npz",**{f'r{rep}_{k}':v for rep,r in enumerate(reps) for k,v in r.items()})
    primary=next(r for r in rows if r['fit_size']==args.fit_size and r['iteration']==8)
    sensitivity=[r for r in rows if r['iteration']==8]
    summary=dict(stage='validation_pilot_only',frozen=frozen,primary=primary,fitting_sensitivity=sensitivity,
                 delta_min=args.delta_min,target_ci_half_width=args.delta_min/2,
                 precision_target_met=(primary['upper']-primary['lower'])/2<args.delta_min/2,
                 intervals='pointwise; n=8 designated endpoint, other iterations exploratory; refit bootstrap',
                 bootstrap_draws=args.bootstrap,cost=cost,official_test_accessed=False,certificate=certificate)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    os.environ.setdefault('MPLCONFIGDIR','/tmp/regularised-mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(6,4))
    for size in sorted({r['fit_size'] for r in rows}):
        selected=[r for r in rows if r['fit_size']==size]
        ax.plot(ITERATIONS,[r['improvement'] for r in selected],'o-',label=f'fit={size}')
        ax.fill_between(ITERATIONS,[r['lower'] for r in selected],[r['upper'] for r in selected],alpha=.15)
    cr=certificate['rows']
    ax.plot([r['iteration'] for r in cr],[r['mean'] for r in cr],'--',color='#D55E00',label='Certificate: empirical mean')
    ax.plot([r['iteration'] for r in cr],[r['lower'] for r in cr],':',color='#333333',label='95% simultaneous lower bound (fixed prompts)')
    ax.axhline(0,color='grey',lw=.8);ax.set(xlabel='MH proposals n (deployed rollouts n+1)',ylabel=r'Objective improvement $\Delta J/\beta$ (nats)',title='Validation pilot, correctness weight 0.5')
    ax.legend();fig.tight_layout();fig.savefig(out/'objective-pilot.png',dpi=160);plt.close(fig)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
