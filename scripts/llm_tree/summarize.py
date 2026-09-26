"""Question-cluster summaries and plots for the frozen continuation-tree run."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.certificates.common import atomic,sha


def summarize(result,cache,config):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    files=sorted((result/'evaluation/evaluations').glob('*.json'))
    if len(files)!=1200:raise ValueError(f'Incomplete final evaluation: {len(files)}/1200')
    records=[json.loads(p.read_text()) for p in files]
    ids=[p['prompt_id'] for p in config['evaluation']]
    draws=np.random.default_rng(config['bootstrap_seed']).integers(0,len(ids),
        size=(config['bootstrap_draws'],len(ids)))
    metrics=['baseline_kl','mh_kl','sir_kl','mh_gain','sir_gain','objective_gap','expected_certificate']
    summary=[];per_question=[]
    for top_k,horizon in [(8,4),*map(tuple,config['sensitivities'])]:
        for context in ['original','midpoint']:
            for weight in config['weights']:
                selected={r['prompt_id']:r for r in records if
                    (r['top_k'],r['horizon'],r['context'],r['weight'])==(top_k,horizon,context,weight)}
                if set(selected)!=set(ids):raise ValueError('Final question coverage changed')
                for index,m in enumerate(config['budgets']):
                    rows=[selected[pid]['rows'][index] for pid in ids]
                    if any(row['M']!=m for row in rows):raise ValueError('Budget order changed')
                    row=dict(top_k=top_k,horizon=horizon,context=context,weight=weight,M=m,
                        questions=len(ids),unresolved_questions=sum(r['unresolved_gap'] for r in rows),
                        certificate_mc_se=float(np.sqrt(sum(r['certificate_mc_se']**2 for r in rows))/len(ids)))
                    for key in metrics:
                        values=np.array([r[key] for r in rows])
                        lo,hi=np.quantile(values[draws].mean(axis=1),[.025,.975])
                        row[key]=float(values.mean());row[key+'_lower']=float(lo);row[key+'_upper']=float(hi)
                        row[key+'_question_sd']=float(values.std(ddof=1))
                    summary.append(row)
                    per_question.extend(dict(prompt_id=pid,top_k=top_k,horizon=horizon,
                        context=context,weight=weight,**r) for pid,r in zip(ids,rows))
    for name,rows in [('summary.csv',summary),('per-question.csv',per_question)]:
        with (result/name).open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            writer.writeheader();writer.writerows(rows)
    atomic(result/'summary.json',dict(complete=True,questions=50,contexts_per_question=2,
        rows=summary,reporting_resolution_nats=1e-10,
        interval='pointwise 95% bootstrap of whole questions; identical resampling indices for all contexts, weights, budgets and sensitivities',
        bootstrap_seed=config['bootstrap_seed'],bootstrap_draws=config['bootstrap_draws'],
        certificate_uncertainty='Separate Monte Carlo SE; sample mean is not a certified lower confidence bound'))
    style={'font.size':9,'axes.titlesize':10,'axes.labelsize':9,'legend.fontsize':8,
           'pdf.fonttype':42,'ps.fonttype':42}
    with plt.rc_context(style):
        for mode in ['kl','gain-certificate']:
            fig,axes=plt.subplots(2,3,figsize=(10,5.8),sharex=True)
            for ci,context in enumerate(['original','midpoint']):
                for wi,weight in enumerate(config['weights']):
                    ax=axes[ci,wi]
                    rows=[r for r in summary if (r['top_k'],r['horizon'],r['context'],r['weight'])==(8,4,context,weight)]
                    x=np.array([r['M'] for r in rows])
                    series=[('mh_kl','MH','#0072B2'),('sir_kl','SIR','#D55E00')] if mode=='kl' else [
                        ('mh_gain','MH gain','#0072B2'),('sir_gain','SIR gain','#D55E00'),
                        ('expected_certificate','Mean certificate','#009E73')]
                    for key,label,color in series:
                        y=np.array([r[key] for r in rows]);lower=np.array([r[key+'_lower'] for r in rows]);upper=np.array([r[key+'_upper'] for r in rows])
                        if mode=='kl':
                            unresolved=y<=1e-10
                            ax.plot(x,np.maximum(y,1e-10),'o-',label=label,color=color,markersize=3)
                            ax.plot(x[unresolved],np.full(unresolved.sum(),1e-10),'v',color=color)
                            ax.fill_between(x,np.maximum(lower,1e-10),np.maximum(upper,1e-10),alpha=.12,color=color)
                        else:
                            ax.plot(x,y,'o-',label=label,color=color,markersize=3)
                            ax.fill_between(x,lower,upper,alpha=.12,color=color)
                    if mode=='kl':
                        ax.axhline(max(rows[0]['baseline_kl'],1e-10),color='.3',ls='--',label='Local decoder')
                        ax.set_yscale('log')
                    ax.set_title(f'{context.capitalize()}, accuracy weight {weight:g}')
                    ax.grid(alpha=.2);ax.set_xticks(config['budgets'])
                    if ci==1:ax.set_xlabel('Candidate budget M')
                    if wi==0:ax.set_ylabel('KL to tree target (nats)' if mode=='kl' else 'Consensus gain (nats)')
            handles,labels=axes[0,0].get_legend_handles_labels()
            fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False)
            fig.suptitle('Trained LLM policies: shared reference top 8, horizon 4')
            fig.tight_layout(rect=(0,.05,1,.95))
            for suffix in ['pdf','svg','png']:
                p=result/f'{mode}.{suffix}';fig.savefig(p,dpi=180,bbox_inches='tight')
                if suffix=='svg':p.write_text('\n'.join(line.rstrip() for line in p.read_text().splitlines())+'\n')
            plt.close(fig)
    stats=[json.loads(p.read_text()) for p in (cache/'evaluation').glob('*/*.json')]
    contexts=[json.loads(p.read_text()) for p in (result/'evaluation/contexts').glob('*.json')]
    atomic(result/'compute.json',dict(context_trees=len(stats),
        nonterminal_prefixes_per_model=sum(r['nonterminal_prefixes'] for r in stats),
        gpu_forward_calls=sum(r['forward_calls'] for r in stats),
        tree_seconds=sum(r['seconds'] for r in stats),
        reference_generation_seconds=sum(r['reference_generation_seconds'] for r in contexts),
        peak_allocated_gb=max(r['peak_allocated_gb'] for r in stats),
        midpoint_fallbacks=sum(r['midpoint_fallback'] for r in contexts),
        scope='Offline construction and analysis; not sampler serving cost'))
    table=['# Trained LLM continuation-tree results','',
        'Primary evaluation: 50 GSM8K test questions, two contexts, shared reference top 8 and horizon 4. All values are nats. Intervals in summary.csv bootstrap whole questions; certificate Monte Carlo uncertainty is separate.','',
        '| Context | Accuracy weight | Local KL | MH KL (M=9) | SIR KL (M=9) | Objective gap | Gap question SD | Mean certificate | MC SE | Unresolved / 50 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in summary:
        if (row['top_k'],row['horizon'],row['M'])!=(8,4,9):continue
        table.append(f"| {row['context']} | {row['weight']} | {row['baseline_kl']:.8g} | {row['mh_kl']:.8g} | {row['sir_kl']:.8g} | {row['objective_gap']:.8g} | {row['objective_gap_question_sd']:.8g} | {row['expected_certificate']:.8g} | {row['certificate_mc_se']:.3g} | {row['unresolved_questions']} |")
    table += ['', 'The target is the sequence product of separately masked and renormalized adapters. These are direct consensus-objective comparisons on short restricted continuations. DPO training does not establish an equivalence to the original reward objective. The observed ordering illustrates the theorem and does not measure its full-response objective gap.',
        '', 'Numerical resolution is 1e-10 nats; smaller gaps are unresolved. Full-distribution computations remove sampling and density-estimation error, while floating-point and quadrature errors remain controlled numerically. Certificate means use 100,000 IID pools and are not certified lower bounds.',
        '', 'Cached sensitivity results (top 8 at horizons 2 and 3, top 4 at horizon 4) are in summary.csv. Per-question results and retained mask masses are saved with the evaluation records. This short-horizon sweep does not test a long-response asymptotic theorem.']
    (result/'REPORT.md').write_text('\n'.join(table)+'\n')
    atomic(result/'artifact-manifest.json',dict(
        output_sha256={str(p.relative_to(result)):sha(p) for p in sorted(result.rglob('*'))
                      if p.is_file() and p.name not in ['artifact-manifest.json','status.json']},
        tree_sha256={str(p.relative_to(ROOT)):sha(p) for p in sorted(cache.glob('*/*/*.npz'))},
        raw_retrieval='Tree caches are local, checksum-addressed artefacts; external retrieval not yet verified'))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.parse_args()
    c=json.loads((ROOT/'experiments/llm-tree/config.json').read_text())
    summarize(ROOT/'results/llm-tree',ROOT/'runs/llm-tree',c)
