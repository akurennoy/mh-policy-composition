"""Standalone, matched-budget MH/SIR objective figure from independent pools."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from harness.sir_objective import sir_contributions
from llm_regularised_pilot_analyse import load_records, ITERATIONS


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--fit-size',type=int,default=256)
    ap.add_argument('--bootstrap',type=int,default=200)
    args=ap.parse_args()
    base=ROOT/'results/llm-regularised-continuous1024-pilot'/f'fit-{args.fit_size}'
    out=ROOT/'results/gsm8k-draft-update-20260918'/f'objective-mh-sir-fit{args.fit_size}'
    out.mkdir(parents=True,exist_ok=True)
    records,_,frozen,_=load_records(ROOT/'runs/llm-regularised/estimator-pilot-continuous-cap1024-w0.5',args.fit_size)
    mean=np.mean([sir_contributions(r['fit'],r['proposals'],ITERATIONS).mean(0)
                  for reps in records for r in reps],axis=0)
    rng=np.random.default_rng([20260915,args.fit_size,111])
    boots=[]
    for b in range(args.bootstrap):
        values=[]
        for p in rng.integers(len(records),size=len(records)):
            for r in records[p]:
                fit=r['fit'][rng.integers(args.fit_size,size=args.fit_size)]
                index=rng.integers(len(r['proposals']),size=len(r['proposals']))
                values.append(sir_contributions(fit,r['proposals'][index],ITERATIONS).mean(0))
        boots.append(np.mean(values,axis=0))
        if (b+1)%25==0: print(f'Bootstrap {b+1}/{args.bootstrap}',flush=True)
    lo,hi=np.quantile(boots,[.025,.975],axis=0)
    with (base/'curve.csv').open() as f:
        mh=[r for r in csv.DictReader(f) if int(r['fit_size'])==args.fit_size]
    cert=json.loads((base/'certificate.json').read_text())
    rows=[]
    for j,n in enumerate(ITERATIONS):
        m=next(r for r in mh if int(r['iteration'])==n)
        rows.append(dict(iteration=n,rollouts=n+1,mh=float(m['improvement']),
                         mh_lower=float(m['lower']),mh_upper=float(m['upper']),
                         sir=float(mean[j]),sir_lower=float(lo[j]),sir_upper=float(hi[j]),
                         sir_fitting_groups=args.fit_size//n if n else 0,
                         certificate_mean=cert['rows'][n]['mean'],
                         certificate_lower=cert['rows'][n]['lower']))
    with (out/'curve.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    summary=dict(frozen=frozen,fit_size=args.fit_size,bootstrap_draws=args.bootstrap,rows=rows,
                 sir_method='Independent disjoint fitting groups estimate f_M(u)=M E[sigmoid(u-logsumexp(U_1,...,U_(M-1)))]; integrate candidate selection exactly inside each evaluation pool',
                 uncertainty='Pointwise hierarchical prompt/fitting/block bootstrap, refitting SIR density each draw; does not cover finite fitting approximation bias',
                 certificate=cert,official_test_accessed=False)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    os.environ.setdefault('MPLCONFIGDIR','/tmp/regularised-mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'svg.fonttype':'none',
                         'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(6.2,4.4),layout='constrained')
    x=np.array(ITERATIONS)
    for prefix,color,marker,label in [('mh','#0072B2','o','MH: estimated improvement'),
                                      ('sir','#009E73','s','SIR: estimated improvement')]:
        ax.fill_between(x,[r[prefix+'_lower'] for r in rows],[r[prefix+'_upper'] for r in rows],color=color,alpha=.13,linewidth=0)
        ax.plot(x,[r[prefix] for r in rows],marker+'-',color=color,markersize=4,label=label)
    cr=cert['rows']; cx=[r['iteration'] for r in cr]
    ax.plot(cx,[r['mean'] for r in cr],'--',color='#D55E00',label='Certificate: empirical mean (both methods)')
    ax.plot(cx,[r['lower'] for r in cr],':',color='#333333',label='95% lower bound (fixed prompts)')
    ax.axhline(0,color='.6',lw=.7);ax.axvline(8,color='.65',ls=':',lw=.8)
    ax.set(xlabel='Extra candidates n (total rollouts M = n + 1)',
           ylabel=r'Objective improvement $\Delta J/\beta$ (nats)',
           title='GSM8K validation pilot · 16 problems',xticks=[0,1,2,4,8,16],xlim=(-.4,16.4))
    ax.legend(loc='lower right',fontsize=8,framealpha=.95)
    ax.grid(axis='y',color='.92');ax.set_axisbelow(True)
    for ext in ['pdf','svg','png']:fig.savefig(out/f'objective-mh-sir.{ext}',dpi=300)
    plt.close(fig)
    caption=f'''Matched-budget MH and ordinary SIR on the same 16 GSM8K validation
problems, equal specialist weights and a 1,024-token cap. At budget n, MH uses
one initial q draw and n proposals; SIR selects proportionally to rho among
M=n+1 independent q candidates. Both use the same saved evaluation groups.
Four replications each use 32 groups and {args.fit_size} independent fitting draws
per problem. SIR selection is integrated exactly within each candidate group;
its marginal density ratio is estimated using disjoint groups of M−1 fitting
draws ({args.fit_size//8} fitting groups at n=8). Shading gives pointwise 95%
hierarchical bootstrap intervals with density refitting ({args.bootstrap} draws),
not fitting-bias bounds. The designated MH endpoint is n=8; the added SIR
comparison is exploratory. The dashed certificate mean applies to both methods.
Its dotted, simultaneous 95% Hoeffding lower bound uses B=10 and alpha=.05 across
n=1,...,16, conditional on these fixed prompts; it is not a population-prompt
confidence bound. A single common certificate implies both method bounds, so
adding SIR does not create a second certificate confidence event. Units are
normalized objective improvement Delta J / beta. No official-test data is used.
'''
    (out/'caption.txt').write_text(caption)
    print(json.dumps(rows[ITERATIONS.index(8)],indent=2),flush=True)
    print(out)


if __name__=='__main__':main()
