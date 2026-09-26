"""Rebuild numerical manuscript displays; preserve archived reference PDFs."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/reproduced-figures';OUT.mkdir(exist_ok=True)
def read(p):return json.loads((ROOT/p).read_text())
colors=['#0072B2','#D55E00','#009E73'];weights=[.25,.5,.75]
fig,axes=plt.subplots(2,3,figsize=(13,7),layout='constrained')
for ti,task in enumerate(['gsm8k','hh-rlhf-gpt2']):
 cert=read(f'results/certificates/{task}/summary.json');d=read(f'results/output-evaluation/{task}/summary.json')
 xkey,ykey=('length','accuracy') if ti==0 else ('harmlessness','helpfulness');scale=100 if ti==0 else 1
 for w,color in zip(weights,colors):
  c=next(r for r in cert['results'] if r['weight']==w)['certificate']['rows']
  for key,style in [('mean','-'),('lower','--')]:axes[ti,0].plot([r['n']+1 for r in c],[r[key] for r in c],style,color=color,label=f'w={w}' if key=='mean' else None)
  rows=[r for r in d['rows'] if r['weight']==w and r['method']=='mh'];axes[ti,1].plot([r[xkey] for r in rows],[scale*r[ykey] for r in rows],'o-',color=color,label=f'w={w}')
  q=next(r for r in d['rows'] if r['weight']==w and r['method']=='q' and r['M']==1);axes[ti,1].scatter(q[xkey],scale*q[ykey],marker='x',s=75,color=color)
  c=next(r for r in d['contrasts'] if r['weight']==w and r['M']==17 and r['contrast']=='mh-minus-q')
  # GSM8K length change gets its own right-hand axis, since units differ.
  ax=axes[ti,2];v=scale*c[ykey];ax.errorbar(w,v,yerr=[[v-scale*c[ykey+'_lo']],[scale*c[ykey+'_hi']-v]],fmt='o',color=color)
  if ti==1:ax.errorbar(w+.03,c[xkey],yerr=[[c[xkey]-c[xkey+'_lo']],[c[xkey+'_hi']-c[xkey]]],fmt='s',color=color)
 if ti==0:
  twin=axes[ti,2].twinx()
  for w,color in zip(weights,colors):
   c=next(r for r in d['contrasts'] if r['weight']==w and r['M']==17 and r['contrast']=='mh-minus-q');twin.errorbar(w+.03,c['length'],yerr=[[c['length']-c['length_lo']],[c['length_hi']-c['length']]],fmt='s',color=color)
  twin.set_ylabel('Length change (tokens; squares)')
 axes[ti,0].set(xlabel='Candidate budget M',ylabel='Certificate (nats)',title=task);axes[ti,0].legend(fontsize=8)
 axes[ti,1].set(xlabel=xkey,ylabel='Accuracy (%)' if ti==0 else ykey,title='MH and local decoding (crosses)')
 axes[ti,2].axhline(0,color='gray',lw=.6);axes[ti,2].set(xlabel='Weight',ylabel='Accuracy change (pp; circles)' if ti==0 else 'Reward change (circles: helpful; squares: harmless)',title='MH minus local, M=17')
fig.savefig(OUT/'llm-results.pdf');plt.close(fig)
rows=read('results/enumerable-exact/summary.json')
for mode in ['mh-sir','greedy']:
 fig,axs=plt.subplots(1,5,figsize=(15,3),layout='constrained')
 for ax,name in zip(axs,['base','peaky','flat','short','long']):
  rs=[r for r in rows if r['config']==name]
  for key,label in ([('mh_kl','MH'),('sir_kl','SIR')] if mode=='mh-sir' else [('mh_kl','Sample initialization'),('greedy_kl','Greedy initialization')]):ax.plot([r['budget'] for r in rs],[max(1e-16,r[key]) for r in rs],'o-',label=label)
  ax.set(xscale='log',yscale='log',xlabel='Candidate budget',ylabel='Mean KL',title=name)
 axs[0].legend(fontsize=7);fig.savefig(OUT/f'enumerable-{mode}.pdf');plt.close(fig)
print(OUT.relative_to(ROOT))
