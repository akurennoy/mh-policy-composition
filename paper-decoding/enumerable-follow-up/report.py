"""Generate review artifacts from saved per-batch counts and validation records."""
import csv,hashlib,itertools,json,math,sys
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_comparison import HERE,OUT,NAMES,CONFIGS,save_json
from run_estimator import OUT as EST,ITER,CELLS
RESULT=HERE/'results'
LABELS={'q':'q (one decode)','mh':'MH correction','sir':'SIR','max_rho':'Maximum-score selection','smc_every':'SMC, every step','smc_adaptive':'SMC, adaptive','same_space_re':'Same-space replica exchange','length_space_re':'Length-space replica exchange','target':'Exact-target sampling diagnostic'}
def writecsv(path,rows):
 if not rows:return
 with Path(path).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def wilson(p,n):
 z=1.95996398454;d=1+z*z/n;c=(p+z*z/(2*n))/d;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d;return c-h,c+h

def comparisons():
 groups=defaultdict(list);raw=[]
 for file in sorted(OUT.glob('*-seed*/b*-batch*.json')):
  d=json.loads(file.read_text())
  if d['batch']==99:continue
  for r in d['rows']:
   row={k:d[k] for k in ['config','policy_seed','budget','method','batch']};row.update(r);raw.append(row)
   groups[tuple(row[k] for k in ['config','policy_seed','budget','method','n'])].append(row)
 summaries=[];index={}
 for key,rows in sorted(groups.items()):
  name,seed,budget,method,n=key;v=np.array([r['binned_tv'] for r in rows]);sd=float(v.std(ddof=1));sem=sd/math.sqrt(len(v));half=float(t.ppf(.975,len(v)-1)*sem)
  bins=np.array([r['bin_counts'] for r in rows]);target=np.load(OUT/f'{name}-seed{seed}/bin-cache.npz')['target_bins']
  exact=None;efull=None
  if method in ['q','mh']:
   ex=json.loads((OUT/f'{name}-seed{seed}/exact-controls.json').read_text());c=next(c for c in ex if c['iteration']==(0 if method=='q' else budget-1));exact=c['binned_tv'];efull=c['full_tv']
  if method=='target':exact=0.;efull=0.
  r=dict(config=name,policy_seed=seed,budget=budget,method=method,n=n,batches=len(v),mean_batch_tv=float(v.mean()),batch_sd=sd,mc_se=sem,ci_lower=float(v.mean()-half),ci_upper=float(v.mean()+half),pooled_tv=float(np.abs(bins.sum(0)/bins.sum()-target).sum()/2),exact_binned_tv=exact,empirical_minus_exact=None if exact is None else float(v.mean()-exact),mean_empirical_full_tv=float(np.mean([r['empirical_full_tv'] for r in rows])),exact_full_tv=efull)
  summaries.append(r);index[key]=r
 writecsv(RESULT/'comparison-summary.csv',summaries)
 # One row per saved batch, with bin counts as JSON; exact target masses/mapping in problem.npz.
 writecsv(RESULT/'comparison-batches.csv',[{**r,'bin_counts':json.dumps(r['bin_counts'])} for r in raw])
 diffs=[]
 strata=sorted({(k[0],k[1],k[2],k[4]) for k in groups})
 for name,seed,budget,n in strata:
  methods=[m for m in NAMES if (name,seed,budget,m,n) in groups and m!='target']
  for a,b in itertools.combinations(methods,2):
   aa={r['batch']:r['binned_tv'] for r in groups[name,seed,budget,a,n]};bb={r['batch']:r['binned_tv'] for r in groups[name,seed,budget,b,n]}
   v=np.array([aa[j]-bb[j] for j in sorted(aa.keys()&bb.keys())]);sem=float(v.std(ddof=1)/np.sqrt(len(v)));mean=float(v.mean());half=t.ppf(.975,len(v)-1)*sem;family=t.ppf(1-.05/(2*7),len(v)-1)*sem
   diffs.append(dict(config=name,policy_seed=seed,budget=budget,n=n,method_a=a,method_b=b,difference_a_minus_b=mean,mc_se=sem,ci_lower=float(mean-half),ci_upper=float(mean+half),seven_comparison_bonferroni_lower=float(mean-family),seven_comparison_bonferroni_upper=float(mean+family)))
 writecsv(RESULT/'pairwise-differences.csv',diffs)
 robustness=[]
 for name in CONFIGS:
  for method in NAMES:
   if method in ['mh','target']:continue
   values=[];within=[]
   for seed in range(3 if name=='long' else 10):
    if (name,seed,9,method,100000) not in index:continue
    a=index[name,seed,9,method,100000];b=index[name,seed,9,'mh',100000]
    values.append(a['mean_batch_tv']-b['mean_batch_tv']);within.append(a['mc_se']**2+b['mc_se']**2)
   if len(values)<2:continue
   v=np.array(values);variance=float(v.var(ddof=1));withinmean=float(np.mean(within))
   robustness.append(dict(config=name,method=method,instances=len(v),mean_difference_vs_mh=float(v.mean()),across_instance_sd=float(v.std(ddof=1)),min_difference=float(v.min()),q25=float(np.quantile(v,.25)),median=float(np.median(v)),q75=float(np.quantile(v,.75)),max_difference=float(v.max()),mean_within_instance_mc_variance=withinmean,between_instance_variance_moment_estimate=variance-withinmean,per_instance_differences=json.dumps(v.tolist())))
 writecsv(RESULT/'policy-robustness.csv',robustness)
 lines=['# Regenerated matched-compute comparison','', 'New run: policy seed 0 in each regime; eight independent batches of 1,000,000 returned responses per method. Entries are mean batch 32-bin TV ± across-batch SD. All rows are sampled. The target row is a descriptive sampling diagnostic, not a bias correction or universal significance threshold.','', '| Method | Base | Peaky | Long |','|---|---:|---:|---:|']
 for method in NAMES:
  cells=[index.get((name,0,9,method,1000000)) for name in CONFIGS]
  if not all(cells):continue
  lines.append('| '+LABELS[method]+' | '+' | '.join(f"{r['mean_batch_tv']:.6f} ± {r['batch_sd']:.6f}" for r in cells)+' |')
 lines+=['','All competing algorithms use nine full-sequence equivalents, including initialization. q uses one decode. Exact-target draws use the enumerable target only as evaluation machinery.','', '## Exact reference controls','', '| Policy | Regime | Exact binned TV | Exact full TV | Empirical minus exact binned TV |','|---|---|---:|---:|---:|']
 for name in CONFIGS:
  for method in ['q','mh']:
   r=index.get((name,0,9,method,1000000))
   if r:lines.append(f"| {method} | {name} | {r['exact_binned_tv']:.8f} | {r['exact_full_tv']:.8f} | {r['empirical_minus_exact']:+.8f} |")
 lines+=['','## Scope of conclusions','', 'The pairwise CSV gives pointwise t intervals and conservative seven-comparison Bonferroni intervals for MH against the seven other non-target rows within a fixed configuration/sample size. These quantify Monte Carlo uncertainty in empirical TVs, not unknown method-specific TV bias. Nested sample sizes share draws and are correlated. Policy-instance variability is reported separately. Full-state empirical TV is retained only as a diagnostic, particularly at T=10.','']
 for name in CONFIGS:
  mh=index.get((name,0,9,'mh',1000000))
  if not mh:continue
  vals=[]
  for m in NAMES:
   if m in ['target','mh']:continue
   a=index[name,0,9,m,1000000];delta=a['mean_batch_tv']-mh['mean_batch_tv'];rows=[d for d in diffs if d['config']==name and d['policy_seed']==0 and d['budget']==9 and d['n']==1000000 and {d['method_a'],d['method_b']}=={m,'mh'}];d=rows[0]
   low=d['seven_comparison_bonferroni_lower'] if d['method_a']==m else -d['seven_comparison_bonferroni_upper']
   vals.append((m,delta,low))
  resolved=[m for m,delta,lo in vals if lo>0];lines.append(f"- {name}, seed 0: MH has lower sampled TV with a positive simultaneous difference bound against {', '.join(resolved)}. This is conditional on this instance and sample size.")
 for name in CONFIGS:
  reversals=[r for r in robustness if r['config']==name and r['min_difference']<0]
  lines.append(f"- {name} policy sensitivity: at least one point-estimate reversal against MH occurs for {', '.join(r['method'] for r in reversals) or 'none of the tested methods'}. See per-instance differences and their Monte Carlo intervals before interpreting small reversals.")
 refinement=RESULT/'refinement'
 if len(list(refinement.glob('base-seed5-*-batch*.json')))==16:
  values={m:[] for m in ['mh','same_space_re']}
  for m in values:
   for batch in range(8):
    d=json.loads((refinement/f'base-seed5-{m}-batch{batch}.json').read_text())
    values[m].append(next(r['binned_tv'] for r in d['rows'] if r['n']==1000000))
  delta=np.array(values['mh'])-values['same_space_re'];half=float(t.ppf(.975,7)*delta.std(ddof=1)/np.sqrt(8))
  result=dict(config='base',policy_seed=5,n=1000000,batches=8,mean_mh=float(np.mean(values['mh'])),mean_same_space_re=float(np.mean(values['same_space_re'])),difference_mh_minus_re=float(delta.mean()),ci_lower=float(delta.mean()-half),ci_upper=float(delta.mean()+half),scope='post-hoc diagnostic sample extension; pointwise interval; unchanged parameters; original nested counts verified')
  save_json(RESULT/'refinement-summary.json',result)
  lines+=['', '## Diagnostic extension', '', f"The base-seed-5 apparent same-space-RE advantage at 100,000 samples shrinks at 1,000,000 samples: MH minus RE = {delta.mean():+.7f}, pointwise 95% CI [{delta.mean()-half:+.7f}, {delta.mean()+half:+.7f}]. Thus that ordering is unresolved. This extension was selected after the primary analysis and is not an additional confirmatory claim; no sampler settings changed."]
 (RESULT/'COMPARISON.md').write_text('\n'.join(lines)+'\n')
 # Standalone proposed manuscript replacement, never mutate main.tex.
 tex=[r'\begin{table}[t]',r'\centering',r'\caption{TV on 32 fixed bins of $\log\rho$ at nine full-sequence equivalents, except for the one-decode $q_w$ reference. Every method, including MH, uses eight independent batches of $10^6$ complete algorithm runs. Entries are means of batch TVs; Monte Carlo uncertainty, exact reference values, and sensitivity studies are reported separately. New runs use policy seed 0.}',r'\label{tab:matched}',r'\begin{tabular}{lccc}',r'\toprule',r'Method & Base & Peaky & Long\\',r'\midrule']
 for m in NAMES:
  if m=='target':continue
  cells=[index.get((name,0,9,m,1000000)) for name in CONFIGS]
  if all(cells):tex.append(LABELS[m].replace('q (one decode)',r'$q_w$ (one decode)')+' & '+' & '.join(f"{c['mean_batch_tv']:.4f}" for c in cells)+r'\\')
 tex += [r'\bottomrule',r'\end{tabular}',r'\end{table}', '', 'All table entries use empirical bin frequencies with equal sample counts. Exact propagation is reported separately for the uncorrected and MH laws. Sampling from the exact target supplies a descriptive diagnostic; it is neither subtracted as a universal bias correction nor treated as a significance threshold. The new runs use independent streams for each configuration, policy seed, budget, method, and batch; historical sampling provenance remains unavailable.', '', 'The comparison is restricted to binned total variation, a lower bound on full-distribution total variation. It does not rank the samplers by their regularised objectives. Sensitivity across policy instances and deployment budgets must be considered before generalising the seed-0 ranking. The exact standalone MH convergence study and reward--reference-KL frontier are unchanged.']
 (RESULT/'proposed-matched-comparison.tex').write_text('\n'.join(tex)+'\n')
 fig,axs=plt.subplots(1,3,figsize=(14,4))
 for ax,name in zip(axs,CONFIGS):
  for m in NAMES:
   cells=[index.get((name,0,9,m,n)) for n in [10000,100000,1000000]];cells=[c for c in cells if c]
   if cells:ax.errorbar([c['n'] for c in cells],[c['mean_batch_tv'] for c in cells],yerr=[c['mc_se'] for c in cells],marker='.',label=LABELS[m])
  ax.set(xscale='log',yscale='log',xlabel='Independent responses per batch',ylabel='Mean 32-bin TV',title=name)
 axs[-1].legend(fontsize=6);fig.tight_layout();fig.savefig(RESULT/'sample-size-sensitivity.png',dpi=180);plt.close(fig)
 fig,axs=plt.subplots(1,3,figsize=(14,4))
 for ax,name in zip(axs,CONFIGS):
  for m in NAMES:
   if m in ['q','target']:continue
   cells=[index.get((name,0,b,m,100000)) for b in [9,18,36]];cells=[c for c in cells if c]
   if cells:ax.plot([c['budget'] for c in cells],[c['mean_batch_tv'] for c in cells],'.-',label=LABELS[m])
  ax.set(yscale='log',xlabel='Full-sequence equivalents',ylabel='Mean 32-bin TV (100,000 runs)',title=name,xticks=[9,18,36])
 axs[-1].legend(fontsize=6);fig.tight_layout();fig.savefig(RESULT/'budget-sensitivity.png',dpi=180);plt.close(fig)
 return index,robustness

def estimators():
 rows=[]
 for kind in ['single','population']:
  for file in sorted((EST/kind).glob('*/dataset-*.json')):
   if file.stem.endswith('-oracle'):continue
   oracle=file.with_name(file.stem+'-oracle.json');d=json.loads((oracle if oracle.exists() else file).read_text());rows.extend(d['rows'])
 if not rows:return []
 has_oracle=all('fitting_distortion' in r for r in rows)
 writecsv(RESULT/'estimator-datasets.csv',rows)
 groups=defaultdict(list)
 for r in rows:groups[tuple(r[k] for k in ['kind','config','fit_size','blocks','iteration'])].append(r)
 summary=[]
 for key,cells in sorted(groups.items()):
  kind,name,fit,m,n=key;err=np.array([c['estimate']-c['truth'] for c in cells]);count=len(err);se=float(err.std(ddof=1)/np.sqrt(count));bias=float(err.mean());coverage=np.mean([c['covered'] for c in cells]);lo,hi=wilson(coverage,count)
  bdecision='pass' if abs(bias)+1.96*se<=.005 else ('fail' if abs(bias)-1.96*se>.005 else 'unresolved')
  cdecision='pass' if lo>=.90 else ('fail' if hi<.90 else 'unresolved')
  half=float(np.mean([(c['upper']-c['lower'])/2 for c in cells]))
  record=dict(kind=kind,config=name,fit_size=fit,blocks=m,iteration=n,datasets=count,bias=bias,bias_mc_se=se,rmse=float(np.sqrt(np.mean(err**2))),coverage=float(coverage),coverage_wilson_lower=lo,coverage_wilson_upper=hi,mean_half_width=half,bias_decision=bdecision,coverage_decision='algebraic_control' if n==0 else cdecision,precision_decision='pass' if half<=.025 else 'unresolved',outside_fit_range=float(np.mean([c['outside_fit_range'] for c in cells])))
  if has_oracle:
   distortion=np.array([c['fitting_distortion'] for c in cells]);oracle_err=np.array([c['oracle_sampling_error'] for c in cells]);ds=float(distortion.std(ddof=1)/np.sqrt(count));dm=float(distortion.mean())
   record.update(fitting_bias=dm,fitting_bias_mc_se=ds,oracle_sampling_bias=float(oracle_err.mean()),oracle_sampling_rmse=float(np.sqrt(np.mean(oracle_err**2))),fitting_bias_decision='pass' if abs(dm)+1.96*ds<=.005 else ('fail' if abs(dm)-1.96*ds>.005 else 'unresolved'))
  summary.append(record)
 writecsv(RESULT/'estimator-summary.csv',summary);save_json(RESULT/'estimator-summary.json',summary)
 lines=['# Scalar-estimator validation','', 'These are synthetic enumerable-policy results, separate from the LLM experiment. Ground truth comes from full-state sorted MH propagation, with direct reward-minus-reference-KL and scalar-density checks. Published convergence artifacts are unchanged.','', 'Design: 100 independent datasets per regime and uncertainty setting; four replication strata; independent fitting and fresh one-use proposal blocks. Population intervals resample 16 prompts drawn with replacement from a fixed finite uniform population of 16 prespecified policies. Single-instance intervals hold policy seed 100 fixed. Fitting sizes are 256, 512, 1024, 2048 at 32 blocks, with 256/2048 also evaluated at 128 blocks. Nested fitting and block counts are correlated.','', 'Criteria were recorded before outcomes in DESIGN.md: 0.005-nat fitting-bias tolerance relative to 0.05-nat improvement, 0.025-nat desired half-width, and coverage validation using Wilson bounds against a 0.90 minimum. Coverage and precision are pointwise. Only 100 bootstrap draws per dataset were used, so tail quantiles remain preliminary.','', '## Iteration 8, fit 2048, 128 evaluation blocks','', '| Scope | Regime | Bias | Fitting bias | RMSE | Coverage [Wilson 95%] | Mean half-width | Bias / coverage / precision |','|---|---|---:|---:|---:|---|---:|---|']
 for r in summary:
  if (r['iteration'],r['fit_size'],r['blocks'])!=(8,2048,128):continue
  fitbias=f"{r['fitting_bias']:+.5f}" if has_oracle else 'pending oracle decomposition'
  lines.append(f"| {r['kind']} | {r['config']} | {r['bias']:+.5f} | {fitbias} | {r['rmse']:.5f} | {r['coverage']:.2f} [{r['coverage_wilson_lower']:.2f}, {r['coverage_wilson_upper']:.2f}] | {r['mean_half_width']:.5f} | {r.get('fitting_bias_decision',r['bias_decision'])} / {r['coverage_decision']} / {r['precision_decision']} |")
 lines+=['','The oracle decomposition evaluates exact log(mu_n/q) on the same retained chain states. Fitted minus oracle paired estimates isolate fitting distortion; oracle minus ground truth measures evaluation/prompt sampling error. Their sum equals the total estimator error. This avoids attributing all repeated-dataset error to fitting bias.','', '## Decisions','']
 for kind in ['single','population']:
  vals=[r for r in summary if r['kind']==kind and r['iteration']>0]
  for name in CONFIGS:
   group=[r for r in vals if r['config']==name]
   if not group:continue
   lines.append(f"- {kind}, {name}: coverage decisions {dict(Counter(r['coverage_decision'] for r in group))}; fitting-bias decisions {dict(Counter(r.get('fitting_bias_decision',r['bias_decision']) for r in group))}. All 30 nonzero-iteration/design cells are retained, including failures and unresolved cases.")
 lines+=['','These checks do not establish an LLM objective claim. An unresolved Wilson bound is not evidence of correct or incorrect coverage. Finite-population prompt coverage does not establish performance over arbitrary policies or real prompts. Increasing fitting samples addresses fitting error; more evaluation blocks or sampled prompts addresses a different source of uncertainty. The CSVs retain all iterations through 16, raw objective increments, and method-specific diagnostics.']
 (RESULT/'ESTIMATOR-VALIDATION.md').write_text('\n'.join(lines)+'\n')
 for kind in ['single','population']:
  fig,axs=plt.subplots(2,3,figsize=(13,7))
  for col,name in enumerate(CONFIGS):
   for fit,m in CELLS:
    vals=sorted([r for r in summary if (r['kind'],r['config'],r['fit_size'],r['blocks'])==(kind,name,fit,m)],key=lambda r:r['iteration'])
    if not vals:continue
    ns=[r['iteration'] for r in vals];label=f'fit {fit}, blocks {m}'
    axs[0,col].plot(ns,[r['bias'] for r in vals],'.-',label=label);axs[1,col].plot(ns,[r['coverage'] for r in vals],'.-',label=label)
   axs[0,col].axhline(.005,color='grey',ls=':');axs[0,col].axhline(-.005,color='grey',ls=':');axs[0,col].set(title=f'{kind}: {name}',ylabel='Bias (nats)',xlabel='MH iterations')
   axs[1,col].axhline(.95,color='black',ls='--');axs[1,col].axhline(.90,color='grey',ls=':');axs[1,col].set(ylabel='Pointwise coverage',xlabel='MH iterations',ylim=(0,1.03))
  axs[0,-1].legend(fontsize=6);fig.tight_layout();fig.savefig(RESULT/f'estimator-{kind}-bias-coverage.png',dpi=180);plt.close(fig)
 return summary

def main():
 index,robustness=comparisons();summary=estimators()
 protected=json.loads((RESULT/'protected-artifacts.json').read_text());checks={p:hashlib.sha256(Path(p).read_bytes()).hexdigest()==sha for p,sha in protected.items()};assert all(checks.values());save_json(RESULT/'preservation-check.json',checks)
if __name__=='__main__':main()
