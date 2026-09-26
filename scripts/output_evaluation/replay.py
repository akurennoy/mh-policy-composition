"""Audited CPU-only output replay on complete fresh certificate pools."""
import argparse
import collections
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from harness.gsm_rewards import parse_answer, rewards
from harness.regularised_objective import fresh_chain
from scripts.certificates.common import atomic, sha
BUDGETS = [1, 2, 3, 5, 9, 17]
METHODS = ['q', 'mh', 'sir', 'vote']
METRICS = ['accuracy', 'length', 'selected_log_rho', 'invalid', 'empty', 'cap_terminated', 'generated_tokens']


def seed(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(map(str, parts)).encode()).digest()[:8], 'little')


def sir_weights(log_rho):
    x = np.asarray(log_rho, dtype=float)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError('Invalid SIR pool')
    w = np.exp(x-x.max())
    return w/w.sum()


def vote_index(texts):
    answers = [parse_answer(t) for t in texts]
    counts = collections.Counter(a for a in answers if a is not None)
    if not counts:
        return 0
    maximum = max(counts.values())
    return next(i for i, a in enumerate(answers) if a is not None and counts[a] == maximum)


def replay_group(rows, gold, cap, key):
    if [r['proposal'] for r in rows] != list(range(17)):
        raise ValueError('Incomplete/duplicate proposal group')
    rho = np.array([r['log_rho'] for r in rows])
    uniforms = np.array([r['acceptance_uniform'] for r in rows[1:]])
    states, _ = fresh_chain(rho[None, :], uniforms[None, :])
    values = []
    for r in rows:
        m = rewards(r['text'], gold, r['token_ids'], cap, r['termination'])
        if m != r['metrics']:
            raise ValueError('Saved GSM8K metrics differ from frozen parser')
        values.append([m['correct'], m['length'], r['log_rho'], m['invalid'], m['empty'], m['cap_terminated']])
    values = np.asarray(values, dtype=float)
    output = np.zeros((len(BUDGETS), len(METHODS), len(METRICS)))
    indices = np.zeros((len(BUDGETS), 3), dtype=np.uint8)  # MH, sampled SIR, vote
    diagnostics = np.zeros((len(BUDGETS), 2))
    for b, budget in enumerate(BUDGETS):
        weights = sir_weights(rho[:budget])
        sampled = int(np.random.default_rng(seed('sir-output-20260922', key, budget)).choice(budget, p=weights))
        mh = int(states[0, budget-1])
        vote = vote_index([r['text'] for r in rows[:budget]])
        indices[b] = [mh, sampled, vote]
        output[b, 0, :6] = values[0]
        output[b, 1, :6] = values[mh]
        output[b, 2, :6] = weights @ values[:budget]
        output[b, 3, :6] = values[vote]
        output[b, :, 6] = values[:budget, 1].sum()
        output[b, 0, 6] = values[0, 1]
        diagnostics[b] = [1/np.sum(weights**2), weights.max()]
    return output, indices, diagnostics


def extract(config, output):
    c = json.loads((ROOT/config).read_text())
    if c['task'] != 'gsm8k' or c['n_max'] != 16:
        raise ValueError('This extraction entry point requires the frozen GSM8K cohort')
    prompts = [json.loads(s) for s in (ROOT/c['prompts']).read_text().splitlines()]
    if len(prompts) != c['prompt_count'] or len({p['prompt_id'] for p in prompts}) != len(prompts):
        raise ValueError('Prompt cohort incomplete/duplicated')
    audit_path = ROOT/'results/certificates/gsm8k/record-audit.json'
    audit_rows = json.loads(audit_path.read_text())
    audit = {r['path']:r['sha256'] for r in audit_rows}
    if len(audit) != len(audit_rows):
        raise ValueError('Duplicate audit paths')
    count_groups = c['replications']*c['groups_per_replication']
    shape = (len(c['weights']),len(prompts),count_groups,len(BUDGETS))
    group = np.zeros((*shape,len(METHODS),len(METRICS)))
    selected = np.zeros((*shape,3),dtype=np.uint8)
    diagnostics = np.zeros((*shape,2))
    checked = set(); seeds = set(); start = time.monotonic()
    expected = [(r,b,n) for r in range(c['replications']) for b in range(c['groups_per_replication']) for n in range(17)]
    for wi,w in enumerate(c['weights']):
        folder = ROOT/'runs/certificates/gsm8k'/f'w{w:g}'
        manifests = [json.loads(p.read_text()) for p in folder.glob('manifest-shard*.json')]
        if not manifests or len(manifests) != manifests[0]['shards'] or {m['shard'] for m in manifests} != set(range(manifests[0]['shards'])):
            raise ValueError('Incomplete shard manifests')
        namespace = manifests[0]['namespace']
        if any(m['config']!=c or m['weight']!=w or m['namespace']!=namespace or m['sha256'][c['prompts']]!=sha(ROOT/c['prompts']) for m in manifests):
            raise ValueError('Frozen cohort/config mismatch')
        for pi,prompt in enumerate(prompts):
            rows = []
            for path in sorted((folder/prompt['prompt_id']).glob('batch-*.json')):
                rel = str(path.relative_to(ROOT))
                if rel not in audit or sha(path)!=audit[rel]:
                    raise ValueError('Missing/corrupt raw artifact: '+rel)
                checked.add(rel); rows += json.loads(path.read_text())
            rows.sort(key=lambda r:(r['replication'],r['block'],r['proposal']))
            if [(r['replication'],r['block'],r['proposal']) for r in rows] != expected:
                raise ValueError('Incomplete/duplicate prompt pool: '+prompt['prompt_id'])
            for row in rows:
                key = f"{namespace}:{w}:{prompt['prompt_id']}:{row['replication']}:{row['block']}"
                rid = f"{key}:{row['proposal']}"
                if row['prompt_id']!=prompt['prompt_id'] or row['rollout_id']!=rid or row['seed']!=seed(c['seed'],rid) or row['seed'] in seeds:
                    raise ValueError('Record identity/seed mismatch')
                if row['proposal']:
                    expected_u = np.random.default_rng(seed('accept',key)).random(c['n_max'])[row['proposal']-1]
                    if row['acceptance_uniform'] != expected_u: raise ValueError('Acceptance RNG mismatch')
                elif row['acceptance_uniform'] is not None: raise ValueError('Initialization has an acceptance uniform')
                seeds.add(row['seed'])
                if not np.isfinite([row['log_rho'],row['log_q'],*row['log_pi']]).all() or abs(np.dot([w,1-w],row['log_pi'])-row['log_q']-row['log_rho'])>1e-8:
                    raise ValueError('Probability audit failed')
            for gi in range(count_groups):
                r = rows[gi*17:(gi+1)*17]
                group[wi,pi,gi],selected[wi,pi,gi],diagnostics[wi,pi,gi] = replay_group(r,prompt['answer'],c['cap'],r[0]['rollout_id'])
            if pi%100==0:
                print(json.dumps(dict(weight=w,prompts_done=pi+1,seconds=time.monotonic()-start)),flush=True)
        atomic(output/'progress.json',dict(stage='extraction',weights_done=wi+1,checked_files=len(checked)))
    if checked != set(audit):
        raise ValueError('Audit inventory and complete cohort differ')
    np.savez_compressed(output/'replay-cache.npz', group_metrics=group, per_prompt=group.mean(axis=2),
                        selected_indices=selected, diagnostics=diagnostics,
                        prompt_ids=np.array([p['prompt_id'] for p in prompts]), weights=np.array(c['weights']),
                        budgets=np.array(BUDGETS), methods=np.array(METHODS), metrics=np.array(METRICS))
    source_files = ['scripts/output_evaluation/replay.py','harness/gsm_rewards.py','harness/regularised_objective.py']
    atomic(output/'provenance.json',dict(config=config,config_sha256=sha(ROOT/config),
        audit_path=str(audit_path.relative_to(ROOT)),audit_sha256=sha(audit_path),
        prompt_sha256=sha(ROOT/c['prompts']),source_sha256={p:sha(ROOT/p) for p in source_files},
        cache_sha256=sha(output/'replay-cache.npz'),checked_files=len(checked),checked_responses=len(seeds),
        raw_access='All inventoried bytes verified locally; external download access remains unverified',
        selection_seed='SHA256(sir-output-20260922|rollout_id_of_proposal_zero|M), first 8 bytes little endian',
        seconds=time.monotonic()-start,command=sys.argv))


def bootstrap_means(per_prompt, count, rng_seed=20260922):
    # Prompt index is axis zero; one bootstrap draw is shared across every endpoint.
    n = len(per_prompt)
    flat = per_prompt.reshape(n,-1)
    out = np.empty((count,flat.shape[1]))
    rng = np.random.default_rng(rng_seed)
    for start in range(0,count,100):
        k = min(100,count-start)
        ids = rng.integers(n,size=(k,n))
        counts = np.zeros((k,n))
        for i in range(k): counts[i] = np.bincount(ids[i],minlength=n)
        out[start:start+k] = (counts/n) @ flat
    return out.reshape((count,*per_prompt.shape[1:]))


def write_csv(path,rows):
    with path.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def summarize(output, bootstrap):
    provenance = json.loads((output/'provenance.json').read_text())
    if sha(output/'replay-cache.npz') != provenance['cache_sha256']:
        raise ValueError('Analysis cache checksum mismatch')
    with np.load(output/'replay-cache.npz',allow_pickle=False) as cache:
        data = cache['per_prompt'];weights = cache['weights'];diagnostics=cache['diagnostics']
    boot = bootstrap_means(data.transpose(1,0,2,3,4),bootstrap)
    means = data.mean(axis=1);lo,hi=np.quantile(boot,[.025,.975],axis=0)
    rows=[]
    for wi,w in enumerate(weights):
        for bi,b in enumerate(BUDGETS):
            for mi,m in enumerate(METHODS):
                if m=='q' and b!=1:continue
                row=dict(weight=float(w),M=b,method=m)
                for j,key in enumerate(METRICS):
                    row.update({key:float(means[wi,bi,mi,j]),key+'_lo':float(lo[wi,bi,mi,j]),key+'_hi':float(hi[wi,bi,mi,j])})
                rows.append(row)
    contrasts=[]
    for wi,w in enumerate(weights):
        for bi,b in enumerate(BUDGETS):
            for a,z in [('mh','sir'),('mh','q'),('sir','q'),('vote','q')]:
                ai,zi=METHODS.index(a),METHODS.index(z)
                delta=boot[:,wi,bi,ai]-boot[:,wi,bi,zi]
                low,high=np.quantile(delta,[.025,.975],axis=0)
                row=dict(weight=float(w),M=b,contrast=a+'-minus-'+z)
                for j,key in enumerate(METRICS):
                    row.update({key:float(means[wi,bi,ai,j]-means[wi,bi,zi,j]),key+'_lo':float(low[j]),key+'_hi':float(high[j])})
                contrasts.append(row)
    concentration=[]
    for wi,w in enumerate(weights):
        for bi,b in enumerate(BUDGETS):
            d=diagnostics[wi,:,:,bi,:]
            concentration.append(dict(weight=float(w),M=b,mean_ess=float(d[:,:,0].mean()),mean_max_weight=float(d[:,:,1].mean())))
    write_csv(output/'task-metrics.csv',rows);write_csv(output/'paired-differences.csv',contrasts)
    write_csv(output/'pool-concentration.csv',concentration)
    atomic(output/'summary.json',dict(task='gsm8k',complete=True,prompts=data.shape[1],groups_per_prompt=8,
        bootstrap=dict(draws=bootstrap,seed=20260922,unit='whole prompt retaining all groups',interval='paired pointwise 95% percentile; descriptive, separate from certificate bounds'),
        sir='exact conditional expected metrics; sampled indices also archived',rows=rows,contrasts=contrasts,concentration=concentration))
    plot(output,rows)
    lines=['# GSM8K output-level replay','',f"Complete replay: {provenance['checked_responses']:,} responses, {data.shape[1]:,} prompts, {provenance['checked_files']:,} checksum-verified files.",'',
           'SIR metrics integrate selection probabilities exactly. MH uses saved fresh-proposal uniforms. Voting uses parsed answers, with deterministic ties and all-invalid fallback. All response costs include discarded proposals. Intervals resample whole prompts and are descriptive pointwise intervals, not certificate bounds.','',
           '| w | Method | M | Accuracy | Selected tokens | Generated tokens |','|---|---|---:|---:|---:|---:|']
    for r in rows:
        if r['M'] in [1,3,9,17]:lines.append(f"| {r['weight']} | {r['method']} | {r['M']} | {r['accuracy']:.4f} | {r['length']:.1f} | {r['generated_tokens']:.1f} |")
    lines += ['','Full budget and paired-interval tables: task-metrics.csv and paired-differences.csv.',
              'Selected log rho is not KL or consensus-objective improvement. No improved-frontier claim is made; only three fixed local decoder weights were tested.',
              'Local raw artifacts were verified. External raw artifact publication/retrieval is not yet verified.']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    atomic(output/'analysis-provenance.json',dict(source_sha256=sha(Path(__file__)),cache_sha256=sha(output/'replay-cache.npz'),
        numpy_version=np.__version__,bootstrap_count=bootstrap,command=sys.argv))
    atomic(output/'progress.json',dict(stage='complete',updated_unix=time.time()))


def plot(output,rows):
    os.environ.setdefault('MPLCONFIGDIR','/tmp/output-evaluation-mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors={'q':'black','mh':'#0072B2','sir':'#D55E00','vote':'#009E73'}
    for name,xmetric,xlabel in [('accuracy-length','length','Selected response tokens'),('accuracy-token-cost','generated_tokens','Total generated response tokens')]:
        fig,axes=plt.subplots(1,3,figsize=(11,3.6),layout='constrained',sharey=True)
        for ax,w in zip(axes,[.25,.5,.75]):
            for method in METHODS:
                rr=[r for r in rows if r['weight']==w and r['method']==method]
                ax.plot([r[xmetric] for r in rr],[r['accuracy'] for r in rr],marker='o',markersize=3,label={'q':'local q','mh':'MH','sir':'SIR','vote':'majority vote'}[method],color=colors[method],zorder=5 if method=='q' else 2)
                if method in ['mh','vote']:
                    for r in rr:
                        if r['M'] in [3,9,17]:ax.annotate(str(r['M']),(r[xmetric],r['accuracy']),xytext=(2,-9 if method=='mh' else 4),textcoords='offset points',fontsize=7,color=colors[method])
            ax.set(title=f'w₁={w:g}',xlabel=xlabel);ax.grid(alpha=.2)
        axes[0].set_ylabel('Answer accuracy');axes[-1].legend(fontsize=8)
        for ext in ['pdf','svg','png']:fig.savefig(output/f'{name}.{ext}',dpi=200)
        plt.close(fig)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiments/certificates/gsm8k.json')
    ap.add_argument('--out',type=Path,default=ROOT/'results/output-evaluation/gsm8k')
    ap.add_argument('--aggregate-only',action='store_true');ap.add_argument('--bootstrap',type=int,default=10000)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if not a.aggregate_only:extract(a.config,a.out)
    summarize(a.out,a.bootstrap)
if __name__=='__main__':main()
