"""Audit complete cohorts; produce one three-weight certificate figure and acceptance."""
import argparse,csv,json,os,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.certificates.common import atomic,sha,curve
from harness.regularised_objective import fresh_chain

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);a=ap.parse_args()
    c=json.loads((ROOT/a.config).read_text());out=ROOT/'results/certificates'/c['task'];out.mkdir(parents=True,exist_ok=True)
    prompts=[json.loads(s) for s in (ROOT/c['prompts']).read_text().splitlines()]
    if len(prompts)!=c['prompt_count']:raise ValueError('Incomplete prompt cohort')
    result=[];audit=[];seen=set();uniforms_count=c['replications']*c['groups_per_replication']
    expected=[(r,b,n) for r in range(c['replications']) for b in range(c['groups_per_replication']) for n in range(c['n_max']+1)]
    for w in c['weights']:
        folder=ROOT/'runs/certificates'/c['task']/f'w{w:g}'
        manifests=[json.loads(p.read_text()) for p in sorted(folder.glob('manifest-shard*.json'))]
        if not manifests or len(manifests)!=manifests[0]['shards']:raise ValueError('Incomplete shard manifests')
        for m in manifests:
            if m['config']!=c or m['weight']!=w:raise ValueError('Configuration mismatch')
            if m['namespace']!=manifests[0]['namespace']:raise ValueError('Shard namespace mismatch')
            for path,h in m['sha256'].items():
                if sha(ROOT/path)!=h:raise ValueError(f'Source or input changed: {path}')
        pools=[];accept=[];raw_counts=[]
        for p in prompts:
            files=sorted((folder/p['prompt_id']).glob('batch-*.json'));rows=[]
            for f in files:
                rows.extend(json.loads(f.read_text()));audit.append(dict(path=str(f.relative_to(ROOT)),sha256=sha(f)))
            rows.sort(key=lambda r:(r['replication'],r['block'],r['proposal']))
            if [(r['replication'],r['block'],r['proposal']) for r in rows]!=expected:raise ValueError('Incomplete/duplicate evaluation '+p['prompt_id'])
            for r in rows:
                if r['seed'] in seen:raise ValueError('Duplicate seed')
                seen.add(r['seed'])
                if r['prompt_id']!=p['prompt_id'] or not r['rollout_id'].startswith(manifests[0]['namespace']+':'):raise ValueError('Identity mismatch')
                if abs(np.dot([w,1-w],r['log_pi'])-r['log_q']-r['log_rho'])>1e-8:raise ValueError('Probability identity')
                if not 0<len(r['token_ids'])<=c['cap']:raise ValueError('Token cap violation')
            u=np.array([r['log_rho'] for r in rows]).reshape(uniforms_count,c['n_max']+1)
            z=np.array([r['acceptance_uniform'] for r in rows if r['proposal']]).reshape(uniforms_count,c['n_max'])
            _,accepted=fresh_chain(u,z);pools.append(u);accept.append(accepted.mean(0));raw_counts.append(accepted.sum(0))
        cert=curve(np.array(pools),c['certificate_cap'],c['alpha'],c['family_comparisons'])
        per=np.array(accept);rate=per.mean(0);cumulative=np.cumsum(rate)/np.arange(1,c['n_max']+1)
        accepted=np.sum(raw_counts,axis=0);attempts=len(prompts)*uniforms_count
        acceptance=dict(per_step=rate.tolist(),cumulative=cumulative.tolist(),accepted_per_step=accepted.tolist(),
            attempted_per_step=[attempts]*c['n_max'],per_prompt=per.tolist(),
            definition='Chronological MH, saved uniforms, initialization excluded; equal prompt weights')
        result.append(dict(weight=w,certificate=cert,acceptance=acceptance))
        atomic(out/f'w{w:g}.json',result[-1])
    atomic(out/'summary.json',dict(complete=True,config=c,results=result,objective_estimates_included=False))
    atomic(out/'record-audit.json',audit)
    atomic(out/'analysis-provenance.json',dict(command=sys.argv,source_sha256={p:sha(ROOT/p) for p in
        ['scripts/certificates/analyse.py','scripts/certificates/common.py','harness/objective_certificate.py','harness/regularised_objective.py']}))
    with (out/'certificate.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=['weight','n','mean','clipped_mean','clipped_fraction','lower']);writer.writeheader()
        for r in result:
            for row in r['certificate']['rows']:writer.writerow(dict(weight=r['weight'],**row))
    os.environ.setdefault('MPLCONFIGDIR','/tmp/regularised-mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4.6),layout='constrained')
    for r,color in zip(result,['#0072B2','#D55E00','#009E73']):
        rows=r['certificate']['rows'];n=[x['n'] for x in rows]
        ax.plot(n,[x['mean'] for x in rows],color=color,label=f"w₁={r['weight']:g}: certificate mean")
        ax.plot(n,[x['lower'] for x in rows],'--',color=color,label=f"w₁={r['weight']:g}: simultaneous lower bound")
    ax.set(xlabel='MH transitions n (M=n+1 candidates)',ylabel='Certified objective improvement over q\n(normalized nats)',
           title=f"{c['task']}: {len(prompts):,} fixed held-out prompts")
    ax.legend(fontsize=8);ax.grid(alpha=.15)
    for ext in ['pdf','svg','png']:fig.savefig(out/f'certificate-weights.{ext}',dpi=250)
    plt.close(fig)
    lines=[f"# {c['task']} certificate-only evaluation",'',
        'Solid curves estimate the rollout certificate, not the full objective. Dashed curves are joint 95% lower bounds across all three tasks, weights and budgets, conditional on fixed prompts/checkpoints. The certificate applies to MH and SIR, not their difference.','',
        '| w1 | Certificate mean, n=8 | Lower bound, n=8 | Acceptance through 8 | Through 16 |',
        '|---|---:|---:|---:|---:|']
    for r in result:
        row=r['certificate']['rows'][8];ac=r['acceptance']['cumulative']
        lines.append(f"| {r['weight']} | {row['mean']:.4f} | {row['lower']:.4f} | {ac[7]:.2%} | {ac[15]:.2%} |")
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
