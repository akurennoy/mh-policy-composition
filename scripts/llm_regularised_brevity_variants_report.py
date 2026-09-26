"""Compare cap-1024-trained accuracy and three brevity policies on matched data."""
import csv
import json
import os
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from harness.gsm_rewards import rewards
RUN=ROOT/'runs/llm-regularised';OUT=ROOT/'results/llm-regularised-brevity-variants1024'
POLICIES={
    'accuracy':('binary1024-validation-correct','binary1024-correct-beta0.1-r16'),
    'binary256':('binary1024-validation-short256','binary1024-short256-beta0.1-r16'),
    'binary128':('brevity1024-validation-short128','brevity1024-short128-beta0.1-r16'),
    'continuous':('brevity1024-validation-short','brevity1024-short-beta0.1-r16'),
}
METRICS=['accuracy','mean_tokens','below128','below256','cap_rate','invalid_rate','empty_rate','correct_below128','correct_below256']


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    expected=[(json.loads(s)['prompt_id'],i) for s in (ROOT/'data/llm-regularised/validation.jsonl').read_text().splitlines()[:128] for i in range(4)]
    arrays={};rows=[];training={}
    for policy,(folder,adapter) in POLICIES.items():
        manifest=json.loads((RUN/folder/'manifest-00.json').read_text())
        assert manifest['status']=='complete' and manifest['arguments']['cap']==1024
        samples=[json.loads(s) for s in (RUN/folder/'shard-00.jsonl').read_text().splitlines()]
        assert [(r['prompt_id'],r['sample']) for r in samples]==expected
        values=[]
        for r in samples:
            m=rewards(r['text'],r['gold'],r['token_ids'],1024,r['termination'])
            assert all(m[k]==v for k,v in r['metrics'].items())
            length=len(r['token_ids']);c=m['correct']
            values.append([c,length,length<128,length<256,m['cap_terminated'],m['invalid'],m['empty'],c and length<128,c and length<256])
        a=np.array(values,dtype=float).reshape(128,4,len(METRICS)).mean(1);arrays[policy]=a
        rows.append(dict(policy=policy,**dict(zip(METRICS,a.mean(0).tolist())),responses=512,
            cap_count=sum(r['termination']=='cap' for r in samples)))
        directory=RUN/'training'/adapter
        completed=json.loads((directory/'complete.json').read_text())
        logs=[json.loads(s) for s in (directory/'metrics.jsonl').read_text().splitlines()]
        assert completed['status']=='complete'
        assert [r['step'] for r in logs]==list(range(1,completed['steps']+1))
        assert all(np.isfinite(r['loss']) for r in logs)
        training[policy]=dict(counts=completed['counts'],microbatches=completed['steps'],
            optimizer_updates=(completed['steps']+7)//8,elapsed_seconds=completed['elapsed_seconds'],
            peak_memory_gb=completed['peak_memory_gb'],adapter=str(directory/'adapter'))
    draws=np.random.default_rng(20260917).integers(128,size=(2000,128))
    contrasts=[]
    for policy,baseline in [('binary256','accuracy'),('binary128','accuracy'),('continuous','accuracy'),
                             ('binary128','binary256'),('continuous','binary256'),('continuous','binary128')]:
        delta=arrays[policy]-arrays[baseline]
        low,high=np.quantile(delta[draws].mean(1),[.025,.975],axis=0)
        entry=dict(policy=policy,baseline=baseline)
        for i,key in enumerate(METRICS):
            entry[key+'_delta']=float(delta[:,i].mean());entry[key+'_ci']=[float(low[i]),float(high[i])]
        entry['accuracy_length_tradeoff_supported']=bool(high[0]<0 and high[1]<0)
        contrasts.append(entry)
    result=dict(metrics=rows,contrasts=contrasts,training=training,
        design='Same fresh cap1024 reference candidate pool, 4000 prompts x4 candidates; same base, seed, beta0.1, rank16, lr5e-6, one epoch, batch4 accumulation8, at most10000 pairs. Validation128 prompts x4 responses; temperature1 top-p.95 top-k64 BF16 cap1024.',
        limitations=['Exploratory pointwise paired prompt bootstrap intervals (2000 draws); three reward variants compared.',
            'Different tie rates yield different numbers of pairs and optimizer updates; observed differences do not isolate reward shape at matched training compute.',
            'DPO uses reward ordering only. Continuous -L/1024 means shorter responses are preferred; numeric magnitudes are discarded.',
            'Binary128 has only75 informative pairs in this pool; lack of effect would not establish lack of an attainable trade-off.'],
        official_test_accessed=False)
    (OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    with (OUT/'metrics.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    lines=['# Brevity reward variants at generation cap 1024','',
        'All four policies were trained from the same base using the same cap-1024 candidate pool. The accuracy and binary-256 runs are reused; binary-128 and continuous brevity are newly trained. Each evaluation has 512 responses on the same 128 held-out problems.','',
        '| Policy | Accuracy | Mean tokens | <128 | <256 | Cap hits |',
        '|---|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['policy']} | {r['accuracy']:.2%} | {r['mean_tokens']:.1f} | {r['below128']:.2%} | {r['below256']:.2%} | {r['cap_count']}/512 ({r['cap_rate']:.2%}) |")
    lines+=['','## Paired differences from accuracy specialist','',
        'Intervals below are 95% pointwise paired prompt bootstrap intervals; negative token differences mean shorter responses.','']
    for r in contrasts[:3]:
        lines.append(f"- {r['policy']}: accuracy {100*r['accuracy_delta']:+.2f} percentage points [{100*r['accuracy_ci'][0]:+.2f}, {100*r['accuracy_ci'][1]:+.2f}]; mean tokens {r['mean_tokens_delta']:+.1f} [{r['mean_tokens_ci'][0]:+.1f}, {r['mean_tokens_ci'][1]:+.1f}].")
    lines+=['','## Training signal and interpretation','',
        '| Policy | Usable prompts | Informative pairs | Selected pairs | Optimizer updates |',
        '|---|---:|---:|---:|---:|']
    for name,t in training.items():
        c=t['counts'];lines.append(f"| {name} | {c['usable_prompts']} | {c['informative_pairs']} | {c['selected_pairs']} | {t['optimizer_updates']} |")
    lines+=['',*result['limitations'],'',
        'See summary.json for all pairwise contrasts, invalid/empty rates, and joint correctness/brevity. All saved rewards and prompt/sample IDs were verified. Both new adapters and optimizer/RNG checkpoints are preserved. No official-test data was used.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    os.environ.setdefault('MPLCONFIGDIR','/tmp/regularised-mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for name,a in arrays.items():
        mean=a.mean(0);low,high=np.quantile(a[draws].mean(1),[.025,.975],axis=0)
        for ax,index,scale in [(axes[0],1,1),(axes[1],2,100)]:
            point=ax.plot(scale*mean[index],100*mean[0],'o',label=name)[0];color=point.get_color()
            ax.plot(scale*np.array([low[index],high[index]]),[100*mean[0]]*2,color=color,alpha=.5)
            ax.plot([scale*mean[index]]*2,100*np.array([low[0],high[0]]),color=color,alpha=.5)
    axes[0].set(xlabel='Mean generated tokens',ylabel='Accuracy (%)')
    axes[1].set(xlabel='Responses below 128 tokens (%)',ylabel='Accuracy (%)')
    for ax in axes:ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.suptitle('Brevity reward comparison — cap 1024');fig.tight_layout()
    fig.savefig(OUT/'tradeoff.png',dpi=180);fig.savefig(OUT/'tradeoff.pdf');plt.close(fig)
    print('\n'.join(lines))


if __name__=='__main__':main()
