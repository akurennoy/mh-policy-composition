"""Larger exploratory validation of the selected continuous/accuracy pair."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import hashlib
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from harness.gsm_rewards import rewards
RUN=ROOT/'runs/llm-regularised';OUT=ROOT/'results/llm-regularised-selected-validation1024'
SETTINGS={
    'accuracy':('binary1024-validation-correct','binary1024-correct-beta0.1-r16'),
    'continuous':('brevity1024-validation-short','brevity1024-short-beta0.1-r16'),
}
METRICS=['accuracy','mean_tokens','below128','below256','cap_rate','invalid_rate','empty_rate']


def analyse():
    expected=[(json.loads(s)['prompt_id'],i) for s in (ROOT/'data/llm-regularised/validation.jsonl').read_text().splitlines() for i in range(4)]
    assert len(expected)==4000
    arrays={};rows=[]
    for policy in SETTINGS:
        folder=RUN/f'selected1024-validation-{policy}'
        manifest=json.loads((folder/'manifest-00.json').read_text())
        assert manifest['status']=='complete' and manifest['arguments']['cap']==1024
        raw=(folder/'shard-00.jsonl').read_bytes()
        prefill=json.loads((folder/'prefill.json').read_text())
        assert hashlib.sha256(b''.join(raw.splitlines(keepends=True)[:512])).hexdigest()==prefill['sha256']
        samples=[json.loads(s) for s in raw.splitlines()]
        assert [(r['prompt_id'],r['sample']) for r in samples]==expected
        values=[]
        for r in samples:
            m=rewards(r['text'],r['gold'],r['token_ids'],1024,r['termination'])
            assert all(m[k]==v for k,v in r['metrics'].items())
            length=len(r['token_ids'])
            values.append([m['correct'],length,length<128,length<256,m['cap_terminated'],m['invalid'],m['empty']])
        a=np.array(values,dtype=float).reshape(1000,4,len(METRICS)).mean(1);arrays[policy]=a
        rows.append(dict(policy=policy,**dict(zip(METRICS,a.mean(0).tolist())),responses=4000,
            cap_count=sum(r['termination']=='cap' for r in samples)))
    rng=np.random.default_rng(20260917)
    contrasts=[]
    # Expanded sample is exploratory. Report the newly added prompts separately
    # to expose dependence on the initial sample that motivated the extension.
    for label,start in [('all1000',0),('additional872',128)]:
        delta=(arrays['continuous']-arrays['accuracy'])[start:]
        draws=rng.integers(len(delta),size=(2000,len(delta)))
        low,high=np.quantile(delta[draws].mean(1),[.025,.975],axis=0)
        entry=dict(policy='continuous',baseline='accuracy',subset=label,prompts=len(delta))
        for i,key in enumerate(METRICS):
            entry[key+'_delta']=float(delta[:,i].mean());entry[key+'_ci']=[float(low[i]),float(high[i])]
        entry['accuracy_length_tradeoff_supported']=bool(high[0]<0 and high[1]<0)
        contrasts.append(entry)
    summary=dict(metrics=rows,contrasts=contrasts,official_test_accessed=False,
        design='Fixed extension from128 to all1000 held-out validation prompts, 4 responses each, cap1024. First512 responses per policy reused byte-for-byte; new samples preserve generation settings and seed schedule.',
        intervals='Exploratory paired prompt bootstrap, 2000 draws, seed20260917. Additional872-prompt subset reported separately; this is not confirmatory test evidence.')
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    lines=['# Expanded validation of continuous brevity versus accuracy','',
        '1,000 held-out GSM8K validation problems, four responses per policy, generation cap 1024. The initial128-problem result suggested an accuracy cost but was imprecise; this extension was fixed before generating the additional872 problems.','',
        '| Specialist | Accuracy | Mean tokens | <128 | <256 | Cap hits | Invalid | Empty |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['policy']} | {r['accuracy']:.2%} | {r['mean_tokens']:.1f} | {r['below128']:.2%} | {r['below256']:.2%} | {r['cap_count']}/4000 ({r['cap_rate']:.2%}) | {r['invalid_rate']:.2%} | {r['empty_rate']:.2%} |")
    lines+=['','Paired continuous-minus-accuracy differences (95% prompt-bootstrap intervals):','']
    for r in contrasts:
        lines.append(f"- {r['subset']}: accuracy {100*r['accuracy_delta']:+.2f} percentage points [{100*r['accuracy_ci'][0]:+.2f}, {100*r['accuracy_ci'][1]:+.2f}]; mean tokens {r['mean_tokens_delta']:+.1f} [{r['mean_tokens_ci'][0]:+.1f}, {r['mean_tokens_ci'][1]:+.1f}].")
    lines+=['','All response IDs and saved rewards were verified. First-stage results are preserved in the brevity-variants report; do not compare their128-prompt percentages directly with this1000-prompt table. No official GSM8K test data was accessed.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines),flush=True)
    return summary


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    state=dict(stage='generation',started_unix=time.time(),prompts=1000,samples=4,cap=1024,official_test_accessed=False)
    def save(**updates):
        state.update(updates,updated_unix=time.time());(OUT/'status.json').write_text(json.dumps(state,indent=2)+'\n')
        print(json.dumps(updates),flush=True)
    jobs=[]
    try:
        save(stage='generation')
        for gpu,(policy,(source,adapter)) in enumerate(SETTINGS.items()):
            folder=RUN/f'selected1024-validation-{policy}';folder.mkdir(parents=True,exist_ok=True)
            output=folder/'shard-00.jsonl'
            if not output.exists():
                original=RUN/source/'shard-00.jsonl';content=original.read_bytes()
                assert len(content.splitlines())==512
                output.write_bytes(content)
                (folder/'prefill.json').write_text(json.dumps(dict(source=str(original),sha256=hashlib.sha256(content).hexdigest(),responses=512),indent=2)+'\n')
            manifest=folder/'manifest-00.json'
            if manifest.exists() and json.loads(manifest.read_text()).get('status')=='complete':continue
            log=(OUT/f'{policy}.log').open('a',buffering=1)
            env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'HF_HUB_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false'}
            p=subprocess.Popen([sys.executable,'scripts/llm_regularised_candidates.py','--split','validation',
                '--cap','1024','--batch','128','--samples','4','--limit','1000',
                '--adapter',str(RUN/'training'/adapter/'adapter'),'--run-name',folder.name],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            jobs.append((p,log))
        while any(p.poll() is None for p,_ in jobs):
            if any(p.poll() not in (None,0) for p,_ in jobs):raise RuntimeError('Extended validation failed; see logs')
            time.sleep(5)
        if any(p.returncode for p,_ in jobs):raise RuntimeError('Extended validation failed; see logs')
        save(stage='analysis');summary=analyse()
        save(stage='complete',primary=summary['contrasts'][0],additional_prompts=summary['contrasts'][1])
    except Exception as exc:
        save(stage='failed',error=str(exc));raise
    finally:
        for p,log in jobs:
            if p.poll() is None:p.terminate();p.wait()
            log.close()


if __name__=='__main__':main()
