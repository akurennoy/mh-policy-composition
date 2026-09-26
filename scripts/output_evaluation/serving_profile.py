"""One-GPU matched-pool end-to-end serving profile; atomic per-trial resume."""
import argparse
import csv
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.certificates.common import atomic,sha
from scripts.output_evaluation.replay import seed,sir_weights,vote_index
from harness.regularised_objective import fresh_chain


def selection_times(samples,key):
    times={};indices={}
    rho=np.array([r['log_rho'] for r in samples])
    for method in ['q','mh','sir','vote']:
        start=time.perf_counter()
        if method=='q':index=0
        elif method=='mh':
            uniforms=np.random.default_rng(seed('profile-accept',key)).random(len(samples)-1)
            index=int(fresh_chain(rho[None,:],uniforms[None,:])[0][0,-1])
        elif method=='sir':
            index=int(np.random.default_rng(seed('profile-sir',key)).choice(len(samples),p=sir_weights(rho)))
        else:index=vote_index([r['text'] for r in samples])
        times[method]=time.perf_counter()-start;indices[method]=index
    return times,indices


def summarize(out):
    records=[json.loads(p.read_text()) for p in sorted((out/'trials').glob('*.json'))]
    if len(records)!=432:raise ValueError(f'Incomplete profiling: {len(records)}/432 trials')
    rows=[]
    for w in [.25,.5,.75]:
        for m in [1,3,9]:
            r=[x for x in records if x['weight']==w and x['M']==m]
            if len(r)!=48:raise ValueError('Incomplete stratum')
            for method in (['q','mh','sir','vote'] if m==1 else ['mh','sir','vote']):
                latency=np.array([x['generation_seconds']+x['selection_seconds'][method] for x in r])
                rows.append(dict(weight=w,M=m,method=method,trials=len(r),mean_seconds=float(latency.mean()),
                    median_seconds=float(np.median(latency)),p95_seconds=float(np.quantile(latency,.95)),
                    mean_generated_tokens=float(np.mean([x['generated_tokens'] for x in r])),
                    mean_prompt_tokens=float(np.mean([x['prompt_tokens'] for x in r])),
                    peak_allocated_gb=max(x['peak_allocated_gb'] for x in r),
                    peak_reserved_gb=max(x['peak_reserved_gb'] for x in r)))
    with (out/'cost-table.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    atomic(out/'summary.json',dict(complete=True,trials=len(records),rows=rows,
        scope='one H200, one prompt/group per batch, two FP32 component policies, actual end-to-end generation plus selection; load and warm-up excluded',
        variability='timing repetition variability, not task uncertainty'))
    lines=['# GSM8K one-GPU serving profile','','| w | M | MH mean seconds | p95 | Generated tokens | Peak allocated GB |','|---|---:|---:|---:|---:|---:|']
    for r in rows:
        if r['method']=='mh':lines.append(f"| {r['weight']} | {r['M']} | {r['mean_seconds']:.3f} | {r['p95_seconds']:.3f} | {r['mean_generated_tokens']:.1f} | {r['peak_allocated_gb']:.2f} |")
    lines += ['','Full q/MH/SIR/vote timing is in cost-table.csv. Selection reuses the same generated pool; both component policies are included in generation timing. Prompt token counts are recorded separately. This serving batch configuration differs from certificate throughput batches.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    atomic(out/'status.json',dict(stage='complete',trials=len(records)))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiments/certificates/gsm8k.json')
    ap.add_argument('--out',type=Path,default=ROOT/'results/output-evaluation/gsm8k/profile')
    ap.add_argument('--summarize-only',action='store_true');a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.summarize_only:summarize(a.out);return
    import torch
    from scripts.certificates.generate import TaskProduct
    c=json.loads((ROOT/a.config).read_text())
    if c['task']!='gsm8k':raise ValueError('GSM8K profiler only; HH needs preserved chat roles and no answer vote')
    prompts=[json.loads(s) for s in (ROOT/c['prompts']).read_text().splitlines()]
    prompts=sorted(prompts,key=lambda p:seed('profile-prompts-20260922',p['prompt_id']))[:16]
    frozen=dict(config_sha256=sha(ROOT/a.config),prompt_ids=[p['prompt_id'] for p in prompts],budgets=[1,3,9],repetitions=3,
        warmup='one full M=9 group per weight per process launch, excluded from timings',
        source_sha256={p:sha(ROOT/p) for p in ['scripts/output_evaluation/serving_profile.py','scripts/output_evaluation/replay.py','harness/gemma_product.py','harness/regularised_objective.py','harness/gsm_rewards.py']},
        input_sha256={p:sha(ROOT/p) for p in [c['prompts'],*[str(Path(x)/'adapter_model.safetensors') for x in c['adapters']]]},
        dtype='float32',cap=c['cap'],sampling='full support product, both component evaluations, no top-k/p',
        device=os.environ.get('CUDA_VISIBLE_DEVICES','unset'))
    manifest=a.out/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())!=frozen:raise ValueError('Frozen profile changed')
    atomic(manifest,frozen)
    atomic(a.out/'environment.json',dict(hardware=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.total,driver_version','--format=csv,noheader'],text=True),
        packages=sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions()),command=sys.argv))
    (a.out/'trials').mkdir(exist_ok=True)
    for w in c['weights']:
        if len(list((a.out/'trials').glob(f'w{w:g}-*.json')))==144:continue
        tick=time.perf_counter()
        decoder=TaskProduct(ROOT/c['base'],[ROOT/x for x in c['adapters']],[w,1-w]);decoder.template=c['prompt_template']
        torch.cuda.synchronize();load=time.perf_counter()-tick
        warm_start=time.perf_counter()
        decoder.generate(prompts[0]['question'],[seed('profile-warmup',w,i) for i in range(9)],c['cap'])
        torch.cuda.synchronize()
        atomic(a.out/f'load-w{w:g}.json',dict(load_seconds=load,warmup_seconds=time.perf_counter()-warm_start))
        for prompt in prompts:
            for m in [1,3,9]:
                for rep in range(3):
                    key=f'{w}:{prompt["prompt_id"]}:{m}:{rep}'
                    path=a.out/'trials'/f'w{w:g}-{prompt["prompt_id"]}-m{m}-r{rep}.json'
                    if path.exists():continue
                    seeds=[seed('profile-generation',key,i) for i in range(m)]
                    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
                    tick=time.perf_counter()
                    samples=decoder.generate(prompt['question'],seeds,c['cap'])
                    torch.cuda.synchronize();elapsed=time.perf_counter()-tick
                    times,indices=selection_times(samples,key)
                    atomic(path,dict(weight=w,prompt_id=prompt['prompt_id'],M=m,repetition=rep,seeds=seeds,
                        generation_seconds=elapsed,selection_seconds=times,selected_indices=indices,
                        generated_tokens=sum(len(s['token_ids']) for s in samples),prompt_tokens=len(decoder.prompt_ids(prompt['question'])),
                        component_policies=2,peak_allocated_gb=torch.cuda.max_memory_allocated()/1e9,
                        peak_reserved_gb=torch.cuda.max_memory_reserved()/1e9,samples=samples))
                    atomic(a.out/'status.json',dict(stage='profiling',weight=w,M=m,trials=len(list((a.out/'trials').glob('*.json'))),updated_unix=time.time()))
        del decoder;torch.cuda.empty_cache()
    summarize(a.out)
if __name__=='__main__':main()
