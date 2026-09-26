"""Fresh full-support product rollouts for the validation estimator pilot.

Nested fitting pools and disjoint one-use evaluation blocks. Restarting skips
complete recorded batches. Partial batches are regenerated with the same
per-rollout streams and fixed batch size; completed records are never replaced.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from harness.gemma_product import GemmaProduct,rollout_seed
from harness.gsm_rewards import rewards,PROMPT_TEMPLATE


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--fit-size',type=int,choices=[256,512,1024,2048,4096],default=256)
    ap.add_argument('--prompts',type=Path,default=ROOT/'data/llm-regularised/pilot.jsonl')
    ap.add_argument('--blocks',type=int,default=32)
    ap.add_argument('--prompt-id',action='append',help='Subset without changing frozen prompt-file namespace')
    ap.add_argument('--shard',type=int,default=0)
    ap.add_argument('--shards',type=int,default=2)
    ap.add_argument('--max-batches',type=int)
    ap.add_argument('--cap',type=int,default=512)
    ap.add_argument('--correct-training',type=Path,default=ROOT/'runs/llm-regularised/training/correct-beta0.1-r16')
    ap.add_argument('--short-training',type=Path,default=ROOT/'runs/llm-regularised/training/short-beta0.1-r16-fixed-padding')
    ap.add_argument('--out',type=Path,default=ROOT/'runs/llm-regularised/estimator-pilot-w0.5')
    args=ap.parse_args()
    if not 0<=args.shard<args.shards: raise ValueError('Invalid shard')
    base=ROOT/'models/llm-regularised/gemma-4-E2B-it'
    paths=[args.correct_training,args.short_training]
    if not all((p/'complete.json').exists() for p in paths): raise RuntimeError('Specialist training is incomplete')
    adapters=[p/'adapter' for p in paths]
    checksums=[hashlib.sha256((p/'adapter_model.safetensors').read_bytes()).hexdigest() for p in adapters]
    pilot=args.prompts
    prompts=[json.loads(s) for s in pilot.read_text().splitlines()]
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    frozen=dict(model_id='google/gemma-4-E2B-it',revision=json.loads((ROOT/'results/llm-regularised-validation/gemma-download.json').read_text())['revision'],
                adapter_paths=list(map(str,adapters)),adapter_sha256=checksums,weights=[.5,.5],dtype='float32',
                temperature=1.,full_vocabulary=True,top_k=None,top_p=None,cap=args.cap,reasoning_mode=False,
                prompt_template=PROMPT_TEMPLATE,prompt_file_sha256=hashlib.sha256(pilot.read_bytes()).hexdigest(),
                replications=4,blocks=args.blocks,n_max=16,batch=128,seed=20260915,
                decoder_sha256=hashlib.sha256((ROOT/'harness/gemma_product.py').read_bytes()).hexdigest(),
                tokenizer_sha256=hashlib.sha256((base/'tokenizer.json').read_bytes()).hexdigest(),
                chat_template_sha256=hashlib.sha256((base/'chat_template.jinja').read_bytes()).hexdigest(),
                torch_version=torch.__version__,
                parser_sha256=hashlib.sha256((ROOT/'harness/gsm_rewards.py').read_bytes()).hexdigest())
    namespace=hashlib.sha256(json.dumps(frozen,sort_keys=True).encode()).hexdigest()
    manifest_file=out/f'manifest-shard{args.shard}.json'
    if manifest_file.exists() and json.loads(manifest_file.read_text())['frozen']!=frozen:
        raise ValueError('Frozen pilot configuration changed; use a separate experiment directory')
    manifest=dict(frozen=frozen,namespace=namespace,requested_fit_size=args.fit_size,
                  shard=args.shard,shards=args.shards,status='running',started_unix=time.time())
    manifest_file.write_text(json.dumps(manifest,indent=2)+'\n')
    decoder=GemmaProduct(base,adapters,[.5,.5])
    start=time.monotonic(); batches=0; generated=0; tokens=0
    for index,prompt in enumerate(prompts):
        if index%args.shards!=args.shard: continue
        if args.prompt_id and prompt['prompt_id'] not in args.prompt_id: continue
        path=out/f"{prompt['prompt_id']}.jsonl"
        existing={}
        if path.exists():
            for line in path.read_text().splitlines():
                row=json.loads(line)
                if row['rollout_id'] in existing: raise ValueError('Duplicate rollout ID')
                existing[row['rollout_id']]=row
        jobs=[]
        # Keep stage boundaries aligned to complete 128-row batches. Additional
        # fitting draws may be appended without regenerating evaluation blocks.
        stages=[(0,256),(256,512),(512,1024),(1024,2048),(2048,4096)]
        for low,high in stages:
            if high>args.fit_size: continue
            for rep in range(4):
                for j in range(low,high):
                    jobs.append(dict(replication=rep,role='fit',fit_index=j))
        for rep in range(4):
            for block in range(args.blocks):
                for proposal in range(17):
                    jobs.append(dict(replication=rep,role='evaluation',block=block,proposal=proposal))
        for job in jobs:
            identity=json.dumps(job,sort_keys=True)
            job['rollout_id']=f"{namespace}:{prompt['prompt_id']}:{identity}"
            job['seed']=rollout_seed(20260915,job['rollout_id'])
            if job['role']=='evaluation' and job['proposal']>0:
                import numpy as np
                rng=np.random.default_rng(rollout_seed('accept',namespace,prompt['prompt_id'],job['replication'],job['block']))
                job['acceptance_uniform']=float(rng.random(16)[job['proposal']-1])
        with path.open('a',buffering=1) as f:
            for offset in range(0,len(jobs),128):
                batch=jobs[offset:offset+128]
                if all(j['rollout_id'] in existing for j in batch): continue
                if args.max_batches is not None and batches>=args.max_batches:
                    manifest.update(status='paused_after_benchmark',new_rollouts=generated,generated_tokens=tokens,
                                    elapsed_seconds=time.monotonic()-start)
                    manifest_file.write_text(json.dumps(manifest,indent=2)+'\n'); return
                tick=time.monotonic()
                samples=decoder.generate(prompt['question'],[j['seed'] for j in batch],args.cap)
                for job,sample in zip(batch,samples):
                    if job['rollout_id'] in existing: continue
                    row={**job,**sample,'prompt_id':prompt['prompt_id'],
                         'metrics':rewards(sample['text'],prompt['answer'],sample['token_ids'],args.cap,sample['termination'])}
                    f.write(json.dumps(row)+'\n'); existing[row['rollout_id']]=row
                generated+=len(batch); tokens+=sum(len(r['token_ids']) for r in samples); batches+=1
                progress=dict(prompt_id=prompt['prompt_id'],batch_offset=offset,required_records=len(jobs),
                              new_rollouts=generated,generated_tokens=tokens,batch_seconds=time.monotonic()-tick,
                              tokens_per_second=tokens/(time.monotonic()-start),
                              peak_memory_gb=torch.cuda.max_memory_allocated()/1e9)
                print(json.dumps(progress),flush=True)
                with (out/f'timing-shard{args.shard}.jsonl').open('a') as timing:
                    timing.write(json.dumps({**progress,'unix_time':time.time()})+'\n')
                manifest.update(progress=progress,updated_unix=time.time())
                manifest_file.write_text(json.dumps(manifest,indent=2)+'\n')
    manifest.update(status='complete',new_rollouts=generated,generated_tokens=tokens,
                    elapsed_seconds=time.monotonic()-start,peak_memory_gb=torch.cuda.max_memory_allocated()/1e9)
    manifest_file.write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':main()
