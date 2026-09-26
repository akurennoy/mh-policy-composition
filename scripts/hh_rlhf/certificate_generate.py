"""Resumable, fitting-free local-product response pools for any configured task."""
import argparse,hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.certificates.common import freeze as common_freeze,atomic,sha
from harness.gemma_product import GemmaProduct,rollout_seed
import numpy as np
import torch

def freeze(path):
    frozen = common_freeze(path)
    extra = 'scripts/hh_rlhf/certificate_generate.py'
    frozen['sha256'][extra] = sha(ROOT/extra)
    frozen.pop('namespace')
    frozen['namespace'] = hashlib.sha256(json.dumps(frozen,sort_keys=True).encode()).hexdigest()
    return frozen

class TaskProduct(GemmaProduct):
    def prompt_ids(self, messages):
        if not isinstance(messages,list) or not messages or messages[-1]['role'] != 'user':
            raise ValueError('HH requires preserved conversation messages ending with user')
        if [m['role'] for m in messages] != ['user' if i%2==0 else 'assistant' for i in range(len(messages))]:
            raise ValueError('HH conversation roles do not alternate')
        return self.tokenizer.apply_chat_template(messages, add_generation_prompt=True,
            tokenize=True, enable_thinking=False, return_dict=True)['input_ids']

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--weight',type=float,required=True)
    ap.add_argument('--shard',type=int,default=0);ap.add_argument('--shards',type=int,default=2)
    ap.add_argument('--max-batches',type=int);a=ap.parse_args()
    frozen=freeze(ROOT/a.config);c=frozen['config']
    if a.weight not in c['weights'] or not 0<=a.shard<a.shards:raise ValueError('Invalid weight/shard')
    out=ROOT/'runs/certificates'/c['task']/f'w{a.weight:g}'
    out.mkdir(parents=True,exist_ok=True);m=out/f'manifest-shard{a.shard}.json'
    frozen.update(weight=a.weight,shard=a.shard,shards=a.shards,torch_version=torch.__version__)
    if m.exists() and json.loads(m.read_text())!=frozen:raise ValueError('Frozen generation changed')
    atomic(m,frozen)
    prompts=[json.loads(s) for s in (ROOT/c['prompts']).read_text().splitlines()]
    if len(prompts)!=c['prompt_count'] or len({p['prompt_id'] for p in prompts})!=len(prompts):raise ValueError('Prompt count/IDs')
    decoder=TaskProduct(ROOT/c['base'],[ROOT/p for p in c['adapters']],[a.weight,1-a.weight]);decoder.template=c['prompt_template']
    start=time.monotonic();batches=0;new=0
    for index,p in enumerate(prompts):
        if index%a.shards!=a.shard:continue
        jobs=[]
        for rep in range(c['replications']):
            for block in range(c['groups_per_replication']):
                key=f"{frozen['namespace']}:{a.weight}:{p['prompt_id']}:{rep}:{block}"
                uniforms=np.random.default_rng(rollout_seed('accept',key)).random(c['n_max'])
                for proposal in range(c['n_max']+1):
                    rid=f'{key}:{proposal}'
                    jobs.append(dict(rollout_id=rid,seed=rollout_seed(c['seed'],rid),prompt_id=p['prompt_id'],
                        replication=rep,block=block,proposal=proposal,
                        acceptance_uniform=float(uniforms[proposal-1]) if proposal else None))
        for offset in range(0,len(jobs),c['batch']):
            batch=jobs[offset:offset+c['batch']];path=out/p['prompt_id']/f'batch-{offset:04d}.json'
            if path.exists():
                rows=json.loads(path.read_text())
                if len(rows)!=len(batch) or any(any(r[k]!=j[k] for k in j) for r,j in zip(rows,batch)):raise ValueError('Saved batch identities changed')
                continue
            if a.max_batches is not None and batches>=a.max_batches:return
            tick=time.monotonic();samples=decoder.generate(p['messages'],[j['seed'] for j in batch],c['cap'])
            rows=[]
            for job,sample in zip(batch,samples):
                row={**sample,**job}
                if c['task']=='gsm8k':
                    from harness.gsm_rewards import rewards
                    row['metrics']=rewards(sample['text'],p['answer'],sample['token_ids'],c['cap'],sample['termination'])
                rows.append(row)
            atomic(path,rows);batches+=1;new+=len(rows)
            status=dict(stage='generation',weight=a.weight,prompt_index=index,prompt_id=p['prompt_id'],
                batch_offset=offset,new_records=new,batch_seconds=time.monotonic()-tick,elapsed_seconds=time.monotonic()-start,
                updated_unix=time.time(),peak_memory_gb=torch.cuda.max_memory_allocated()/1e9)
            atomic(out/f'status-shard{a.shard}.json',status);print(json.dumps(status),flush=True)
    atomic(out/f'status-shard{a.shard}.json',dict(stage='complete',updated_unix=time.time(),new_records=new))
if __name__=='__main__':main()
