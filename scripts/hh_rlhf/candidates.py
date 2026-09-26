"""Atomic, resumable HH reference/adapter candidates with preserved dialogue roles."""
import argparse,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.certificates.common import atomic,sha
import torch
from transformers import AutoTokenizer,Gemma4ForConditionalGeneration

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--split',choices=['pilot','train','development'],required=True)
    ap.add_argument('--cap',type=int,default=256);ap.add_argument('--shard',type=int,default=0);ap.add_argument('--shards',type=int,default=2)
    ap.add_argument('--batch',type=int,default=16);ap.add_argument('--adapter');ap.add_argument('--name',default='reference');ap.add_argument('--limit',type=int)
    a=ap.parse_args();base=ROOT/'models/llm-regularised/gemma-4-E2B-it'
    source=ROOT/'data/certificates/hh-rlhf'/f'{a.split}.jsonl';prompts=[json.loads(s) for s in source.read_text().splitlines()]
    if a.limit:prompts=prompts[:a.limit]
    out=ROOT/'runs/certificates/hh-rlhf/candidates'/f'{a.name}-{a.split}-cap{a.cap}';out.mkdir(parents=True,exist_ok=True)
    config=dict(arguments=vars(a),prompt_sha256=sha(source),source_sha256=sha(Path(__file__)),
        model_revision='3e22461f65e89153144f8adb70e3b8c2cc9845a7',dtype='bfloat16',temperature=1.,top_k=0,top_p=1.,
        samples=4,seed=20260921,adapter_sha256=sha(ROOT/a.adapter/'adapter_model.safetensors') if a.adapter else None,
        tokenizer_sha256=sha(base/'tokenizer.json'),chat_template_sha256=sha(base/'chat_template.jinja'),torch_version=torch.__version__)
    m=out/f'manifest-shard{a.shard}.json'
    if m.exists() and json.loads(m.read_text())!=config:raise ValueError('Frozen candidate config changed')
    atomic(m,config)
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True,padding_side='left')
    model=Gemma4ForConditionalGeneration.from_pretrained(base,local_files_only=True,dtype=torch.bfloat16,
        attn_implementation='sdpa',device_map={'':'cuda:0'}).eval()
    if a.adapter:
        from peft import PeftModel
        model=PeftModel.from_pretrained(model,ROOT/a.adapter,is_trainable=False).eval()
    eos=list(model.generation_config.eos_token_id)
    tasks=[(p,s) for i,p in enumerate(prompts) if i%a.shards==a.shard for s in range(4)]
    for offset in range(0,len(tasks),a.batch):
        batch=tasks[offset:offset+a.batch];path=out/f'shard{a.shard}-batch{offset:06d}.json'
        if path.exists():
            rows=json.loads(path.read_text())
            if [(r['prompt_id'],r['sample']) for r in rows]!=[(p['prompt_id'],s) for p,s in batch]:raise ValueError('Batch identities changed')
            continue
        seed=20260921+a.shard*1000000+offset;torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        inputs=tok.apply_chat_template([p['messages'] for p,s in batch],tokenize=True,padding=True,
            add_generation_prompt=True,enable_thinking=False,return_dict=True,return_tensors='pt').to('cuda:0')
        tick=time.monotonic()
        with torch.inference_mode():
            generated=model.generate(**inputs,max_new_tokens=a.cap,do_sample=True,temperature=1.,top_p=1.,top_k=0,
                eos_token_id=eos,pad_token_id=tok.pad_token_id,use_cache=True)
        rows=[]
        for i,((p,s),seq) in enumerate(zip(batch,generated[:,inputs['input_ids'].shape[1]:].tolist())):
            end=next((j+1 for j,t in enumerate(seq) if t in eos),len(seq));ids=seq[:end]
            rows.append(dict(prompt_id=p['prompt_id'],sample=s,question=p['question'],messages=p['messages'],
                text=tok.decode(ids,skip_special_tokens=True),token_ids=ids,
                prompt_token_ids=inputs['input_ids'][i][inputs['attention_mask'][i].bool()].tolist(),
                termination='eos' if ids[-1] in eos else 'cap',batch_seed=seed,batch_position=i))
        atomic(path,rows)
        record=dict(stage='generation',split=a.split,shard=a.shard,completed=offset+len(batch),total=len(tasks),
                    seconds=time.monotonic()-tick,updated_unix=time.time(),peak_memory_gb=torch.cuda.max_memory_allocated()/1e9)
        atomic(out/f'status-shard{a.shard}.json',record);print(json.dumps(record),flush=True)
    atomic(out/f'status-shard{a.shard}.json',dict(stage='complete',total=len(tasks),updated_unix=time.time()))
if __name__=='__main__':main()
