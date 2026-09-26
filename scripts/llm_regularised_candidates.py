"""Checkpointed reference-only Gemma candidate generation and cap pilot."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
import transformers
from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness.gsm_rewards import PROMPT_TEMPLATE, rewards
MODEL = ROOT/'models/llm-regularised/gemma-4-E2B-it'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='pilot', choices=['pilot','specialist-training','validation'])
    ap.add_argument('--cap', type=int, default=512)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--samples', type=int, default=4)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--shards', type=int, default=1)
    ap.add_argument('--limit', type=int)
    ap.add_argument('--adapter', type=Path)
    ap.add_argument('--run-name')
    ap.add_argument('--dtype',choices=['bfloat16','float32'],default='bfloat16')
    ap.add_argument('--full-support',action='store_true')
    args = ap.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError('CUDA GPU access is required')
    folder = ROOT/f'runs/llm-regularised/{args.split}-cap{args.cap}'
    if args.limit:
        folder = folder.with_name(folder.name + f'-limit{args.limit}-batch{args.batch}')
    if args.run_name:
        folder = ROOT/'runs/llm-regularised'/args.run_name
    folder.mkdir(parents=True, exist_ok=True)
    output = folder/f'shard-{args.shard:02d}.jsonl'
    rows = [json.loads(s) for s in (ROOT/f'data/llm-regularised/{args.split}.jsonl').read_text().splitlines()]
    if args.limit: rows = rows[:args.limit]
    tasks = [(i, sample, row) for i,row in enumerate(rows) if i % args.shards == args.shard for sample in range(args.samples)]
    completed = set()
    if output.exists():
        for line in output.read_text().splitlines():
            item = json.loads(line); completed.add((item['prompt_id'], item['sample']))
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, padding_side='left')
    load_start = time.monotonic()
    model = Gemma4ForConditionalGeneration.from_pretrained(MODEL, local_files_only=True,
                  dtype=getattr(torch,args.dtype), attn_implementation='sdpa', device_map={'':'cuda:0'}).eval()
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False).eval()
    print(f'Loaded in {time.monotonic()-load_start:.1f}s', flush=True)
    eos_ids = list(model.generation_config.eos_token_id)
    manifest = dict(arguments={**vars(args), 'adapter':str(args.adapter) if args.adapter else None}, model_id='google/gemma-4-E2B-it',
                    revision=json.loads((ROOT/'results/llm-regularised-validation/gemma-download.json').read_text())['revision'],
                    reasoning_mode=False, prompt_template=PROMPT_TEMPLATE, eos_ids=eos_ids,
                    temperature=1., top_p=1. if args.full_support else .95, top_k=0 if args.full_support else 64,
                    proposal_law='standalone full-support policy' if args.full_support else 'reference candidate generation, NOT local-product evaluation',
                    torch=torch.__version__, transformers=transformers.__version__,
                    gpu=torch.cuda.get_device_name(), source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (folder/f'manifest-{args.shard:02d}.json').write_text(json.dumps(manifest,indent=2)+'\n')
    start=time.monotonic(); total_tokens=0; total_new=0
    with output.open('a', buffering=1) as f:
        for offset in range(0,len(tasks),args.batch):
            batch=tasks[offset:offset+args.batch]
            done=[(r['prompt_id'],s) in completed for _,s,r in batch]
            if all(done): continue
            if any(done): raise RuntimeError('Partial batch on resume; preserve full RNG batch records before resuming')
            messages = [[dict(role='user',content=PROMPT_TEMPLATE.format(question=r['question']))] for _,_,r in batch]
            inputs = tok.apply_chat_template(messages, tokenize=True, padding=True, add_generation_prompt=True,
                       enable_thinking=False, return_dict=True, return_tensors='pt').to('cuda:0')
            seed=20260915 + args.shard*1000000 + offset
            torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
            tick=time.monotonic()
            with torch.inference_mode():
                generated = model.generate(**inputs,max_new_tokens=args.cap,do_sample=True,
                                           temperature=1.,top_p=1. if args.full_support else .95,top_k=0 if args.full_support else 64,
                                           eos_token_id=eos_ids,pad_token_id=tok.pad_token_id,
                                           use_cache=True)
            torch.cuda.synchronize()
            elapsed=time.monotonic()-tick
            for position, ((i,sample,row), seq) in enumerate(zip(batch,generated[:,inputs['input_ids'].shape[1]:].tolist())):
                end=next((j+1 for j,t in enumerate(seq) if t in eos_ids),len(seq))
                ids=seq[:end]; termination='eos' if ids[-1] in eos_ids else 'cap'
                text=tok.decode(ids,skip_special_tokens=True)
                item=dict(prompt_id=row['prompt_id'],sample=sample,question=row['question'],gold=row['answer'],
                          token_ids=ids,text=text,termination=termination,batch_seed=seed,batch_position=position,
                          prompt_token_ids=inputs['input_ids'][position][inputs['attention_mask'][position].bool()].tolist(),
                          metrics=rewards(text,row['answer'],ids,args.cap,termination))
                if args.cap==512:
                    prefix=ids[:256]
                    item['cap256_metrics']=rewards(tok.decode(prefix,skip_special_tokens=True),row['answer'],prefix,256,
                                                  'eos' if prefix[-1] in eos_ids else 'cap')
                f.write(json.dumps(item)+'\n'); total_tokens+=len(ids); total_new+=1
            print(json.dumps(dict(completed=offset+len(batch),total=len(tasks),batch_seconds=elapsed,
                                  tokens_per_second=total_tokens/(time.monotonic()-start),peak_memory_gb=torch.cuda.max_memory_allocated()/1e9)),flush=True)
    manifest.update(elapsed_seconds=time.monotonic()-start,new_rollouts=total_new,generated_tokens=total_tokens,
                    peak_memory_gb=torch.cuda.max_memory_allocated()/1e9,status='complete')
    (folder/f'manifest-{args.shard:02d}.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__ == '__main__': main()
