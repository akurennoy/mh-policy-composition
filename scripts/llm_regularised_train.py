"""Token-preserving DPO for the two authorised Gemma specialists.

Preferences discard reward magnitudes. This trains supplied policies, not
exact optima of the numeric external-reward objectives.
"""
import argparse
import hashlib
import itertools
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import Gemma4ForConditionalGeneration

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness.training_numerics import training_attention_masks, nonfinite_gradients
MODEL=ROOT/'models/llm-regularised/gemma-4-E2B-it'
TARGETS=r'model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))'


def preferences(folder, reward, seed, maximum):
    groups=defaultdict(list)
    for path in sorted(folder.glob('shard-*.jsonl')):
        for line in path.read_text().splitlines():
            row=json.loads(line)
            if not row['prompt_id'].startswith('gsm8k-train-'): raise ValueError('Unexpected dataset')
            groups[row['prompt_id']].append(row)
    # Membership check prevents benchmark/validation prompts leaking into training.
    train_ids={json.loads(s)['prompt_id'] for s in (ROOT/'data/llm-regularised/specialist-training.jsonl').read_text().splitlines()}
    if not set(groups).issubset(train_ids): raise ValueError('Non-training prompt in preference dataset')
    pairs=[]; usable=0
    for prompt, candidates in groups.items():
        if len({r['sample'] for r in candidates}) != len(candidates): raise ValueError('Duplicate candidates')
        before=len(pairs)
        for a,b in itertools.combinations(candidates,2):
            if reward in ('short128', 'short256'):
                threshold=int(reward.removeprefix('short'))
                ra,rb=int(len(a['token_ids']) < threshold),int(len(b['token_ids']) < threshold)
            else:
                ra,rb=a['metrics'][reward],b['metrics'][reward]
            if ra==rb: continue
            pairs.append((a,b) if ra>rb else (b,a))
        usable+=len(pairs)>before
    rng=np.random.default_rng(seed)
    selected=rng.permutation(len(pairs))[:maximum]
    return [pairs[i] for i in selected],dict(candidate_prompts=len(groups), usable_prompts=usable,
                                            informative_pairs=len(pairs),selected_pairs=len(selected))


def collate(pairs):
    rows=[a for a,b in pairs]+[b for a,b in pairs]
    sequences=[r['prompt_token_ids']+r['token_ids'] for r in rows]
    length=max(map(len,sequences))
    ids=torch.zeros((len(rows),length),dtype=torch.long,device='cuda:0')
    labels=torch.full_like(ids,-100); mask=torch.zeros_like(ids)
    for i,(row,seq) in enumerate(zip(rows,sequences)):
        ids[i,:len(seq)]=torch.tensor(seq,device=ids.device)
        labels[i,len(row['prompt_token_ids']):len(seq)]=torch.tensor(row['token_ids'],device=ids.device)
        mask[i,:len(seq)]=1
    return ids,mask,labels


def log_prob(model,ids,mask,labels, safe_padding=True):
    if safe_padding:
        mask=training_attention_masks(mask, model.config.get_text_config().sliding_window)
    out=model(input_ids=ids,attention_mask=mask,use_cache=False)
    logits=out.logits[:,:-1,:]
    losses=F.cross_entropy(logits.float().transpose(1,2),labels[:,1:],reduction='none',ignore_index=-100)
    return -losses.sum(1)


def save_training_checkpoint(model, optimizer, directory, step, signature):
    directory.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(directory)
    state = dict(step=step, optimizer=optimizer.state_dict(), signature=signature,
                 torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all())
    temporary = directory/'training_state.pt.tmp'
    torch.save(state, temporary)
    temporary.replace(directory/'training_state.pt')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--candidates',type=Path,required=True)
    ap.add_argument('--reward',choices=['correct','short','short128','short256'],required=True)
    ap.add_argument('--beta',type=float,default=.1)
    ap.add_argument('--rank',type=int,default=16)
    ap.add_argument('--lr',type=float,default=5e-6)
    ap.add_argument('--batch',type=int,default=8)
    ap.add_argument('--accumulation',type=int,default=4)
    ap.add_argument('--epochs',type=int,default=1)
    ap.add_argument('--benchmark-steps',type=int,default=0)
    ap.add_argument('--max-pairs',type=int,default=10000)
    ap.add_argument('--run-name')
    ap.add_argument('--resume',type=Path)
    args=ap.parse_args()
    seed=20260915
    pairs,counts=preferences(args.candidates,args.reward,seed,args.max_pairs)
    if not pairs: raise RuntimeError('No informative pairs; do not break ties arbitrarily')
    name=f'{args.reward}-beta{args.beta}-r{args.rank}'
    if args.benchmark_steps: name+='-benchmark'
    if args.run_name: name=args.run_name
    out=ROOT/'runs/llm-regularised/training'/name
    out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists(): raise RuntimeError('Completed run already exists')
    if (out/'metrics.jsonl').exists() and not args.resume:
        raise RuntimeError('Run has existing metrics: resume a full checkpoint or use a new --run-name')
    if args.resume and not (args.resume/'training_state.pt').exists():
        raise RuntimeError('Adapter-only checkpoint lacks optimizer/RNG state; cannot resume exactly')
    pair_fingerprint=hashlib.sha256(json.dumps([
        [(r['prompt_id'],r['sample'],r['prompt_token_ids'],r['token_ids']) for r in pair]
        for pair in pairs],separators=(',',':')).encode()).hexdigest()
    signature=dict(beta=args.beta,rank=args.rank,lr=args.lr,batch=args.batch,
                   accumulation=args.accumulation,epochs=args.epochs,seed=seed,
                   pair_fingerprint=pair_fingerprint,attention_mask='padded-query-self-edge-v1')
    manifest=dict(arguments={**vars(args),'candidates':str(args.candidates),'resume':str(args.resume) if args.resume else None},seed=seed,counts=counts,
                  training_signature=signature,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  checkpoint_revision=json.loads((ROOT/'results/llm-regularised-validation/gemma-download.json').read_text())['revision'],
                  lora_targets=TARGETS,reference='same frozen base checkpoint, adapters disabled',
                  response_convention='raw prompt and generated tokens, including actual EOS; no retokenisation')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(counts),flush=True)
    torch.manual_seed(seed)
    model=Gemma4ForConditionalGeneration.from_pretrained(MODEL,local_files_only=True,dtype=torch.bfloat16,
                    attn_implementation='sdpa',device_map={'':'cuda:0'})
    if args.resume:
        model=PeftModel.from_pretrained(model,args.resume,is_trainable=True)
    else:
        model=get_peft_model(model,LoraConfig(r=args.rank,lora_alpha=2*args.rank,lora_dropout=0.,
                                           target_modules=TARGETS,task_type='CAUSAL_LM',bias='none'))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.enable_input_require_grads(); model.train()
    trainable=[p for p in model.parameters() if p.requires_grad]
    manifest['trainable_parameters']=sum(p.numel() for p in trainable)
    optimizer=torch.optim.AdamW(trainable,lr=args.lr,weight_decay=0.)
    steps=math.ceil(len(pairs)/args.batch)*args.epochs
    if args.benchmark_steps: steps=min(steps,args.benchmark_steps)
    start=time.monotonic(); step=0; optimizer.zero_grad()
    if args.resume:
        state=torch.load(args.resume/'training_state.pt',map_location='cpu',weights_only=True)
        if state['signature'] != signature: raise ValueError('Checkpoint training/data signature does not match')
        step=state['step']
        if step % args.accumulation and step != steps: raise ValueError('Checkpoint is inside an accumulation group')
        optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['torch_rng']); torch.cuda.set_rng_state_all(state['cuda_rng'])
    initial_step=step
    manifest['initial_step']=initial_step
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    with (out/'metrics.jsonl').open('a',buffering=1) as log:
        for epoch in range(args.epochs):
            order=np.random.default_rng(seed+epoch).permutation(len(pairs))
            for offset in range(0,len(pairs),args.batch):
                batch_step=epoch*math.ceil(len(pairs)/args.batch)+offset//args.batch
                if batch_step < initial_step: continue
                if step>=steps: break
                batch=[pairs[i] for i in order[offset:offset+args.batch]]
                ids,mask,labels=collate(batch)
                tick=time.monotonic()
                with torch.no_grad(), model.disable_adapter():
                    ref=log_prob(model,ids,mask,labels)
                policy=log_prob(model,ids,mask,labels)
                b=len(batch)
                margin=args.beta*((policy[:b]-policy[b:])-(ref[:b]-ref[b:]))
                loss=-F.logsigmoid(margin).mean()
                if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss')
                # Final short accumulation group is scaled by its actual size.
                group_start=(step//args.accumulation)*args.accumulation
                divisor=min(args.accumulation,steps-group_start)
                (loss/divisor).backward()
                bad=nonfinite_gradients(model.named_parameters())
                if bad:
                    failure=dict(step=step+1,loss=float(loss.detach()),bad_gradients=bad,
                                 prompt_ids=[a['prompt_id'] for a,b in batch],
                                 sequence_lengths=mask.sum(1).tolist())
                    (out/'failure.json').write_text(json.dumps(failure,indent=2)+'\n')
                    raise RuntimeError(f'Nonfinite gradients at microbatch {step+1}: {bad[:3]}')
                step+=1
                if step % args.accumulation==0 or step==steps:
                    grad_norm=torch.nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True)
                    optimizer.step(); optimizer.zero_grad()
                torch.cuda.synchronize()
                record=dict(step=step,total_steps=steps,loss=float(loss.detach()),
                            preference_accuracy=float((margin>0).float().mean()),
                            seconds=time.monotonic()-tick,peak_memory_gb=torch.cuda.max_memory_allocated()/1e9)
                log.write(json.dumps(record)+'\n'); print(json.dumps(record),flush=True)
                if not args.benchmark_steps and step % (100*args.accumulation)==0:
                    save_training_checkpoint(model,optimizer,out/f'step-{step}',step,signature)
            if step>=steps: break
    save_training_checkpoint(model,optimizer,out/'adapter',step,signature)
    manifest.update(status='complete',steps=step,elapsed_seconds=time.monotonic()-start,
                    peak_memory_gb=torch.cuda.max_memory_allocated()/1e9)
    (out/'complete.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__': main()
