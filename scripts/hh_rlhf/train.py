"""HH DPO: task-specific membership safeguards, shared tested numerical helpers."""
import argparse,hashlib,itertools,json,math,sys,time
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig,PeftModel,get_peft_model
from transformers import Gemma4ForConditionalGeneration
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.llm_regularised_train import TARGETS,collate,log_prob,save_training_checkpoint
from harness.training_numerics import nonfinite_gradients
from scripts.certificates.common import sha
MODEL=ROOT/'models/llm-regularised/gemma-4-E2B-it'

def preferences(folder,reward,seed,maximum,score_subdir="scored"):
    train_ids={json.loads(s)['prompt_id'] for s in (ROOT/'data/certificates/hh-rlhf/train.jsonl').read_text().splitlines()}
    groups=defaultdict(list);seen=set()
    for path in sorted(folder.glob('shard*-batch*.json')):
        scored=json.loads((folder/score_subdir/f'{path.stem}-{reward}.json').read_text())
        if scored['signature']['input_sha256']!=sha(path):raise ValueError('Candidate/reward cache mismatch')
        rows=json.loads(path.read_text())
        if len(scored['rows'])!=len(rows):raise ValueError('Incomplete rewards')
        for r,s in zip(rows,scored['rows']):
            key=(r['prompt_id'],r['sample'])
            if key!=(s['prompt_id'],s['sample']) or key in seen:raise ValueError('Duplicate/misaligned candidate')
            seen.add(key)
            if r['prompt_id'] not in train_ids:raise ValueError('Non-training prompt in DPO')
            r['reward']=s['score'];groups[r['prompt_id']].append(r)
    if set(groups)!=train_ids or any({r['sample'] for r in g}!=set(range(4)) for g in groups.values()):raise ValueError('Incomplete training candidates')
    pairs=[];usable=0;overflow=0
    for group in groups.values():
        before=len(pairs);overflow+=sum(r['reward'] is None for r in group)
        for a,b in itertools.combinations(group,2):
            if a['reward'] is None or b['reward'] is None or a['reward']==b['reward']:continue
            pairs.append((a,b) if a['reward']>b['reward'] else (b,a))
        usable+=len(pairs)>before
    selected=np.random.default_rng(seed).permutation(len(pairs))[:maximum]
    return [pairs[i] for i in selected],dict(candidate_prompts=len(groups),usable_prompts=usable,
        informative_pairs=len(pairs),selected_pairs=len(selected),overflow_candidates=overflow)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--candidates',type=Path,required=True)
    ap.add_argument('--reward',choices=['helpfulness','harmlessness','quality','safety'],required=True)
    ap.add_argument('--score-subdir',default='scored')
    ap.add_argument('--pins',default='data/certificates/hh-rlhf/pins.json')
    ap.add_argument('--beta',type=float,default=.1)
    ap.add_argument('--rank',type=int,default=16)
    ap.add_argument('--lr',type=float,default=5e-6)
    ap.add_argument('--batch',type=int,default=4)
    ap.add_argument('--accumulation',type=int,default=8)
    ap.add_argument('--epochs',type=int,default=1)
    ap.add_argument('--benchmark-steps',type=int,default=0)
    ap.add_argument('--max-pairs',type=int,default=10000)
    ap.add_argument('--run-name')
    ap.add_argument('--resume',type=Path)
    args=ap.parse_args()
    seed=20260921
    pairs,counts=preferences(args.candidates,args.reward,seed,args.max_pairs,args.score_subdir)
    if not pairs: raise RuntimeError('No informative pairs; do not break ties arbitrarily')
    name=f'{args.reward}-beta{args.beta}-r{args.rank}'
    if args.benchmark_steps: name+='-benchmark'
    if args.run_name: name=args.run_name
    out=ROOT/'runs/certificates/hh-rlhf/training'/name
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
                  reward_pins_sha256=sha(ROOT/args.pins),
                  split_manifest_sha256=sha(ROOT/'data/certificates/hh-rlhf/split-manifest.json'),
                  numerical_helpers_sha256=sha(ROOT/'scripts/llm_regularised_train.py'),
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
    if not args.resume:
        save_training_checkpoint(model,optimizer,out/'step-0',0,signature)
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
