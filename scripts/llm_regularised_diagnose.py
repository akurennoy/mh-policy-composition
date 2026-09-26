"""Reproduce nonfinite gradients on recorded training batches, without updates."""
import argparse
import contextlib
import json
from pathlib import Path
import numpy as np
import torch
from peft import PeftModel
from transformers import Gemma4ForConditionalGeneration
from llm_regularised_train import MODEL, ROOT, preferences, collate, log_prob


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--backend',choices=['default','math','flash'],default='default')
    ap.add_argument('--steps',type=int,nargs='+',default=[809,810,811,812])
    ap.add_argument('--safe-mask',action='store_true')
    args=ap.parse_args()
    pairs,_=preferences(ROOT/'runs/llm-regularised/specialist-training-cap512','short',20260915,10000)
    order=np.random.default_rng(20260915).permutation(len(pairs))
    model=Gemma4ForConditionalGeneration.from_pretrained(MODEL,local_files_only=True,dtype=torch.bfloat16,
                attn_implementation='sdpa',device_map={'':'cuda:0'})
    model=PeftModel.from_pretrained(model,ROOT/'runs/llm-regularised/training/short-beta0.1-r16/step-800',is_trainable=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.enable_input_require_grads(); model.train()
    bad_parameters=[n for n,p in model.named_parameters() if p.requires_grad and not torch.isfinite(p).all()]
    print(json.dumps(dict(bad_parameters=bad_parameters)),flush=True)
    def backend():
        if args.backend=='default': return contextlib.nullcontext()
        from torch.nn.attention import sdpa_kernel, SDPBackend
        return sdpa_kernel(SDPBackend.MATH if args.backend=='math' else SDPBackend.FLASH_ATTENTION)
    results=[]
    for step in args.steps:
        model.zero_grad(set_to_none=True)
        batch=[pairs[i] for i in order[(step-1)*8:step*8]]
        ids,mask,labels=collate(batch)
        with backend():
            with torch.no_grad(), model.disable_adapter(): ref=log_prob(model,ids,mask,labels,safe_padding=args.safe_mask)
            policy=log_prob(model,ids,mask,labels,safe_padding=args.safe_mask)
            margin=.1*((policy[:8]-policy[8:])-(ref[:8]-ref[8:]))
            loss=-torch.nn.functional.logsigmoid(margin).mean()
            (loss/4).backward()
        bad=[]; max_abs=0.; norm64=0.
        for name,p in model.named_parameters():
            if p.grad is None: continue
            if not torch.isfinite(p.grad).all():
                bad.append(dict(name=name,nan=int(torch.isnan(p.grad).sum()),inf=int(torch.isinf(p.grad).sum())))
            else:
                max_abs=max(max_abs,float(p.grad.abs().max()))
                norm64+=float(p.grad.double().square().sum())
        result=dict(step=step,backend=args.backend,safe_mask=args.safe_mask,loss=float(loss.detach()),
                    policy_finite=bool(torch.isfinite(policy).all()),ref_finite=bool(torch.isfinite(ref).all()),
                    finite_gradient_norm=norm64**.5,max_finite_gradient=max_abs,bad_gradient_count=len(bad),
                    bad_gradients=bad,sequence_lengths=mask.sum(1).tolist(),
                    prompt_ids=[a['prompt_id'] for a,b in batch])
        results.append(result)
        print(json.dumps({k:v for k,v in result.items() if k!='bad_gradients'}),flush=True)
        suffix='-safe' if args.safe_mask else ''
        out=ROOT/f'results/llm-regularised-validation/gradient-diagnosis-{args.backend}{suffix}.json'
        out.write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':main()
