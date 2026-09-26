"""GPU controls and probability audits before fresh-product rollouts."""
import copy
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from harness.gemma_product import GemmaProduct,rollout_seed


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--cap',type=int,default=64)
    ap.add_argument('--correct-adapter',type=Path,default=ROOT/'runs/llm-regularised/training/correct-beta0.1-r16/adapter')
    ap.add_argument('--short-adapter',type=Path)
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    base=ROOT/'models/llm-regularised/gemma-4-E2B-it'
    correct=args.correct_adapter
    problem=json.loads((ROOT/'data/llm-regularised/pilot.jsonl').read_text().splitlines()[0])
    adapters=[correct,args.short_adapter] if args.short_adapter else [None,correct]
    decoder=GemmaProduct(base,adapters,[.5,.5])
    seeds=[rollout_seed('decode-control',i) for i in range(4)]
    start=time.monotonic()
    product=decoder.generate(problem['question'],seeds,args.cap)
    elapsed=time.monotonic()-start
    single=copy.copy(decoder)
    single.models=decoder.models[:1]; single.active_weights=[1.]; single.active_adapters=[str(adapters[0]) if adapters[0] else None]
    endpoint=single.generate(problem['question'],seeds,64)
    identical=copy.copy(single)
    identical.models=[single.models[0],single.models[0]]
    identical.active_weights=[.5,.5]; identical.active_adapters=single.active_adapters*2
    tied=identical.generate(problem['question'],seeds,64)
    assert [r['token_ids'] for r in endpoint]==[r['token_ids'] for r in tied]
    assert max(abs(r['log_rho']) for r in endpoint+tied)<1e-9
    other=copy.copy(single)
    other.models=decoder.models[1:]; other.active_adapters=[str(adapters[1])]
    other_endpoint=other.generate(problem['question'],seeds,64)
    assert max(abs(r['log_rho']) for r in other_endpoint)<1e-9
    audit=max(abs(r['audit_error']) for r in product+endpoint+tied+other_endpoint)
    assert audit<1e-8
    prompt=decoder.prompt_ids(problem['question'])
    teacher=[]
    with torch.inference_mode():
        for row in product[:2]:
            ids=torch.tensor(prompt+row['token_ids'],device='cuda:0')[None,:]
            values=[]
            for model in decoder.models:
                out=model(input_ids=ids,use_cache=False)
                lp=torch.log_softmax(out.logits[0,len(prompt)-1:-1].double(),-1)
                chosen=torch.tensor(row['token_ids'],device='cuda:0')
                values.append(float(lp.gather(1,chosen[:,None]).sum()))
            teacher.append(dict(seed=row['seed'],teacher_log_pi=values,
                                decode_log_pi=row['log_pi'],differences=(np.array(values)-row['log_pi']).tolist()))
    report=dict(status='controls_passed',purpose='implementation controls only; not specialist evaluation or fitting data',
                model_dtype='float32',
                decoder_sha256=hashlib.sha256((ROOT/'harness/gemma_product.py').read_bytes()).hexdigest(),
                checkpoint_revision=json.loads((ROOT/'results/llm-regularised-validation/gemma-download.json').read_text())['revision'],
                adapters=[str(p) if p else None for p in adapters],
                adapter_sha256=[hashlib.sha256((p/'adapter_model.safetensors').read_bytes()).hexdigest() if p else None for p in adapters],
                cap=args.cap,endpoint_control_cap=64,prompt_id=problem['prompt_id'],full_vocabulary=decoder.vocab_size,
                eos_ids=decoder.eos_ids,max_probability_identity_error=audit,
                endpoint_identical_max_abs_log_rho=max(abs(r['log_rho']) for r in endpoint+tied+other_endpoint),
                product_seconds=elapsed,product_generated_tokens=sum(len(r['token_ids']) for r in product),
                peak_memory_gb=torch.cuda.max_memory_allocated()/1e9,
                teacher_forcing_audit=teacher,product_rollouts=product,endpoint_rollouts=endpoint,
                other_endpoint_rollouts=other_endpoint,identical_rollouts=tied)
    report['max_teacher_forcing_difference']=max(abs(v) for r in teacher for v in r['differences'])
    if report['max_teacher_forcing_difference']>1e-3:
        report['status']='teacher_forcing_audit_failed'
    path=args.out or ROOT/f'results/llm-regularised-validation/decode-controls-cap{args.cap}.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if not k.endswith('rollouts')},indent=2))
    if report['status']!='controls_passed': raise SystemExit(1)


if __name__=='__main__':main()
