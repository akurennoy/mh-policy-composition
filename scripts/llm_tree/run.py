"""Resumable pilot-gated continuation-tree experiment using existing specialists."""
import argparse
import contextlib
import copy
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.certificates.common import atomic, sha
from harness.llm_tree import evaluate

RESULT = ROOT/'results/llm-tree'
CACHE = ROOT/'runs/llm-tree'
SOURCE_NAMES = ['harness/llm_tree.py', 'scripts/llm_tree/run.py',
                'scripts/llm_tree/summarize.py', 'tests/test_llm_tree.py']


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(map(str,parts)).encode()).digest()[:8], 'little')


def status(stage, **extra):
    value=dict(stage=stage, updated_unix=time.time(), **extra)
    atomic(RESULT/'status.json', value)
    print(json.dumps(value), flush=True)


def prepare():
    source=ROOT/'experiments/certificates/gsm8k.json'
    c=json.loads(source.read_text())
    prompts=sorted([json.loads(line) for line in (ROOT/c['prompts']).read_text().splitlines()],
                   key=lambda p:p['prompt_id'])
    selected=np.random.default_rng(20260924).permutation(len(prompts))[:55]
    rows=[{key:prompts[int(i)][key] for key in ['prompt_id','question']} for i in selected]
    config=dict(schema_version=1, selection_seed=20260924, bootstrap_seed=20260925,
        base=c['base'], adapters=c['adapters'], prompt_template=c['prompt_template'],
        weights=[.25,.5,.75], budgets=[1,2,3,5,9], top_k=8, horizon=4,
        sensitivities=[[8,2],[8,3],[4,4]], reference_cap=1024, inference_dtype='float32',
        inference_batch=16, certificate_pools=100000, quadrature_tolerance=1e-12,
        reporting_resolution_nats=1e-10, bootstrap_draws=10000,
        pilot=rows[:5], evaluation=rows[5:], temperature=1.,
        token_ties='descending reference logit, then ascending token ID',
        context_rule='original chat prompt; same token IDs plus floor(non-EOS greedy length/2)',
        scope='restricted adapters renormalized separately at every prefix; short continuations')
    path=ROOT/'experiments/llm-tree/config.json'
    if path.exists() and json.loads(path.read_text())!=config:
        raise ValueError('Previously selected configuration changed')
    atomic(path, config)
    frozen_path=RESULT/'input-manifest.json'
    if frozen_path.exists():
        frozen=json.loads(frozen_path.read_text())
        if frozen['config']!=config:
            raise ValueError('Frozen input configuration changed')
        for name in SOURCE_NAMES:
            if frozen.get('release_source_sha256',frozen['source_sha256'])[name]!=sha(ROOT/name):
                raise ValueError(f'Implementation changed after preparation: {name}')
        return config,frozen
    # Reuse the already verified GSM8K weight inventory and independently hash
    # the adapter/tokenizer bytes used by this run. Base weights are re-hashed.
    paths=[source, ROOT/c['prompts'], ROOT/'experiments/llm-tree/README.md']
    paths += [ROOT/a/name for a in c['adapters'] for name in
              ['adapter_model.safetensors','adapter_config.json']]
    paths += [ROOT/c['base']/name for name in
              ['config.json','generation_config.json','tokenizer.json','chat_template.jinja']]
    paths += sorted((ROOT/c['base']).glob('*.safetensors'))
    frozen=dict(config=config, input_sha256={str(p.relative_to(ROOT)):sha(p) for p in paths},
        source_sha256={p:sha(ROOT/p) for p in SOURCE_NAMES},
        source_commit='anonymous-release',
        created_unix=time.time())
    frozen['namespace']=hashlib.sha256(json.dumps(frozen,sort_keys=True).encode()).hexdigest()
    atomic(frozen_path,frozen)
    return config,frozen


class Extractor:
    def __init__(self, config):
        import torch
        from transformers import AutoTokenizer, Gemma4ForConditionalGeneration
        from peft import PeftModel
        self.torch=torch
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        self.c=config
        self.tokenizer=AutoTokenizer.from_pretrained(ROOT/config['base'],local_files_only=True)
        tick=time.perf_counter()
        model=Gemma4ForConditionalGeneration.from_pretrained(ROOT/config['base'],
            local_files_only=True,dtype=torch.float32,attn_implementation='sdpa',device_map={'':'cuda:0'})
        self.model=PeftModel.from_pretrained(model,ROOT/config['adapters'][0],
                                             adapter_name='accuracy',is_trainable=False)
        self.model.load_adapter(ROOT/config['adapters'][1],adapter_name='brevity',is_trainable=False)
        self.model.eval()
        eos=self.model.generation_config.eos_token_id
        self.eos=[eos] if isinstance(eos,int) else list(eos)
        self.calls=0
        torch.cuda.synchronize()
        atomic(RESULT/'environment.json',dict(
            model_load_seconds=time.perf_counter()-tick, command=sys.argv,
            visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
            hardware=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.total,driver_version',
                                               '--format=csv,noheader'],text=True),
            packages=sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions()),
            torch_num_threads=4, tf32=False, dtype='float32', attention='sdpa',
            cache_strategy='one context KV prefill per policy, copied and expanded in homogeneous-depth batches',
            adapter_strategy='one frozen base, two loaded independent LoRA adapters; reference disables both'))

    @contextlib.contextmanager
    def policy(self, name):
        if name=='reference':
            with self.model.disable_adapter():yield
        else:
            self.model.set_adapter(name)
            yield

    def forward(self, tokens, cache=None, length=None):
        torch=self.torch
        self.calls+=1
        inputs=torch.tensor(tokens,dtype=torch.long,device='cuda:0')
        if inputs.ndim==1:inputs=inputs[None,:]
        mask=torch.ones((len(inputs),length or inputs.shape[1]),dtype=torch.long,device='cuda:0')
        return self.model(input_ids=inputs,attention_mask=mask,past_key_values=cache,
                          use_cache=True,logits_to_keep=1)

    def contexts(self, prompt):
        torch=self.torch
        ids=self.tokenizer.apply_chat_template([dict(role='user',content=
            self.c['prompt_template'].format(question=prompt['question']))],
            add_generation_prompt=True,tokenize=True,enable_thinking=False,return_dict=True)['input_ids']
        generated=[]
        tick=time.perf_counter()
        with torch.inference_mode(),self.policy('reference'):
            current=ids;cache=None
            for _ in range(self.c['reference_cap']):
                out=self.forward(current,cache,len(ids)+len(generated))
                token=int(out.logits[0,-1].argmax())
                generated.append(token)
                cache=out.past_key_values
                if token in self.eos:break
                current=[token]
        non_eos=generated[:-1] if generated and generated[-1] in self.eos else generated
        midpoint=non_eos[:len(non_eos)//2]
        return dict(prompt_id=prompt['prompt_id'],original=ids,midpoint=ids+midpoint,
            greedy_response_token_ids=generated,midpoint_response_token_ids=midpoint,
            midpoint_fallback=not bool(midpoint),greedy_termination='eos' if generated[-1] in self.eos else 'cap',
            reference_generation_seconds=time.perf_counter()-tick)

    def ranked(self, logits):
        torch=self.torch
        # Resolve ties at and within the top-K boundary explicitly by token ID.
        threshold=torch.topk(logits,self.c['top_k']).values[-1]
        eligible=torch.nonzero(logits>=threshold).flatten()
        values=logits[eligible].double().cpu().numpy()
        ids=eligible.cpu().numpy()
        return ids[np.lexsort((ids,-values))[:self.c['top_k']]]

    def cached_batches(self, context, prefixes, root_cache):
        for start in range(0,len(prefixes),self.c['inference_batch']):
            batch=prefixes[start:start+self.c['inference_batch']]
            cache=copy.deepcopy(root_cache)
            cache.batch_repeat_interleave(len(batch))
            out=self.forward(batch,cache,len(context)+len(batch[0]))
            yield batch,out.logits[:,-1,:]
            del out,cache

    def tree(self, context, validate_cache=False):
        torch=self.torch
        torch.cuda.reset_peak_memory_stats()
        tick=time.perf_counter();initial_calls=self.calls
        prefixes=[];allowed=[];logits=[];normalizers=[];cache_checks=[]
        with torch.inference_mode():
            with self.policy('reference'):
                root=self.forward(context)
                root_cache=root.past_key_values
                levels=[()]
                for depth in range(self.c['horizon']):
                    next_level=[]
                    batches=[([()],root.logits[:,-1,:])] if depth==0 else self.cached_batches(context,levels,root_cache)
                    for batch,outputs in batches:
                        if validate_cache and depth==1 and batch[0]==levels[0]:
                            direct=self.forward(context+list(batch[0])).logits[0,-1,:]
                            chosen=self.ranked(outputs[0]).tolist()
                            error=float(torch.max(torch.abs(
                                torch.log_softmax(direct[chosen].double(),dim=0)-
                                torch.log_softmax(outputs[0,chosen].double(),dim=0))))
                            cache_checks.append(dict(policy='reference',
                                full_logit_max_error=float(torch.max(torch.abs(direct-outputs[0]))),
                                restricted_log_probability_max_error=error,
                                same_top8_ranking=self.ranked(direct).tolist()==chosen))
                            if error>1e-4 or not cache_checks[-1]['same_top8_ranking']:
                                raise ValueError(f'Reference cache mismatch: {cache_checks[-1]}')
                        for prefix,output in zip(batch,outputs):
                            if not torch.isfinite(output).all():raise ValueError('Non-finite model logits')
                            tokens=self.ranked(output)
                            prefixes.append(prefix);allowed.append(tokens)
                            logits.append([output[tokens.tolist()].double().cpu().numpy()])
                            normalizers.append([float(torch.logsumexp(output.double(),dim=0))])
                            if depth+1<self.c['horizon']:
                                next_level.extend(prefix+(int(token),) for token in tokens if int(token) not in self.eos)
                    levels=next_level
                del root,root_cache
            for policy in ['accuracy','brevity']:
                with self.policy(policy):
                    root=self.forward(context);root_cache=root.past_key_values
                    for depth in range(self.c['horizon']):
                        indices=[i for i,prefix in enumerate(prefixes) if len(prefix)==depth]
                        if not indices:continue
                        batch_prefixes=[prefixes[i] for i in indices]
                        batches=[([()],root.logits[:,-1,:])] if depth==0 else self.cached_batches(context,batch_prefixes,root_cache)
                        offset=0
                        for batch,outputs in batches:
                            for prefix,output in zip(batch,outputs):
                                i=indices[offset];offset+=1
                                if not torch.isfinite(output).all():raise ValueError('Non-finite adapter logits')
                                logits[i].append(output[allowed[i].tolist()].double().cpu().numpy())
                                normalizers[i].append(float(torch.logsumexp(output.double(),dim=0)))
                            if validate_cache and depth==1 and offset==len(batch):
                                direct=self.forward(context+list(batch[0])).logits[0,-1,:]
                                full_error=float(torch.max(torch.abs(direct-outputs[0])))
                                restricted_error=float(torch.max(torch.abs(
                                    torch.log_softmax(direct[allowed[indices[0]].tolist()].double(),dim=0)-
                                    torch.log_softmax(outputs[0,allowed[indices[0]].tolist()].double(),dim=0))))
                                cache_checks.append(dict(policy=policy,full_logit_max_error=full_error,
                                                         restricted_log_probability_max_error=restricted_error))
                                if restricted_error>1e-4:raise ValueError(f'Cached/full forward mismatch: {cache_checks[-1]}')
                    del root,root_cache
        padded=np.full((len(prefixes),self.c['horizon']-1),-1,dtype=np.int64)
        for i,prefix in enumerate(prefixes):padded[i,:len(prefix)]=prefix
        torch.cuda.synchronize()
        stats=dict(seconds=time.perf_counter()-tick,nonterminal_prefixes=len(prefixes),
            forward_calls=self.calls-initial_calls,peak_allocated_gb=torch.cuda.max_memory_allocated()/1e9,
            peak_reserved_gb=torch.cuda.max_memory_reserved()/1e9,cache_checks=cache_checks)
        return dict(prefix_tokens=padded,depth=np.array(list(map(len,prefixes))),
            allowed_tokens=np.array(allowed),logits=np.array(logits),
            full_log_normalizers=np.array(normalizers),eos_ids=np.array(self.eos)),stats


def extract(config, frozen, split, extractor):
    rows=config[split]
    for index,prompt in enumerate(rows):
        folder=CACHE/split/prompt['prompt_id'];folder.mkdir(parents=True,exist_ok=True)
        context_path=RESULT/split/'contexts'/f"{prompt['prompt_id']}.json"
        if context_path.exists():
            contexts=json.loads(context_path.read_text())
            if contexts['namespace']!=frozen['namespace']:raise ValueError('Context provenance changed')
        else:
            contexts=extractor.contexts(prompt);contexts['namespace']=frozen['namespace']
            atomic(context_path,contexts)
        for context_name in ['original','midpoint']:
            path=folder/f'{context_name}.npz';meta=folder/f'{context_name}.json'
            if path.exists() and meta.exists():
                record=json.loads(meta.read_text())
                if record['namespace']!=frozen['namespace'] or record['tree_sha256']!=sha(path):
                    raise ValueError('Cached tree provenance changed')
                continue
            status('extracting',split=split,question=index+1,questions=len(rows),context=context_name)
            tree,stats=extractor.tree(contexts[context_name],validate_cache=split=='pilot')
            tmp=path.with_suffix('.npz.tmp')
            with tmp.open('wb') as handle:np.savez_compressed(handle,**tree)
            tmp.replace(path)
            atomic(meta,dict(namespace=frozen['namespace'],prompt_id=prompt['prompt_id'],
                context=context_name,context_file_sha256=sha(context_path),tree_sha256=sha(path),**stats))


def analyze(config, frozen, split):
    variants=[(8,4),*map(tuple,config['sensitivities'])]
    paths=[]
    for index,prompt in enumerate(config[split]):
        for context in ['original','midpoint']:
            tree_path=CACHE/split/prompt['prompt_id']/f'{context}.npz'
            metadata=json.loads(tree_path.with_suffix('.json').read_text())
            if sha(tree_path)!=metadata['tree_sha256']:raise ValueError('Tree checksum mismatch')
            with np.load(tree_path,allow_pickle=False) as z:tree={key:z[key] for key in z.files}
            for top_k,horizon in variants:
                for weight in config['weights']:
                    path=RESULT/split/'evaluations'/f"{prompt['prompt_id']}-{context}-k{top_k}-t{horizon}-w{weight:g}.json"
                    paths.append(path)
                    if path.exists():
                        old=json.loads(path.read_text())
                        if old['namespace']!=frozen['namespace'] or old['tree_sha256']!=sha(tree_path):
                            raise ValueError('Analysis cache changed')
                        continue
                    status('analyzing',split=split,question=index+1,questions=len(config[split]),context=context,
                           top_k=top_k,horizon=horizon,weight=weight)
                    result=evaluate(tree,weight,top_k,horizon,config['budgets'],config['certificate_pools'],
                        stable_seed(20260924,split,prompt['prompt_id'],context,top_k,horizon,weight),
                        config['quadrature_tolerance'])
                    result.update(namespace=frozen['namespace'],prompt_id=prompt['prompt_id'],context=context,
                                  tree_sha256=sha(tree_path))
                    atomic(path,result)
    values=[json.loads(p.read_text()) for p in paths]
    validation=dict(complete=True,cases=len(values),questions=len(config[split]),
        max_normalization_residual=max(r['validation']['normalization_residual'] for r in values),
        max_kl_precision_change=max(r['validation']['maximum_kl_precision_change'] for r in values),
        max_law_l1_change=max(r['validation']['maximum_law_l1_change'] for r in values),
        reporting_resolution_nats=1e-10, namespace=frozen['namespace'])
    atomic(RESULT/split/'validation.json',validation)
    return validation


def run(args):
    RESULT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
    with (CACHE/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config,frozen=prepare()
        if args.stage=='prepare':
            status('prepared',pilot_questions=5,evaluation_questions=50);return
        if args.stage=='analysis':
            for split in ['pilot','evaluation']:analyze(config,frozen,split)
        else:
            extractor=Extractor(config)
            if args.stage in ['pilot','all']:
                extract(config,frozen,'pilot',extractor)
                validation=analyze(config,frozen,'pilot')
                stats=[json.loads(p.read_text()) for p in (CACHE/'pilot').glob('*/*.json')]
                final=dict(namespace=frozen['namespace'],config=config,pilot_validation=validation,
                    pilot_mean_tree_seconds=float(np.mean([r['seconds'] for r in stats])),
                    pilot_peak_allocated_gb=max(r['peak_allocated_gb'] for r in stats),
                    decision='Proceed with prespecified top-8 horizon-4 tree and cached sensitivities',
                    gate='Numerical and execution checks only; no MH advantage threshold',
                    frozen_before_evaluation_unix=time.time())
                final_path=RESULT/'final-protocol.json'
                if not final_path.exists():atomic(final_path,final)
                if args.stage=='pilot':
                    status('pilot-complete',**validation);return
            final=json.loads((RESULT/'final-protocol.json').read_text())
            if final['namespace']!=frozen['namespace'] or not final['pilot_validation']['complete']:
                raise ValueError('Evaluation requires a matching passed pilot and frozen protocol')
            extract(config,frozen,'evaluation',extractor)
            del extractor
            analyze(config,frozen,'evaluation')
        from scripts.llm_tree.summarize import summarize
        summarize(RESULT,CACHE,config)
        status('complete',questions=50,contexts=100)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['prepare','pilot','evaluation','analysis','all'],default='all')
    args=parser.parse_args()
    try:run(args)
    except Exception as exc:
        status('error',error_type=type(exc).__name__,message=str(exc))
        raise


if __name__=='__main__':main()
