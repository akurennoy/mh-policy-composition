"""Full-vocabulary Gemma product rollouts with recorded local normalisers.

Float64 normalisation and accumulation; independent per-rollout random streams.
No top-k, nucleus filter, repetition penalty, forced token, or reward filtering.
"""
import hashlib
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer, Gemma4ForConditionalGeneration
from peft import PeftModel
from .gsm_rewards import PROMPT_TEMPLATE


class GemmaProduct:
    def __init__(self, base, adapters, weights, device='cuda:0', dtype=torch.float32):
        self.base=Path(base)
        self.weights=np.asarray(weights,dtype=np.float64)
        if len(adapters)!=len(weights) or np.any(self.weights<0) or not np.isclose(self.weights.sum(),1):
            raise ValueError('Expected matching adapters and simplex weights')
        self.device=device
        self.tokenizer=AutoTokenizer.from_pretrained(base,local_files_only=True)
        self.models=[]
        self.active_weights=[]
        self.active_adapters=[]
        for adapter,w in zip(adapters,self.weights):
            if w==0: continue
            model=Gemma4ForConditionalGeneration.from_pretrained(base,local_files_only=True,dtype=dtype,
                         attn_implementation='sdpa',device_map={'':device})
            if adapter is not None:
                model=PeftModel.from_pretrained(model,adapter,is_trainable=False)
            self.models.append(model.eval()); self.active_weights.append(w)
            self.active_adapters.append(str(adapter) if adapter else None)
        vocab=[m.config.get_text_config().vocab_size for m in self.models]
        if len(set(vocab))!=1: raise ValueError('Policy vocabulary mismatch')
        self.vocab_size=vocab[0]
        self.eos_ids=tuple(self.models[0].generation_config.eos_token_id)
        if any(tuple(m.generation_config.eos_token_id)!=self.eos_ids for m in self.models):
            raise ValueError('EOS convention mismatch')

    def prompt_ids(self,question):
        encoded=self.tokenizer.apply_chat_template(
            [dict(role='user',content=PROMPT_TEMPLATE.format(question=question))],
            add_generation_prompt=True,tokenize=True,enable_thinking=False,return_dict=True)
        return encoded['input_ids']

    @torch.inference_mode()
    def generate(self,question,seeds,cap=512):
        if not seeds or cap<1: raise ValueError('Empty rollout request or invalid cap')
        batch=len(seeds); prompt=self.prompt_ids(question)
        uniforms=torch.tensor(np.stack([np.random.default_rng(int(seed)).random(cap) for seed in seeds]),
                              dtype=torch.float64,device=self.device)
        current=torch.tensor(prompt,device=self.device)[None,:].expand(batch,-1)
        attention=torch.ones_like(current)
        past=[None]*len(self.models)
        alive=torch.ones(batch,dtype=torch.bool,device=self.device)
        log_rho=torch.zeros(batch,dtype=torch.float64,device=self.device)
        log_q=torch.zeros_like(log_rho)
        log_pi=torch.zeros((batch,len(self.models)),dtype=torch.float64,device=self.device)
        tokens=[]
        for t in range(cap):
            per_policy=[]
            for i,model in enumerate(self.models):
                out=model(input_ids=current,attention_mask=attention,past_key_values=past[i],
                          use_cache=True,logits_to_keep=1)
                lp=torch.log_softmax(out.logits[:,-1,:].double(),dim=-1)
                if lp.shape[1]!=self.vocab_size or not torch.isfinite(lp).all():
                    raise RuntimeError('Invalid full-vocabulary policy probabilities')
                per_policy.append(lp); past[i]=out.past_key_values
            score=sum(w*lp for w,lp in zip(self.active_weights,per_policy))
            if len(self.models)==1:
                normaliser=torch.zeros(batch,dtype=torch.float64,device=self.device)
                proposal=per_policy[0]
            else:
                normaliser=torch.logsumexp(score,dim=-1)
                proposal=score-normaliser[:,None]
            cdf=proposal.exp().cumsum(-1)
            # Account for the final floating-point normalisation in both q and rho.
            correction=cdf[:,-1].log()
            cdf=cdf/cdf[:,-1,None]
            chosen=torch.searchsorted(cdf.contiguous(),uniforms[:,t,None].contiguous()).squeeze(1)
            if (chosen>=self.vocab_size).any(): raise RuntimeError('Inverse-CDF draw outside vocabulary')
            chosen_q=proposal.gather(1,chosen[:,None]).squeeze(1)-correction
            # rho = ptilde / implemented q, including sub-ulp CDF renormalisation.
            log_rho+=torch.where(alive,normaliser+correction,0.)
            log_q+=torch.where(alive,chosen_q,0.)
            for i,lp in enumerate(per_policy):
                log_pi[:,i]+=torch.where(alive,lp.gather(1,chosen[:,None]).squeeze(1),0.)
            emitted=torch.where(alive,chosen,self.tokenizer.pad_token_id)
            tokens.append(emitted.cpu().tolist())
            eos=torch.zeros_like(alive)
            for token in self.eos_ids: eos|=(chosen==token)
            alive&=~eos
            if not alive.any(): break
            current=emitted[:,None]
            # EOS was sampled and counted; subsequent deterministic padding has no score.
            attention=torch.cat([attention,alive.long()[:,None]],dim=1)
        columns=np.asarray(tokens,dtype=np.int64).T
        lr=log_rho.cpu().numpy(); lq=log_q.cpu().numpy(); lpi=log_pi.cpu().numpy()
        results=[]
        for i,seq in enumerate(columns.tolist()):
            end=next((j+1 for j,t in enumerate(seq) if t in self.eos_ids),len(seq))
            ids=seq[:end]
            error=float(np.dot(self.active_weights,lpi[i])-lq[i]-lr[i])
            if abs(error)>1e-8: raise RuntimeError(f'Probability audit failed: {error}')
            results.append(dict(seed=int(seeds[i]),token_ids=ids,text=self.tokenizer.decode(ids,skip_special_tokens=True),
                                termination='eos' if ids[-1] in self.eos_ids else 'cap',log_rho=float(lr[i]),
                                log_q=float(lq[i]),log_pi=lpi[i].tolist(),audit_error=error))
        return results


def rollout_seed(*parts):
    text='|'.join(map(str,parts)).encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:8],'little')
