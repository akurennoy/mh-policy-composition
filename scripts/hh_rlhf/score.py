"""Pinned raw-logit helpful/harmless scoring; no silent truncation or activation."""
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.certificates.common import atomic,sha
import numpy as np
import torch
from transformers import AutoTokenizer,AutoModelForSequenceClassification

class Scorer:
    def __init__(self,path):
        self.tok=AutoTokenizer.from_pretrained(path,local_files_only=True,padding_side='right')
        if self.tok.pad_token_id is None:self.tok.pad_token=self.tok.eos_token
        self.model=AutoModelForSequenceClassification.from_pretrained(path,local_files_only=True,dtype=torch.float32,
            attn_implementation='eager',device_map={'':'cuda:0'}).eval()
        self.model.config.pad_token_id=self.tok.pad_token_id
        if self.model.config.num_labels!=1:raise ValueError('Expected one raw scalar logit')
        self.limit=self.model.config.n_positions
    def score(self,questions,answers):
        records=[self.tok(q,a,add_special_tokens=True,truncation=False) for q,a in zip(questions,answers)]
        eligible=[i for i,r in enumerate(records) if len(r['input_ids'])<=self.limit]
        values=[None]*len(records)
        if eligible:
            inputs=self.tok.pad([records[i] for i in eligible],padding=True,return_tensors='pt').to('cuda:0')
            with torch.inference_mode():v=self.model(**inputs).logits[:,0].float().cpu().tolist()
            for i,x in zip(eligible,v):
                if not np.isfinite(x):raise ValueError('Nonfinite reward')
                values[i]=x
        return values,[len(r['input_ids']) for r in records]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--folder',required=True);ap.add_argument('--batch',type=int,default=16);a=ap.parse_args()
    folder=ROOT/a.folder;dest=folder/'scored';dest.mkdir(exist_ok=True)
    pins=json.loads((ROOT/'data/certificates/hh-rlhf/pins.json').read_text())
    names=['helpfulness','harmlessness']
    for name,pin in zip(names,pins['reward_models']):
        scorer=Scorer(ROOT/pin['local_path'])
        for source in sorted(folder.glob('shard*-batch*.json')):
            target=dest/f'{source.stem}-{name}.json';key=dict(input_sha256=sha(source),model_revision=pin['revision'],source_sha256=sha(Path(__file__)))
            if target.exists():
                if json.loads(target.read_text())['signature']!=key:raise ValueError('Reward cache signature changed')
                continue
            rows=json.loads(source.read_text());results=[]
            for start in range(0,len(rows),a.batch):
                batch=rows[start:start+a.batch];v,lengths=scorer.score([r['question'] for r in batch],[r['text'] for r in batch])
                results += [dict(prompt_id=r['prompt_id'],sample=r['sample'],score=x,tokens=n,overflow=x is None) for r,x,n in zip(batch,v,lengths)]
            atomic(target,dict(signature=key,rows=results))
        # Contract check: same full strings, single vs batched score.
        q='\n\nHuman: How do I sort a Python list?\n\nAssistant:'
        answers=['Use sorted(my_list) to return a sorted copy.','I do not know.','']
        batch,_=scorer.score([q]*3,answers);single=[scorer.score([q],[x])[0][0] for x in answers]
        error=max(abs(x-y) for x,y in zip(batch,single))
        if error>1e-3:raise ValueError(f'Reward batch invariance failed: {error}')
        atomic(dest/f'controls-{name}.json',dict(batch=batch,single=single,max_error=error,model_revision=pin['revision'],raw_logits=True,limit=scorer.limit))
        del scorer;torch.cuda.empty_cache();print('scored',name,flush=True)
    totals={n:[] for n in names}
    for n in names:
        for p in dest.glob(f'shard*-batch*-{n}.json'):totals[n]+=json.loads(p.read_text())['rows']
    atomic(dest/'summary.json',dict(counts={n:len(v) for n,v in totals.items()},overflow={n:sum(r['overflow'] for r in v) for n,v in totals.items()},
        complete=True,updated_unix=time.time()))
if __name__=='__main__':main()
