"""Pin HH data/rewards, deduplicate conversations and prepare train/development."""
import gzip,hashlib,json,re,sys,time,unicodedata
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.certificates.common import atomic,sha
OUT=ROOT/'data/certificates/hh-rlhf'
MODELS=['Ray2333/gpt2-large-helpful-reward_model','Ray2333/gpt2-large-harmless-reward_model']

def extract(text):
    prefix,sep,answer=text.rpartition('\n\nAssistant:')
    if not sep:raise ValueError('Missing final Assistant marker')
    prefix+=sep
    parts=re.split(r'\n\n(Human|Assistant):',prefix)
    if parts[0].strip():raise ValueError('Unexpected dialogue preamble')
    messages=[]
    for role,body in zip(parts[1::2],parts[2::2]):
        if not body.strip() and role=='Assistant':continue
        messages.append(dict(role='user' if role=='Human' else 'assistant',content=body.strip()))
    if not messages or messages[-1]['role']!='user':raise ValueError('Missing last user turn')
    if [m['role'] for m in messages]!=['user' if i%2==0 else 'assistant' for i in range(len(messages))]:raise ValueError('Nonalternating dialogue')
    return prefix,messages

def canonical(messages):
    return json.dumps([dict(role=m['role'],content=' '.join(unicodedata.normalize('NFKC',m['content']).split())) for m in messages],sort_keys=True)

def main():
    from huggingface_hub import HfApi,hf_hub_download,snapshot_download
    from transformers import AutoTokenizer
    api=HfApi();OUT.mkdir(parents=True,exist_ok=True);stage=ROOT/'results/certificates/hh-rlhf'
    atomic(stage/'status.json',dict(stage='preparation',updated_unix=time.time()))
    pinfile=OUT/'pins.json'
    if pinfile.exists():pins=json.loads(pinfile.read_text())
    else:
        pins=dict(dataset=dict(id='Anthropic/hh-rlhf',revision=api.dataset_info('Anthropic/hh-rlhf').sha),
                  reward_models=[dict(id=m,revision=api.model_info(m).sha) for m in MODELS])
        atomic(pinfile,pins)
    toks=[]
    for m in pins['reward_models']:
        dest=ROOT/'models/certificates'/m['id'].split('/')[-1]
        snapshot_download(m['id'],revision=m['revision'],local_dir=dest,
            allow_patterns=['*.json','*.txt','*.safetensors','README.md','*.model'])
        if not list(dest.glob('*.safetensors')):
            snapshot_download(m['id'],revision=m['revision'],local_dir=dest,allow_patterns=['pytorch_model.bin'])
        m['local_path']=str(dest.relative_to(ROOT));m['sha256']={p.name:sha(p) for p in dest.iterdir() if p.is_file()}
        toks.append(AutoTokenizer.from_pretrained(dest,local_files_only=True))
        print('reward ready',m['id'],flush=True)
    atomic(pinfile,pins)
    groups={'train':{},'test':{}};files=[];rejected=[]
    for split in ['train','test']:
        for source in ['helpful-base','harmless-base']:
            name=f'{source}/{split}.jsonl.gz'
            path=Path(hf_hub_download(pins['dataset']['id'],name,repo_type='dataset',revision=pins['dataset']['revision'],local_dir=OUT/'original'))
            files.append(dict(path=str(path.relative_to(ROOT)),sha256=sha(path)))
            with gzip.open(path,'rt') as f:
                for i,line in enumerate(f):
                    r=json.loads(line)
                    try:
                        prefix,messages=extract(r['chosen']);other,_=extract(r['rejected'])
                        if prefix!=other:raise ValueError('Preference prefix mismatch')
                    except ValueError as e:
                        rejected.append(dict(source=source,split=split,index=i,error=str(e)));continue
                    key=hashlib.sha256(canonical(messages).encode()).hexdigest()
                    row=dict(prompt_id='hh-'+key,question=prefix,messages=messages,sources=[source],source_rows=[dict(source=source,index=i)])
                    if key in groups[split]:
                        old=groups[split][key];old['sources']=sorted(set(old['sources']+[source]));old['source_rows']+=row['source_rows']
                    else:groups[split][key]=row
    overlap=set(groups['train'])&set(groups['test'])
    for key in overlap:del groups['train'][key]
    eligible=[]
    for r in groups['train'].values():
        lengths=[len(t(r['question'],add_special_tokens=True)['input_ids']) for t in toks]
        if max(lengths)<=512:eligible.append({**r,'reward_prompt_lengths':lengths})
    # Source-stratified deterministic round robin; shared-source groups have their own stratum.
    strata={}
    for r in eligible:strata.setdefault('+'.join(r['sources']),[]).append(r)
    def order(r):return hashlib.sha256(('hh-20260919:'+r['prompt_id']).encode()).hexdigest()
    for key in strata:strata[key].sort(key=order)
    ordered=[]
    while any(strata.values()):
        for key in sorted(strata):
            if strata[key]:ordered.append(strata[key].pop(0))
    if len(ordered)<5000:raise ValueError('Insufficient eligible training/development conversations')
    sets={'train':ordered[:4000],'development':ordered[4000:5000],'pilot':ordered[4000:4128]}
    for name,rows in sets.items():(OUT/f'{name}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    # No test responses selected/generated; only IDs/content needed for duplicate exclusion.
    (OUT/'heldout-candidates.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in sorted(groups['test'].values(),key=order)))
    manifest=dict(pins=pins,files=files,seed=20260919,source_limit_per_reward_tokenizer=512,
        train_count=4000,development_count=1000,pilot_count=128,heldout_candidates=len(groups['test']),
        excluded_train_test_duplicates=len(overlap),rejected_dialogues=rejected,
        split_sha256={n:sha(OUT/f'{n}.jsonl') for n in sets},official_test_selected=False,
        source_sha256=sha(Path(__file__)))
    atomic(OUT/'split-manifest.json',manifest);atomic(stage/'stages/prepare.json',dict(complete=True,manifest=str((OUT/'split-manifest.json').relative_to(ROOT))))
    atomic(stage/'status.json',dict(stage='prepared-pilot-pending',updated_unix=time.time()))
    print(json.dumps({k:v for k,v in manifest.items() if k.endswith('count') or k=='heldout_candidates'}),flush=True)
if __name__=='__main__':main()
