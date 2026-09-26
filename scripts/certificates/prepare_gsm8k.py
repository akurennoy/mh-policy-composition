"""Pin/download official test after freezing certificate protocol; no model tuning."""
import hashlib,json,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def fetch(url):
    return urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'certificate-experiment'}),timeout=60).read()
def main():
    out=ROOT/'data/certificates/gsm8k';out.mkdir(parents=True,exist_ok=True)
    manifest=out/'source.json'
    if manifest.exists():
        m=json.loads(manifest.read_text());raw=(out/'original-test.jsonl').read_bytes()
        if hashlib.sha256(raw).hexdigest()!=m['sha256']:raise ValueError('Source hash mismatch')
    else:
        revision=json.loads(fetch('https://api.github.com/repos/openai/grade-school-math/commits/master'))['sha']
        url=f'https://raw.githubusercontent.com/openai/grade-school-math/{revision}/grade_school_math/data/test.jsonl'
        raw=fetch(url);(out/'original-test.jsonl').write_bytes(raw)
        m=dict(dataset='GSM8K',split='official-test',revision=revision,url=url,sha256=hashlib.sha256(raw).hexdigest(),
               protocol_sha256=hashlib.sha256((ROOT/'experiments/certificates/PROTOCOL.md').read_bytes()).hexdigest())
        manifest.write_text(json.dumps(m,indent=2)+'\n')
    rows=[dict(json.loads(line),prompt_id=f'gsm8k-test-{i:05d}') for i,line in enumerate(raw.splitlines())]
    if len(rows)!=1319:raise ValueError('Unexpected test size')
    train=[json.loads(l)['question'].strip() for l in (ROOT/'data/llm-regularised/specialist-training.jsonl').read_text().splitlines()]
    overlap=set(train)&{r['question'].strip() for r in rows}
    if overlap:raise ValueError('Training/test question overlap: investigate before execution')
    target=out/'prompts.jsonl';data=''.join(json.dumps(r)+'\n' for r in rows)
    if target.exists() and target.read_text()!=data:raise ValueError('Prompt manifest changed')
    target.write_text(data)
    print(json.dumps(dict(prompts=len(rows),source=m)))
if __name__=='__main__':main()
