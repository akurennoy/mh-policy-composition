"""Update completed pilot acceptance without rerunning fitted-objective bootstraps."""
import hashlib
import json
from pathlib import Path
import sys
from llm_regularised_paired_analysis import ROOT,RUN,OUT,read_records,acceptance_summary


def main():
    ids=[json.loads(s)['prompt_id'] for s in (ROOT/'data/llm-regularised/pilot.jsonl').read_text().splitlines()]
    records,audit=read_records(RUN/'estimator-pilot-continuous-cap1024-w0.5',ids,256)
    acceptance=acceptance_summary(records)
    label='pilot16-integrated-fit256'
    p=OUT/label/'summary.json'
    summary=json.loads(p.read_text());summary['acceptance']=acceptance
    p.write_text(json.dumps(summary,indent=2)+'\n')
    p=OUT/'paired-results.json';summaries=json.loads(p.read_text())
    for s in summaries:
        if s['label']==label:s['acceptance']=acceptance
    p.write_text(json.dumps(summaries,indent=2)+'\n')
    sources=[Path(__file__),ROOT/'scripts/llm_regularised_paired_analysis.py',ROOT/'harness/regularised_objective.py']
    (OUT/label/'acceptance-provenance.json').write_text(json.dumps(dict(command=sys.argv,
        raw_records=audit,source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}),indent=2)+'\n')
    for i in [7,15]:
        print(i+1,acceptance['cumulative'][i],acceptance['cumulative_lower'][i],acceptance['cumulative_upper'][i],
              sum(acceptance['accepted_per_step'][:i+1]),sum(acceptance['attempted_per_step'][:i+1]))


if __name__=='__main__':main()
