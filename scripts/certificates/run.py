"""Restartable multi-GPU task driver. Completes weights, then audits/plots."""
import argparse,importlib.metadata,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.certificates.common import atomic,sha

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True)
    ap.add_argument('--gpus',type=int,default=2,help='Number of visible GPUs to use; keep fixed when resuming')
    ap.add_argument('--gpu-ids',help='Comma-separated physical device slots; logical shard count stays --gpus')
    a=ap.parse_args()
    if a.gpus<1:ap.error('--gpus must be positive')
    devices=[int(x) for x in a.gpu_ids.split(',')] if a.gpu_ids else list(range(a.gpus))
    if not devices or len(set(devices))!=len(devices):ap.error('GPU IDs must be unique')
    c=json.loads((ROOT/a.config).read_text());out=ROOT/'results/certificates'/c['task'];out.mkdir(parents=True,exist_ok=True)
    if c['status']!='ready':raise ValueError('Task not ready; consult dedicated plan')
    for manifest in (ROOT/'runs/certificates'/c['task']).glob('w*/manifest-shard*.json'):
        if json.loads(manifest.read_text())['shards']!=a.gpus:
            raise ValueError(f'GPU count differs from frozen shard count: {manifest}')
    generator=c.get('generator','scripts/certificates/generate.py')
    commands={str(w):[[sys.executable,generator,'--config',a.config,'--weight',str(w),
                         '--shard',str(g),'--shards',str(a.gpus)] for g in range(a.gpus)] for w in c['weights']}
    stamp=str(time.time_ns());frozen=out/'launches'/stamp;frozen.mkdir(parents=True)
    sources=list((ROOT/'scripts/certificates').glob('*.py'))+[ROOT/'harness/gemma_product.py',ROOT/'harness/gsm_rewards.py',ROOT/'harness/objective_certificate.py',ROOT/'harness/regularised_objective.py',ROOT/a.config,ROOT/'experiments/certificates/PROTOCOL.md']
    if ROOT/generator not in sources:sources.append(ROOT/generator)
    for p in sources:
        dest=frozen/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(p.read_bytes())
    atomic(frozen/'execution.json',dict(commands=commands,command=sys.argv,
        git_revision='anonymous-release',
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources},
        packages=sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions()),
        hardware=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],text=True)))
    def status(stage,**kw):atomic(out/'status.json',dict(stage=stage,updated_unix=time.time(),**kw))
    try:
        for w in c['weights']:
            status('generation',weight=w,physical_gpu_ids=devices,logical_shards=a.gpus)
            jobs={};pending=list(enumerate(commands[str(w)]));available=list(devices)
            try:
                while pending or jobs:
                    while pending and available:
                        gpu=available.pop(0);shard,cmd=pending.pop(0)
                        log=(out/f'w{w:g}-gpu{shard}.log').open('a',buffering=1)
                        env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'HF_HUB_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false'}
                        p=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                        jobs[gpu]=(p,log)
                    for gpu,(p,log) in list(jobs.items()):
                        rc=p.poll()
                        if rc is not None:
                            log.close();del jobs[gpu];available.append(gpu)
                            if rc:raise RuntimeError(f'Generation failed at weight {w}; inspect GPU logs')
                    if jobs:time.sleep(5)
            finally:
                for p,log in jobs.values():
                    if p.poll() is None:p.terminate();p.wait()
                    log.close()
        status('analysis')
        analyser=c.get('analyser','scripts/certificates/analyse.py')
        subprocess.run([sys.executable,analyser,'--config',a.config],cwd=ROOT,check=True)
        status('complete')
    except BaseException as e:
        status('failed',error=str(e));raise
if __name__=='__main__':main()
