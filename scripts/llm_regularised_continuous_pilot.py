"""Conditional controls and full-support validation pilot for selected specialists."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/llm-regularised'
OUT=ROOT/'results/llm-regularised-continuous1024-pilot'
POOL=RUN/'estimator-pilot-continuous-cap1024-w0.5'
CORRECT=RUN/'training/binary1024-correct-beta0.1-r16'
SHORT=RUN/'training/brevity1024-short-beta0.1-r16'


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--benchmark-only',action='store_true')
    ap.add_argument('--fit-size',type=int,choices=[256,512,1024,2048],default=256)
    args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    quality_file=ROOT/'results/llm-regularised-selected-validation1024/summary.json'
    if not quality_file.exists():quality_file=ROOT/'results/llm-regularised-brevity-variants1024/summary.json'
    quality=json.loads(quality_file.read_text())
    contrast=next(r for r in quality['contrasts'] if r['policy']=='continuous' and r['baseline']=='accuracy')
    if not contrast['accuracy_length_tradeoff_supported']:
        raise RuntimeError('Continuous versus accuracy trade-off is not established; do not advance conditionally')
    state=dict(stage='preparing',started_unix=time.time(),quality_source=str(quality_file),quality_contrast=contrast,cap=1024,
        weights=[.5,.5],replications=4,prompts=16,blocks=32,n_max=16,fit_size=args.fit_size,
        delta_min=.05,primary_iteration=8,official_test_accessed=False,
        purpose='Validation pilot only; confirmatory design requires precision and fitting-sensitivity assessment')
    def save(**updates):
        state.update(updates,updated_unix=time.time())
        (OUT/'status.json').write_text(json.dumps(state,indent=2)+'\n');print(json.dumps(updates),flush=True)
        with (OUT/'events.jsonl').open('a') as log:log.write(json.dumps(state)+'\n')
    def stage(name,commands):
        save(stage=name);jobs=[]
        try:
            for gpu,cmd in commands:
                log=(OUT/f'{name}-gpu{gpu}.log').open('a',buffering=1)
                env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'HF_HUB_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false'}
                p=subprocess.Popen([sys.executable,*cmd],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                jobs.append((p,log))
            while any(p.poll() is None for p,_ in jobs):
                if any(p.poll() not in (None,0) for p,_ in jobs):raise RuntimeError(f'{name} failed; inspect logs')
                time.sleep(5)
            if any(p.returncode for p,_ in jobs):raise RuntimeError(f'{name} failed; inspect logs')
        finally:
            for p,log in jobs:
                if p.poll() is None:p.terminate();p.wait()
                log.close()
    try:
        control=OUT/'decode-controls.json'
        if not control.exists() or json.loads(control.read_text()).get('status')!='controls_passed':
            stage('controls',[(0,['scripts/llm_regularised_decode_check.py','--cap','1024',
                '--correct-adapter',str(CORRECT/'adapter'),'--short-adapter',str(SHORT/'adapter'),'--out',str(control)])])
        assert json.loads(control.read_text())['status']=='controls_passed'
        commands=[]
        for gpu in [0,1]:
            cmd=['scripts/llm_regularised_pilot_rollouts.py','--fit-size',str(args.fit_size),
                '--cap','1024','--correct-training',str(CORRECT),'--short-training',str(SHORT),
                '--out',str(POOL),'--shard',str(gpu),'--shards','2']
            if args.benchmark_only:cmd+=['--max-batches','2']
            commands.append((gpu,cmd))
        stage('benchmark' if args.benchmark_only else 'pilot-generation',commands)
        if args.benchmark_only:
            timings=[json.loads(s) for p in POOL.glob('timing-shard*.jsonl') for s in p.read_text().splitlines()]
            seconds=[r['batch_seconds'] for r in timings]
            total_rollouts=16*4*(args.fit_size+32*17)
            estimate=dict(observed_batches=len(seconds),mean_batch_seconds=sum(seconds)/len(seconds),
                total_required_rollouts=total_rollouts,
                estimated_two_gpu_generation_hours=total_rollouts/128*(sum(seconds)/len(seconds))/2/3600,
                note='Planning estimate from a few validation fitting batches; response lengths vary by prompt. Benchmark records remain part of their disjoint fitting pools.')
            (OUT/'benchmark.json').write_text(json.dumps(estimate,indent=2)+'\n')
            save(stage='benchmark_complete',benchmark=estimate);return
        stage('analysis',[(0,['scripts/llm_regularised_pilot_analyse.py','--folder',str(POOL),
            '--fit-size',str(args.fit_size),'--bootstrap','200','--delta-min','.05','--out',str(OUT/f'fit-{args.fit_size}')])])
        summary=json.loads((OUT/f'fit-{args.fit_size}/summary.json').read_text())
        save(stage='pilot_complete',precision_target_met=summary['precision_target_met'],
             primary=summary['primary'],fitting_sensitivity=summary['fitting_sensitivity'])
    except Exception as exc:
        save(stage='failed',error=str(exc));raise


if __name__=='__main__':main()
