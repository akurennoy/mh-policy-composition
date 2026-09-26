"""Retrain cap-1024 correctness and binary-brevity specialists, then evaluate."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/llm-regularised'
OUT = ROOT / 'results/llm-regularised-binary1024'
POOL = RUN / 'binary1024-training-candidates'
NAMES = {r: f'binary1024-{r}-beta0.1-r16' for r in ['correct', 'short256']}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    state = dict(started_unix=time.time(), cap=1024, threshold=256,
                 reward='int(generated_token_count < 256), including EOS; independent of correctness',
                 training_prompts=4000, samples_per_prompt=4, validation_prompts=128,
                 beta=.1, rank=16, lr=5e-6, epochs=1, batch=4, accumulation=8,
                 official_test_accessed=False)

    def save(**updates):
        state.update(updates, updated_unix=time.time())
        (OUT / 'status.json').write_text(json.dumps(state, indent=2) + '\n')
        print(json.dumps(updates), flush=True)

    def stage(name, commands):
        save(stage=name)
        jobs = []
        try:
            for gpu, args in commands:
                log = (OUT / f'{name}-gpu{gpu}.log').open('a', buffering=1)
                env = {**os.environ, 'CUDA_VISIBLE_DEVICES':str(gpu), 'HF_HUB_OFFLINE':'1',
                       'TOKENIZERS_PARALLELISM':'false'}
                p = subprocess.Popen([sys.executable, *args], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                jobs.append((p, log, gpu))
            while any(p.poll() is None for p, _, _ in jobs):
                if any(p.poll() not in (None, 0) for p, _, _ in jobs):
                    raise RuntimeError(f'{name} failed; see stage logs')
                time.sleep(5)
            if any(p.returncode for p, _, _ in jobs):
                raise RuntimeError(f'{name} failed; see stage logs')
        finally:
            for p, log, _ in jobs:
                if p.poll() is None:
                    p.terminate(); p.wait()
                log.close()

    try:
        save(stage='preparing', source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        commands = []
        for gpu in [0, 1]:
            manifest = POOL / f'manifest-{gpu:02d}.json'
            if manifest.exists() and json.loads(manifest.read_text()).get('status') == 'complete':
                continue
            commands.append((gpu, ['scripts/llm_regularised_candidates.py', '--split', 'specialist-training',
                '--cap', '1024', '--batch', '128', '--samples', '4', '--shard', str(gpu), '--shards', '2',
                '--run-name', POOL.name]))
        stage('generation', commands)
        from llm_regularised_train import preferences
        from harness.gsm_rewards import rewards
        raw = [json.loads(s) for p in sorted(POOL.glob('shard-*.jsonl')) for s in p.read_text().splitlines()]
        expected = {json.loads(s)['prompt_id'] for s in (ROOT/'data/llm-regularised/specialist-training.jsonl').read_text().splitlines()}
        assert {(r['prompt_id'], r['sample']) for r in raw} == {(p,s) for p in expected for s in range(4)}
        assert len(raw) == 16000
        for r in raw:
            assert r['metrics'] == rewards(r['text'], r['gold'], r['token_ids'], 1024, r['termination'])
        counts = {r: preferences(POOL, r, 20260915, 10000)[1] for r in NAMES}
        save(preference_counts=counts, training_candidates_verified=len(raw))
        if any(c['selected_pairs'] == 0 for c in counts.values()):
            raise RuntimeError('No informative preferences for a specialist')
        commands = []
        for gpu, reward in enumerate(NAMES):
            directory = RUN / 'training' / NAMES[reward]
            if (directory/'complete.json').exists():
                continue
            args = ['scripts/llm_regularised_train.py', '--candidates', str(POOL), '--reward', reward,
                    '--batch', '4', '--accumulation', '8', '--run-name', NAMES[reward]]
            checkpoints = sorted(directory.glob('step-*/training_state.pt'), key=lambda p:int(p.parent.name.split('-')[1]))
            if checkpoints:
                args += ['--resume', str(checkpoints[-1].parent)]
            commands.append((gpu, args))
        stage('training', commands)
        commands = []
        for gpu, reward in enumerate(NAMES):
            folder = RUN / f'binary1024-validation-{reward}'
            manifest = folder / 'manifest-00.json'
            if manifest.exists() and json.loads(manifest.read_text()).get('status') == 'complete':
                continue
            commands.append((gpu, ['scripts/llm_regularised_candidates.py', '--split', 'validation',
                '--cap', '1024', '--batch', '128', '--samples', '4', '--limit', '128',
                '--adapter', str(RUN/'training'/NAMES[reward]/'adapter'), '--run-name', folder.name]))
        stage('validation', commands)
        stage('analysis', [(0, ['scripts/llm_regularised_binary_report.py'])])
        save(stage='complete', report=str(OUT/'REPORT.md'))
    except Exception as exc:
        save(stage='failed', error=str(exc))
        raise


if __name__ == '__main__':
    sys.path.insert(0, str(ROOT))
    main()
