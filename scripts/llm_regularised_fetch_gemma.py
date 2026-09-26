"""Download the authorised Google Gemma checkpoint at a pinned revision.

No alternate model families or automatic fallbacks are downloaded.
"""
import json
import time
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
MODEL = 'google/gemma-4-E2B-it'
OUT = ROOT / 'models' / 'llm-regularised' / 'gemma-4-E2B-it'
MANIFEST = ROOT / 'results' / 'llm-regularised-validation' / 'gemma-download.json'


def main():
    start = time.time()
    manifest = dict(model_id=MODEL, local_path=str(OUT), status='resolving_revision',
                    started_unix=start)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    def save():
        MANIFEST.write_text(json.dumps(manifest, indent=2) + '\n')
    save()
    try:
        info = HfApi().model_info(MODEL, revision='3e22461f65e89153144f8adb70e3b8c2cc9845a7', files_metadata=True)
        files = [f.rfilename for f in info.siblings
                 if '/' not in f.rfilename and (f.rfilename.endswith(('.json', '.safetensors', '.model', '.jinja', '.txt', '.md')) or f.rfilename == 'LICENSE')]
        if not any(f.endswith('.safetensors') for f in files):
            raise RuntimeError('No root safetensors weights in the selected repository')
        manifest.update(revision=info.sha, files=files,
                        expected_bytes=sum(f.size or 0 for f in info.siblings if f.rfilename in files),
                        status='downloading')
        save()
        print(json.dumps({k:manifest[k] for k in ['model_id','revision','expected_bytes','status']}), flush=True)
        snapshot_download(repo_id=MODEL, revision=info.sha, local_dir=OUT,
                          allow_patterns=files, max_workers=4)
        manifest.update(status='download_complete', elapsed_seconds=time.time()-start,
                        actual_bytes=sum((OUT/f).stat().st_size for f in files))
        save()
        print(json.dumps(manifest, indent=2))
    except Exception as exc:
        manifest.update(status='download_failed', error_type=type(exc).__name__,
                        http_status=getattr(getattr(exc, 'response', None), 'status_code', None),
                        elapsed_seconds=time.time()-start)
        save()
        print(json.dumps(manifest, indent=2))
        raise SystemExit(1) from None


if __name__ == '__main__':
    main()
