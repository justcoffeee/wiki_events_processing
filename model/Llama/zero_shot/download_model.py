"""Download only the selected public 1.1B chat checkpoint into this run."""
from pathlib import Path
import shutil
from huggingface_hub import snapshot_download

HERE = Path(__file__).resolve().parent
RUN = HERE / 'runs' / 'all_data_20261026_01'
MODEL_ID = 'TinyLlama/TinyLlama-1.1B-Chat-v1.0'
REVISION = 'fe8a4ea1ffedaf415f4da2f062534de366a451e6'

if __name__ == '__main__':
    target = RUN / 'model'
    if target.exists() and (target / 'model.safetensors').exists():
        raise FileExistsError('Model weights already present; refusing to download again')
    if shutil.disk_usage(RUN).free < 8 * 2**30:
        raise RuntimeError('Need at least 8 GiB free disk before model download')
    snapshot_download(
        repo_id=MODEL_ID,
        revision=REVISION,
        local_dir=target,
        allow_patterns=[
            'config.json', 'generation_config.json', 'model.safetensors',
            'special_tokens_map.json', 'tokenizer.json', 'tokenizer.model',
            'tokenizer_config.json', 'README.md', 'LICENSE*',
        ],
        max_workers=2,
    )
    assert (target / 'model.safetensors').is_file()
    print(f'Download complete: {MODEL_ID}@{REVISION} -> {target}', flush=True)
