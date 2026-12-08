"""Shared contracts; outputs stay in new experiment or model-specific runs/."""
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RUNS = HERE / 'runs'
MODEL_ROOT = HERE.parent
RUN_ROOTS = (RUNS, MODEL_ROOT / 'phobert' / 'runs', MODEL_ROOT / 'qwen' / 'runs')
LABELS = ('B_BEFORE_A', 'A_BEFORE_B')  # identical to original PhoBERT 0/1


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, obj):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)


def read_rows(path):
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def write_rows(path, rows):
    with Path(path).open('x', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def new_run(path):
    path = Path(path).resolve()
    if not any(root.resolve() in path.parents for root in RUN_ROOTS):
        raise ValueError('Output must be a NEW directory below one of: ' + ', '.join(map(str, RUN_ROOTS)))
    path.mkdir(parents=True, exist_ok=False)
    return path


def mask_time(text):
    # All Unicode decimal digits, also ages/day/month/ranges/decimals. <mask>
    # stays identical across encoders and LLMs. Roman-number dates also hidden.
    text = re.sub(r'\d+(?:[.,]\d+)*', '<mask>', str(text))
    text = re.sub(r'(?i)(thế\s+kỷ|thế\s+kỉ)\s+[IVXLCDM]+\b', r'\1 <mask>', text)
    return ' '.join(text.split())


def seed_all(seed):
    random.seed(seed)
    import numpy as np
    import torch
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def environment():
    packages = {}
    for name in ('torch', 'transformers', 'datasets', 'peft', 'bitsandbytes', 'accelerate'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    result = dict(python=platform.python_version(), packages=packages,
                  free_disk_gib=round(shutil.disk_usage(HERE).free / 2**30, 2))
    try:
        import torch
        result['cuda'] = torch.cuda.is_available()
        if result['cuda']:
            free, total = torch.cuda.mem_get_info()
            result.update(gpu=torch.cuda.get_device_name(), free_vram_gib=free / 2**30,
                          total_vram_gib=total / 2**30)
    except ImportError:
        result['cuda'] = False
    return result


def configure_cache(out):
    # No cache writes into any pre-existing model directory.
    cache = str(out / 'cache')
    os.environ['HF_HOME'] = cache
    os.environ['HF_DATASETS_CACHE'] = str(out / 'cache' / 'datasets')
    os.environ['HF_HUB_CACHE'] = str(out / 'cache' / 'hub')
    return cache


def dataset(path):
    path = Path(path).resolve()
    manifest = read_json(path / 'manifest.json')
    for name, sha in manifest['artifacts'].items():
        if digest(path / name) != sha:
            raise ValueError(f'Dataset artifact changed: {name}')
    return path, digest(path / 'manifest.json'), manifest


def save_config(out, args, extra=None):
    values = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    values.update(extra or {})
    values['environment'] = environment()
    write_json(out / 'config.json', values)


def prediction_meta(out, data, fingerprint, args, extra=None):
    save_config(out, args, dict(dataset=str(data), dataset_sha256=fingerprint, **(extra or {})))


def parse_prediction(raw):
    """Accept exactly one JSON object, optionally fenced. Never extract reasoning labels."""
    raw = raw.strip()
    if raw.startswith('```') and raw.endswith('```'):
        raw = re.sub(r'^```(?:json)?\s*', '', raw, flags=re.I)[:-3].strip()
    try:
        obj = json.loads(raw)
        label = obj['label']
        if label not in (*LABELS, 'UNCERTAIN'):
            raise ValueError('unknown label')
        return label, None
    except (ValueError, TypeError, KeyError):
        return 'UNCERTAIN', 'invalid_json_or_label'
