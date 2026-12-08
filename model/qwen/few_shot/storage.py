"""Read-only reuse of the existing full-data pair storage and metrics."""
import importlib.util
from pathlib import Path

_path = Path(__file__).resolve().parent.parent / 'zero_shot/storage.py'
_spec = importlib.util.spec_from_file_location('shared_pair_storage', _path)
_shared = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_shared)
globals().update({name: value for name, value in vars(_shared).items() if not name.startswith('_')})

_original_write_json = _shared.write_json


def _write_few_shot_json(path, value):
    if Path(path).name == 'data_info.json':
        value['metric_scope'] = 'few-shot inference on all source data; NOT an independent held-out test'
    return _original_write_json(path, value)


_shared.write_json = _write_few_shot_json
