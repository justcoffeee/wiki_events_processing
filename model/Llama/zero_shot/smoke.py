"""Synthetic-only preflight for the exact-label decoder, no dataset inspection."""
import json
from pathlib import Path
from inference import LabelDecoder

MODEL = Path(__file__).resolve().parent / 'runs/all_data_20261026_01/model'

if __name__ == '__main__':
    decoder = LabelDecoder(MODEL, max_input_tokens=2048)
    check = decoder.validate_prefix_cache()
    samples = [('Ông bắt đầu học.', 'Ông tốt nghiệp.'),
               ('Bà thành lập công ty.', 'Bà nghỉ hưu.')]
    predictions = decoder.infer(samples)
    assert len(predictions) == len(samples)
    assert all(p['label'] in decoder.label_ids for p in predictions)
    print(json.dumps({'cache_check': check, 'synthetic_predictions': predictions},
                     ensure_ascii=False), flush=True)
