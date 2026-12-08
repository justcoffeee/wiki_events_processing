"""Read-only adapter to original order_events.py. Never invokes its prepare/eval."""
import importlib.util
import os
import sys
from common import (HERE, LABELS, configure_cache, dataset, digest, new_run,
                    prediction_meta, read_json, read_rows, save_config, seed_all, write_rows)

ORIGINAL_SCRIPT = HERE.parent / 'phobert' / 'order_events.py'


def original():
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location('reference_order_events', ORIGINAL_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def valid_rows(tok, rows, max_length):
    enc = tok([r['text1'] for r in rows], [r['text2'] for r in rows], truncation=False, verbose=False)
    return [len(ids) <= max_length for ids in enc['input_ids']]


def train(args):
    # Original implementation has a fixed Trainer seed=42. Enforce, don't pretend
    # that passing another seed affects that trainer.
    if args.seed != 42:
        raise ValueError('Original PhoBERT trainer fixes seed=42; use --seed 42')
    data, sha, _ = dataset(args.dataset)
    out = new_run(args.out)
    configure_cache(out)
    if not args.allow_download:
        os.environ['HF_HUB_OFFLINE'] = '1'
    seed_all(args.seed)
    module = original()
    module.PAIRS_TRAIN = data/'train_pairs.csv'
    module.PAIRS_VAL = data/'validation_pairs.csv'
    module.MODEL_DIR = out/'checkpoint'
    module.BASE_MODEL = args.model_id
    module.MAX_LEN = args.max_length
    if args.max_length > 256:
        raise ValueError('Original PhoBERT supports max-length <= 256')
    tok = module._load_tok(args.model_id)
    for split in ('train', 'validation'):
        rows = read_rows(data/f'{split}_pairs.jsonl')
        for start in range(0, len(rows), 256):
            if not all(valid_rows(tok, rows[start:start+256], args.max_length)):
                raise ValueError('PhoBERT context overflow: prepare a new shared dataset with --max-event-chars; no silent truncation')
    save_config(out, args, dict(dataset_sha256=sha, model='PhoBERT', method='original_pipeline_new_split',
                               original_script_sha256=digest(ORIGINAL_SCRIPT)))
    module.cmd_train(epochs=args.epochs, batch=args.batch_size, lr=args.lr)


def predict(args):
    import torch
    from transformers import AutoModelForSequenceClassification
    data, sha, _ = dataset(args.dataset)
    parent_config = args.checkpoint.parent/'config.json'
    training = read_json(parent_config) if parent_config.exists() else {}
    compatible = training.get('cmd') == 'phobert-train' and training.get('dataset_sha256') == sha
    if not compatible and not args.reference_only:
        raise ValueError('Legacy/unknown checkpoint: --reference-only required (possible test contamination)')
    out = new_run(args.out)
    configure_cache(out)
    module = original()
    tok = module._load_tok(str(args.checkpoint))
    model = AutoModelForSequenceClassification.from_pretrained(str(args.checkpoint), local_files_only=True)
    device = 'cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    seed_all(args.seed)
    model.to(device).eval()
    if device == 'cuda':
        model.half()
    module.MAX_LEN = training.get('max_length', args.max_length)
    if module.MAX_LEN > 256:
        raise ValueError('Original PhoBERT supports max-length <= 256')
    prediction_meta(out, data, sha, args, dict(model='PhoBERT', model_id=training.get('model_id', str(args.checkpoint)), method='reference' if not compatible else 'original_pipeline_new_split',
                                             reference_only=not compatible, training_config=training))
    rows = read_rows(data/f'{args.split}_pairs.jsonl')
    predictions = []
    for start in range(0, len(rows), args.batch_size):
        batch = rows[start:start+args.batch_size]
        valid = []
        for row, ok in zip(batch, valid_rows(tok, batch, module.MAX_LEN)):
            if ok:
                valid.append(row)
            else:
                predictions.append(dict(pair_id=row['pair_id'], label='UNCERTAIN', error='context_overflow'))
        if valid:
            probabilities = module._pair_prob(tok, model, device, [r['text1'] for r in valid], [r['text2'] for r in valid], batch=args.batch_size)
            predictions.extend(dict(pair_id=r['pair_id'], label=LABELS[int(p > .5)], probability_a_before_b=p)
                               for r, p in zip(valid, probabilities))
    write_rows(out/'predictions.jsonl', predictions)
