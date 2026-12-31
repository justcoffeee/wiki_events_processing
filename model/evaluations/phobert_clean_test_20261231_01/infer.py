"""Score the four saved PhoBERT checkpoints on held-out people it never saw.

No training. Source runs are opened read-only; outputs go to this directory.

  python -X utf8 infer.py prepare            # choose clean people and pairs
  python -X utf8 infer.py check              # reproduce the saved validation accuracy
  python -X utf8 infer.py run [--limit N]    # predict with every checkpoint
"""
import argparse
import csv
import importlib.util
import json
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
QFT = ROOT / 'model/qwen/fine_tune/runs/sft_lora_4epochs_20261024_01'
PHO = ROOT / 'model/phobert'
CHECKPOINTS = {1: 6250, 2: 12500, 3: 18750, 4: 25000}
EPOCHS = list(CHECKPOINTS)
DB = QFT / 'data/dataset.sqlite3'


def load(name, path):
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_json(name, value):
    (HERE / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def database():
    return sqlite3.connect(f'file:{DB.as_posix()}?mode=ro', uri=True)


def pairs_of(person_ids):
    """Yield (pair_id, person_id, event_a, event_b) for the chosen people."""
    keep = set(person_ids)
    with database() as db:
        for row in db.execute('SELECT pair_id,person_id,event_a,event_b FROM pairs ORDER BY pair_id'):
            if row[1] in keep:
                yield row


def prepare():
    mask_all = load('zero_storage', ROOT / 'model/qwen/zero_shot/storage.py').mask_time
    native = load('order_events', PHO / 'order_events.py').mask_time
    # Every sentence PhoBERT was trained on, or validated on for checkpoint choice.
    seen = set()
    for name in ('pairs_train.csv', 'pairs_val.csv'):
        for row in read_csv(PHO / name):
            seen.update(mask_all(row[k]).casefold() for k in ('text1', 'text2'))
    source = read_csv(ROOT / 'data process/data_ai.csv')
    by_person = {}
    for row in source:
        by_person.setdefault(row['Nhân vật'], []).append(row['Sự kiện'])
    counts, clean = Counter(), []
    with database() as db:
        for pid, name in db.execute("SELECT person_id,name FROM persons WHERE split='test' ORDER BY person_id"):
            counts['test_people'] += 1
            # A person used by PhoBERT necessarily has sentences in `seen`.
            texts = by_person[name]
            if any(mask_all(t).casefold() in seen or mask_all(native(t)).casefold() in seen for t in texts):
                counts['excluded_seen_sentence'] += 1
            else:
                clean.append(pid)
    chosen = list(pairs_of(clean))
    with_pairs = {r[1] for r in chosen}
    counts.update(clean_people=len(clean), clean_people_with_pairs=len(with_pairs), clean_pairs=len(chosen))
    write_json('clean_people.json', dict(
        rule='Shared 15% test split minus every person with any sentence (all digits masked, case-folded) '
             'present in PhoBERT pairs_train.csv or pairs_val.csv',
        counts=dict(counts), person_ids=clean))
    print(dict(counts))


def predictor(epoch):
    module = load('order_events', PHO / 'order_events.py')
    tok, model, device = module._load(PHO / 'order_model' / f'checkpoint-{CHECKPOINTS[epoch]}')
    def predict(a, b):
        # Similar lengths together: less padding, same result.
        order = sorted(range(len(a)), key=lambda i: len(a[i]) + len(b[i]))
        probs = module._pair_prob(tok, model, device, [a[i] for i in order], [b[i] for i in order], batch=128)
        out = [0.0] * len(a)
        for i, p in zip(order, probs):
            out[i] = p
        return out
    return predict, tok, module


def check():
    rows = read_csv(PHO / 'pairs_val.csv')
    state = json.loads((PHO / 'order_model/checkpoint-25000/trainer_state.json').read_text(encoding='utf-8'))
    saved = {round(e['epoch']): e['eval_accuracy'] for e in state['log_history'] if 'eval_accuracy' in e}
    report = {}
    for epoch in EPOCHS:
        start = time.time()
        predict, _, _ = predictor(epoch)
        p = predict([r['text1'] for r in rows], [r['text2'] for r in rows])
        acc = sum((x > .5) == (r['label'] == '1') for x, r in zip(p, rows)) / len(rows)
        report[epoch] = dict(pairs=len(rows), reproduced_accuracy=acc, trainer_state_accuracy=saved[epoch])
        print(epoch, report[epoch], f'{time.time() - start:.0f}s', flush=True)
    write_json('validation_check.json', report)


def run(limit):
    native = load('order_events', PHO / 'order_events.py').mask_time
    people = json.loads((HERE / 'clean_people.json').read_text(encoding='utf-8'))['person_ids']
    chosen = list(pairs_of(people))[:limit]
    with database() as db:
        events = {r[0]: r[1:] for r in db.execute('SELECT event_id,text,year,source_row FROM events')}
    source = {i: r['Sự kiện'] for i, r in enumerate(read_csv(ROOT / 'data process/data_ai.csv'), 2)}
    variants = {'all_digits': lambda e: events[e][0], 'native_mask': lambda e: native(source[events[e][2]])}
    for epoch in EPOCHS:
        predict, tok, module = predictor(epoch)
        for variant, text in variants.items():
            start = time.time()
            a, b = [text(r[2]) for r in chosen], [text(r[3]) for r in chosen]
            probs = predict(a, b)
            suffix = '_smoke' if limit else ''
            with (HERE / f'epoch_{epoch}_{variant}{suffix}_predictions.csv').open('w', encoding='utf-8', newline='') as f:
                out = csv.writer(f)
                out.writerow(['pair_id', 'person_id', 'event_a', 'event_b', 'predicted', 'gold', 'probability_a_before_b'])
                for (pair, person, ea, eb), p in zip(chosen, probs):
                    gold = 'A_BEFORE_B' if events[ea][1] < events[eb][1] else 'B_BEFORE_A'
                    out.writerow([pair, person, ea, eb, 'A_BEFORE_B' if p > .5 else 'B_BEFORE_A', gold, p])
            print(epoch, variant, len(chosen), f'{time.time() - start:.0f}s', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('step', choices=('prepare', 'check', 'run'))
    parser.add_argument('--limit', type=int)
    parser.add_argument('--epochs', type=int, nargs='+', choices=EPOCHS, default=EPOCHS)
    args = parser.parse_args()
    EPOCHS = args.epochs
    run(args.limit) if args.step == 'run' else globals()[args.step]()
