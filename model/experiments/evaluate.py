"""Strict shared evaluation. Abstentions are errors; ranking uses hard pair wins."""
import csv
from collections import defaultdict
from pathlib import Path
from common import LABELS, dataset, digest, new_run, read_json, read_rows, write_json, write_rows


def metrics(pairs, timelines, predictions):
    ids = {p['pair_id'] for p in pairs}
    pred = {}
    for row in predictions:
        key = row['pair_id']
        if key not in ids or key in pred:
            raise ValueError(f'Unknown/duplicate prediction: {key}')
        pred[key] = row
    tp, fp, fn = [0, 0], [0, 0], [0, 0]
    correct = missing = uncertain = parse_errors = inference_errors = context_overflows = 0
    wins, failures = defaultdict(lambda: defaultdict(float)), defaultdict(int)
    for p in pairs:
        row = pred.get(p['pair_id'], {})
        label = row.get('label', 'UNCERTAIN')
        error = row.get('error')
        missing += not bool(row)
        parse_errors += error == 'invalid_json_or_label'
        inference_errors += bool(error and error != 'invalid_json_or_label')
        context_overflows += error == 'context_overflow'
        q = LABELS.index(label) if label in LABELS and not error else -1
        y = p['label']
        correct += q == y
        if q == y:
            tp[y] += 1
        else:
            fn[y] += 1
            if q >= 0:
                fp[q] += 1
        if q < 0:
            uncertain += 1
            failures[p['person']] += 1
            wins[p['person']][p['a_id']] += .5
            wins[p['person']][p['b_id']] += .5
        else:
            wins[p['person']][p['a_id'] if q == 1 else p['b_id']] += 1
    rows = []
    for timeline in timelines:
        person, events = timeline['person'], timeline['events']
        order = sorted(events, key=lambda e: (-wins[person][e['event_id']], e['event_id']))
        years = [e['year'] for e in order]
        total = len(years) * (len(years) - 1) // 2
        concordant = sum(years[i] < years[j] for i in range(len(years)) for j in range(i+1, len(years)))
        tau = (2 * concordant - total) / total
        rows.append(dict(person=person, n_events=len(events), tau=tau,
                         exact=int(years == sorted(years)), failed_pairs=failures[person],
                         predicted_order=[e['event_id'] for e in order]))
    f1 = [2 * tp[k] / (2 * tp[k] + fp[k] + fn[k]) if 2*tp[k]+fp[k]+fn[k] else 0. for k in (0, 1)]
    n, nperson = len(pairs), len(rows)
    result = dict(n_pairs=n, n_persons=nperson, correct=correct,
                  accuracy=correct/n if n else None, macro_f1=sum(f1)/2,
                  kendall_tau=sum(r['tau'] for r in rows)/nperson if nperson else None,
                  exact_match=sum(r['exact'] for r in rows)/nperson if nperson else None,
                  missing=missing, uncertain_or_failed=uncertain, parse_errors=parse_errors,
                  inference_errors=inference_errors, persons_with_failed_pairs=sum(r['failed_pairs'] > 0 for r in rows),
                  context_overflows=context_overflows,
                  ranking_policy='hard wins; abstention=0.5; event-id tie break; all persons retained')
    return result, rows


def evaluate(args):
    data, sha, _ = dataset(args.dataset)
    run = Path(args.predictions).resolve().parent
    config = read_json(run / 'config.json')
    if config['dataset_sha256'] != sha or config['split'] != args.split:
        raise ValueError('Prediction dataset/split does not match evaluation')
    result, rows = metrics(read_rows(data/f'{args.split}_pairs.jsonl'),
                           read_rows(data/f'{args.split}_timelines.jsonl'), read_rows(args.predictions))
    out = new_run(args.out)
    result.update(model=config.get('model', config['cmd']), model_id=config.get('model_id'),
                  method=config.get('method', config['cmd']),
                  seed=config.get('training_config', {}).get('seed', config['seed']),
                  inference_seed=config['seed'], split=args.split,
                  dataset_sha256=sha, predictions_sha256=digest(args.predictions), run=str(run),
                  reference_only=config.get('reference_only', False), config=config)
    write_json(out/'metrics.json', result)
    write_rows(out/'persons.jsonl', rows)
    print({k:v for k,v in result.items() if k != 'config'})


def aggregate(args):
    out = new_run(args.out)
    rows = [read_json(p) for p in args.metrics]
    # Guard comparison: same immutable dataset and split.
    if len({(r['dataset_sha256'], r['split']) for r in rows}) != 1:
        raise ValueError('Cannot compare different datasets/splits')
    fields = ['model', 'model_id', 'method', 'seed', 'split', 'reference_only', 'n_pairs', 'n_persons',
              'accuracy', 'macro_f1', 'kendall_tau', 'exact_match', 'parse_errors',
              'uncertain_or_failed', 'missing', 'inference_errors', 'context_overflows', 'persons_with_failed_pairs', 'run', 'dataset_sha256']
    with (out/'results.csv').open('x', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    write_json(out/'results.json', rows)
