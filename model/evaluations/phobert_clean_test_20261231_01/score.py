"""Score PhoBERT, Qwen LoRA and LSTM on exactly the same unseen people and pairs."""
import json
from collections import defaultdict

import numpy as np

from infer import HERE, QFT, ROOT, database, load, read_csv, write_json

RANK = ROOT / 'model/evaluations/ranking_metrics_20261112_01'
LSTM = ROOT / 'model/evaluations/lstm_qwen_train_test_20261105_01/lstm/test_predictions.csv'
SELECTED = {'phobert': 1, 'phobert_native_mask': 1, 'qwen_lora': 1, 'lstm': 4}  # chosen on validation
BOOTSTRAP = 10000


def sources():
    for e in range(1, 5):
        yield 'phobert', e, HERE / f'epoch_{e}_all_digits_predictions.csv'
        yield 'phobert_native_mask', e, HERE / f'epoch_{e}_native_mask_predictions.csv'
        yield 'qwen_lora', e, (QFT / 'evaluation/test' if e == 1 else RANK / f'qwen_ft_epoch_{e}_test') / 'predictions.csv'
        yield 'lstm', e, LSTM if e == 4 else RANK / f'lstm_holdout/epoch_{e}_test_predictions.csv'


def main():
    ranking = load('ranking_compute', RANK / 'compute.py')
    people = json.loads((HERE / 'clean_people.json').read_text(encoding='utf-8'))['person_ids']
    keep = set(people)
    events, ties, pairs = defaultdict(list), {}, defaultdict(list)
    with database() as db:
        for pid, tie in db.execute('SELECT person_id,tie_order FROM persons'):
            if pid in keep:
                ties[pid] = {row: i for i, row in enumerate(json.loads(tie))}
        for eid, pid, year, row in db.execute('SELECT event_id,person_id,year,source_row FROM events ORDER BY event_id'):
            if pid in keep:
                events[pid].append((eid, year, ties[pid][row]))
        for pair, pid, a, b in db.execute('SELECT pair_id,person_id,event_a,event_b FROM pairs'):
            if pid in keep:
                pairs[pid].append((pair, a, b))
    people = [p for p in people if pairs[p]]
    gold = {}
    for pid in people:
        year = {e: y for e, y, _ in events[pid]}
        for pair, a, b in pairs[pid]:
            gold[pair] = 'A_BEFORE_B' if year[a] < year[b] else 'B_BEFORE_A'
    rows, per_person = [], {}
    for model, epoch, path in sources():
        saved = {int(r['pair_id']): r for r in read_csv(path)}
        assert gold.keys() <= saved.keys(), (model, epoch, 'missing pairs')
        assert all(saved[k]['gold'] == v for k, v in gold.items()), (model, epoch, 'gold mismatch')
        pred = {k: saved[k]['predicted'] for k in gold}
        assert set(pred.values()) <= ranking.VALID
        stats = []
        for pid in people:
            score, reason, _, _ = ranking.score_person(
                [e[:2] for e in events[pid]], [(a, b, pred[k], 'valid') for k, a, b in pairs[pid]],
                {e: t for e, _, t in events[pid]})
            assert score, (pid, reason)
            right = sum(pred[k] == gold[k] for k, _, _ in pairs[pid])
            stats.append((right, len(pairs[pid]), score['tau_b'], score['rho'], score['exact']))
        s = np.array(stats, float)
        f1 = []
        for label in sorted(ranking.VALID):
            tp = sum(p == label == gold[k] for k, p in pred.items())
            f1.append(2 * tp / (sum(p == label for p in pred.values()) + sum(g == label for g in gold.values())))
        rows.append(dict(model=model, epoch=epoch, selected_on_validation=SELECTED[model] == epoch,
                         pairs=len(gold), people=len(people), accuracy=s[:, 0].sum() / s[:, 1].sum(),
                         macro_f1=sum(f1) / 2, kendall_tau_b=s[:, 2].mean(), spearman_rho=s[:, 3].mean(),
                         exact_match_count=int(s[:, 4].sum()), exact_match=s[:, 4].mean(),
                         predictions=path.relative_to(ROOT).as_posix()))
        per_person[model, epoch] = s
    # Resample people (pairs of one person are not independent); same resamples for every model.
    rng = np.random.default_rng(42)
    draws = rng.multinomial(len(people), np.full(len(people), 1 / len(people)), size=BOOTSTRAP).astype(float)
    def interval(model):
        s = per_person[model, SELECTED[model]]
        return draws @ s[:, 0] / (draws @ s[:, 1]), draws @ s[:, 2] / len(people)
    base, comparisons = interval('phobert'), []
    for other in ('qwen_lora', 'lstm', 'phobert_native_mask'):
        for metric, x, y in zip(('accuracy', 'kendall_tau_b'), base, interval(other)):
            get = lambda m: next(r[metric] for r in rows if r['model'] == m and r['selected_on_validation'])
            low, high = np.percentile(x - y, (2.5, 97.5))
            comparisons.append(dict(comparison=f'phobert - {other}', metric=metric,
                                    difference=get('phobert') - get(other), ci95=[low, high]))
    write_json('metrics.json', dict(results=rows, comparisons=comparisons,
               bootstrap=f'{BOOTSTRAP} paired resamples of people, seed 42; epoch selected on validation'))
    for r in rows:
        print(f"{r['model']:20}{r['epoch']} {'*' if r['selected_on_validation'] else ' '} acc {r['accuracy']:.5f} f1 {r['macro_f1']:.5f} "
              f"tau {r['kendall_tau_b']:.5f} rho {r['spearman_rho']:.5f} exact {r['exact_match_count']}/{r['people']}")
    for c in comparisons:
        print(c)


if __name__ == '__main__':
    main()
