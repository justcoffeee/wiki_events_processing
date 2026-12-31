"""Score baselines, both-order averaging and accuracy by year gap on the same pairs."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent / 'phobert_clean_test_20261231_01'))
import infer  # noqa: E402

EVAL = HERE.parent
SAVED = {'qwen_lora': infer.QFT / 'evaluation/test/predictions.csv',
         'lstm': EVAL / 'lstm_qwen_train_test_20261105_01/lstm/test_predictions.csv',
         'phobert': infer.HERE / 'epoch_1_all_digits_predictions.csv',
         **{m: HERE / f'{m}_test_predictions.csv' for m in ('tfidf', 'keyword', 'random')}}
GAPS = ((1, 1), (2, 3), (4, 10), (11, 30), (31, 10 ** 6))
BOOTSTRAP = 10000


def main():
    ranking = infer.load('ranking_compute', EVAL / 'ranking_metrics_20261112_01/compute.py')
    events, ties = defaultdict(list), {}
    with infer.database() as db:
        for pid, tie in db.execute("SELECT person_id,tie_order FROM persons WHERE split='test'"):
            ties[pid] = {row: i for i, row in enumerate(json.loads(tie))}
        for eid, pid, year, row in db.execute('SELECT event_id,person_id,year,source_row FROM events ORDER BY event_id'):
            if pid in ties:
                events[pid].append((eid, year, ties[pid][row]))
        pairs = np.array(db.execute("SELECT pair_id,person_id,event_a,event_b,label FROM pairs WHERE split='test' ORDER BY pair_id").fetchall())
    year = {e: y for ev in events.values() for e, y, _ in ev}
    gold = pairs[:, 4].astype(bool)
    gap = np.array([abs(year[a] - year[b]) for a, b in pairs[:, 2:4]])
    at = {p: i for i, p in enumerate(pairs[:, 0])}
    clean_ids = set(json.loads((infer.HERE / 'clean_people.json').read_text(encoding='utf-8'))['person_ids'])
    clean = np.isin(pairs[:, 1], list(clean_ids))

    def labels(path):
        out = np.full(len(pairs), -1)
        for r in infer.read_csv(path):
            i = at[int(r['pair_id'])]
            assert (r['gold'] == 'A_BEFORE_B') == gold[i]
            out[i] = r['predicted'] == 'A_BEFORE_B'
        return out

    def swap(name):
        f, r = np.full(len(pairs), np.nan), np.full(len(pairs), np.nan)
        for path in sorted(HERE.glob(f'{name}*_swap.csv')):
            for row in infer.read_csv(path):
                i = at[int(row['pair_id'])]
                assert np.isnan(f[i]), 'duplicate pair'
                f[i], r[i] = float(row['forward']), float(row['reverse'])
        return f, r

    systems, agreement = {m: labels(p) for m, p in SAVED.items()}, {}
    for model, name in (('qwen_lora', 'qwen'), ('lstm', 'lstm'), ('phobert', 'phobert')):
        f, r = swap(name)
        have = systems[model] >= 0
        assert np.array_equal(have, ~np.isnan(f)) and not np.isnan(r[have]).any(), model
        assert ((f[have] > .5) == systems[model][have]).mean() > .9999, (model, 'forward does not match saved labels')
        both = np.full(len(pairs), -1)
        both[have] = (f[have] + 1 - r[have]) / 2 > .5
        systems[model + '_both_orders'] = both
        agreement[model] = (have, (f > .5) == (r > .5))

    results, people_stats = [], {}
    for scope, mask in (('shared_test', np.ones(len(pairs), bool)), ('clean_people', clean)):
        members = defaultdict(list)
        for i in np.flatnonzero(mask):
            members[pairs[i, 1]].append(i)
        for model, pred in systems.items():
            if (pred[mask] < 0).any():
                continue  # PhoBERT has no valid predictions outside the clean people
            stats = []
            for pid, idx in members.items():
                score, reason, _, _ = ranking.score_person(
                    [e[:2] for e in events[pid]],
                    [(pairs[i, 2], pairs[i, 3], 'A_BEFORE_B' if pred[i] else 'B_BEFORE_A', 'valid') for i in idx],
                    {e: t for e, _, t in events[pid]})
                assert score, (pid, reason)
                stats.append(((pred[idx] == gold[idx]).sum(), len(idx), score['tau_b'], score['rho'], score['exact']))
            s = np.array(stats, float)
            p, g = pred[mask].astype(bool), gold[mask]
            f1 = [2 * (p[g == v] == v).sum() / ((p == v).sum() + (g == v).sum()) for v in (True, False)]
            row = dict(scope=scope, model=model, pairs=int(mask.sum()), people=len(members), accuracy=float((p == g).mean()),
                       macro_f1=float(np.mean(f1)), kendall_tau_b=s[:, 2].mean(), spearman_rho=s[:, 3].mean(),
                       exact_match_count=int(s[:, 4].sum()), exact_match=s[:, 4].mean(),
                       accuracy_by_year_gap={f'{lo}-{hi}' if hi < 10 ** 6 else f'{lo}+':
                                             dict(pairs=int(k.sum()), accuracy=float((p == g)[k].mean()))
                                             for lo, hi in GAPS for k in [(gap[mask] >= lo) & (gap[mask] <= hi)]})
            if model in agreement:
                row['contradicts_itself_when_swapped'] = float(agreement[model][1][mask].mean())
            results.append(row)
            people_stats[scope, model] = s
    rng, comparisons, draws = np.random.default_rng(42), [], {}
    for scope, x, y in [('shared_test', 'tfidf', 'lstm'), ('shared_test', 'qwen_lora', 'tfidf'), ('clean_people', 'phobert', 'tfidf'),
                        ('shared_test', 'qwen_lora_both_orders', 'qwen_lora'), ('shared_test', 'lstm_both_orders', 'lstm'),
                        ('clean_people', 'phobert_both_orders', 'phobert'),
                        ('clean_people', 'phobert_both_orders', 'qwen_lora_both_orders')]:
        sx, sy = people_stats[scope, x], people_stats[scope, y]
        n = len(sx)
        if scope not in draws:
            draws[scope] = rng.multinomial(n, np.full(n, 1 / n), size=BOOTSTRAP).astype(float)
        w = draws[scope]
        for metric, value, sample in (
                ('accuracy', (sx[:, 0].sum() - sy[:, 0].sum()) / sx[:, 1].sum(), (w @ (sx[:, 0] - sy[:, 0])) / (w @ sx[:, 1])),
                ('kendall_tau_b', (sx[:, 2] - sy[:, 2]).mean(), w @ (sx[:, 2] - sy[:, 2]) / n)):
            comparisons.append(dict(scope=scope, comparison=f'{x} - {y}', metric=metric, difference=float(value),
                                    ci95=[float(v) for v in np.percentile(sample, (2.5, 97.5))]))
    (HERE / 'metrics.json').write_text(json.dumps(dict(
        results=results, comparisons=comparisons,
        bootstrap=f'{BOOTSTRAP} paired resamples of people, seed 42'), ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    for r in results:
        print(f"{r['scope']:13}{r['model']:22}{r['pairs']} acc {r['accuracy']:.5f} f1 {r['macro_f1']:.5f} tau {r['kendall_tau_b']:.5f} "
              f"exact {r['exact_match_count']}/{r['people']} swap {r.get('contradicts_itself_when_swapped', float('nan')):.4f} "
              + ' '.join(f"{g['accuracy']:.3f}" for g in r['accuracy_by_year_gap'].values()))
    for c in comparisons:
        print(c['scope'], c['comparison'], c['metric'], round(c['difference'], 5), [round(v, 5) for v in c['ci95']])


if __name__ == '__main__':
    main()
