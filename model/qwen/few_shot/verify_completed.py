"""Read-only verification of a finished run; writes a NEW audit report."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import re
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from storage import read_json, sha256, write_json


def verify(run, before, reference=None):
    root = Path(__file__).resolve().parents[3]
    scope = Path(__file__).resolve().parent
    run = run.resolve()
    if not run.is_relative_to(scope / 'runs'):
        raise ValueError('Run must be inside few_shot/runs')
    completion = read_json(run / 'completion.json')
    info = read_json(run / 'data_info.json')
    metrics = read_json(run / 'metrics.json')
    assert completion['all_pairs_processed'] is True
    expected = info['n_pairs']
    assert sha256(info['source']) == info['source_sha256']
    assert sha256(run / 'predictions.csv') == completion['predictions_csv_sha256']
    db = sqlite3.connect((run / 'predictions.sqlite3').as_uri() + '?mode=ro', uri=True)
    assert db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
    assert not db.execute('PRAGMA foreign_key_check').fetchall()
    assert db.execute('SELECT COUNT(*) FROM pairs').fetchone()[0] == expected
    assert db.execute('SELECT COUNT(*) FROM predictions').fetchone()[0] == expected
    assert db.execute('SELECT COUNT(*) FROM (SELECT unique_low,unique_high FROM pairs GROUP BY 1,2)').fetchone()[0] == expected
    assert db.execute('''SELECT COUNT(*) FROM pairs p JOIN events a ON a.event_id=p.event_a
        JOIN events b ON b.event_id=p.event_b WHERE a.year=b.year OR a.person_id<>b.person_id
        OR a.person_id<>p.person_id''').fetchone()[0] == 0
    assert db.execute('''SELECT COUNT(*) FROM predictions r JOIN pairs p USING(pair_id)
        JOIN events a ON a.event_id=p.event_a JOIN events b ON b.event_id=p.event_b
        WHERE r.gold<>CASE WHEN a.year<b.year THEN 'A_BEFORE_B' ELSE 'B_BEFORE_A' END''').fetchone()[0] == 0
    for (text,) in db.execute('SELECT text FROM events'):
        assert not re.search(r'\d', text)
    counts, statuses, errors, ids = Counter(), Counter(), Counter(), set()
    with (run / 'predictions.csv').open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            pair_id = int(row['pair_id'])
            assert pair_id not in ids
            ids.add(pair_id)
            assert row['predicted'] in ('A_BEFORE_B', 'B_BEFORE_A', 'UNCERTAIN')
            counts[row['gold'], row['predicted']] += 1
            statuses[row['parse_status']] += 1
            if row['error']: errors[row['error']] += 1
    assert len(ids) == expected
    labels = ('A_BEFORE_B', 'B_BEFORE_A')
    clear = sum(n for (gold, pred), n in counts.items() if pred in labels)
    correct = sum(counts[label, label] for label in labels)
    f1_clear, f1_all = [], []
    for label in labels:
        tp = counts[label, label]
        fp = sum(n for (g, p), n in counts.items() if p == label and g != label)
        fn = sum(n for (g, p), n in counts.items() if g == label and p in labels and p != label)
        abstentions = counts[label, 'UNCERTAIN']
        f1_clear.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)
        f1_all.append(2*tp/(2*tp+fp+fn+abstentions) if 2*tp+fp+fn+abstentions else 0.)
    checks = dict(pairwise_accuracy_clear=correct/clear, pairwise_accuracy_all=correct/expected,
                  macro_f1_clear=sum(f1_clear)/2, macro_f1_all=sum(f1_all)/2,
                  coverage_clear=clear/expected)
    for key, value in checks.items():
        assert math.isclose(value, metrics[key], abs_tol=1e-12), key
    people = [json.loads(line) for line in (run/'persons.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(people) == info['n_persons']
    evaluated = [p for p in people if p['evaluated']]
    assert len(evaluated) == info['n_persons_with_pairs']
    exact = 0
    taus, comparable_taus = [], []
    for person in evaluated:
        ordered = person['predicted_event_ids']
        event_years = dict(db.execute('SELECT event_id,year FROM events WHERE person_id=?', (person['person_id'],)))
        assert len(ordered) == len(event_years) and set(ordered) == set(event_years)
        years = [event_years[e] for e in ordered]
        exact += years == sorted(years)
        comparable = concordant = 0
        for left, right in itertools.combinations(years, 2):
            if left != right:
                comparable += 1
                concordant += left < right
        if comparable:
            difference = 2*concordant-comparable
            tau = difference/math.sqrt(comparable*math.comb(len(years), 2))
            tau_comparable = difference/comparable
            assert math.isclose(tau, person['kendall_tau_b'], abs_tol=1e-12)
            assert math.isclose(tau_comparable, person['kendall_tau_comparable'], abs_tol=1e-12)
            taus.append(tau)
            comparable_taus.append(tau_comparable)
    assert exact == metrics['exact_match_count']
    assert math.isclose(exact/len(evaluated), metrics['exact_match'], abs_tol=1e-12)
    assert math.isclose(sum(taus)/len(taus), metrics['kendall_tau_b_mean'], abs_tol=1e-12)
    assert math.isclose(sum(comparable_taus)/len(comparable_taus), metrics['kendall_tau_comparable_mean'], abs_tol=1e-12)
    comparison = None
    if reference is not None:
        reference = reference.resolve()
        assert read_json(reference/'completion.json')['all_pairs_processed'] is True
        ref = sqlite3.connect((reference/'predictions.sqlite3').as_uri()+'?mode=ro', uri=True)
        input_hashes = {}
        for table, query in {
            'events': 'SELECT event_id,person_id,source_row,year,text FROM events ORDER BY event_id',
            'pairs': 'SELECT pair_id,person_id,event_a,event_b,unique_low,unique_high,length_hint FROM pairs ORDER BY pair_id'
        }.items():
            digests = []
            for connection in (db, ref):
                digest = hashlib.sha256()
                for row in connection.execute(query):
                    digest.update((json.dumps(row,ensure_ascii=False)+'\n').encode('utf-8'))
                digests.append(digest.hexdigest())
            assert digests[0] == digests[1], f'{table} differ from reference experiment'
            input_hashes[table] = digests[0]
        ref.close()
        comparison = dict(reference_run=str(reference), identical_events_and_oriented_pairs=True,
                          canonical_input_hashes=input_hashes)
    db.close()
    protected = read_json(before)['files']
    changed = []
    for record in protected:
        path = root / record['path']
        if not path.is_file() or path.stat().st_size != record['bytes'] or sha256(path) != record['sha256']:
            changed.append(record['path'])
    known = {record['path'].casefold() for record in protected}
    added = []
    for path in root.rglob('*'):
        if path.is_file() and not path.is_relative_to(scope) and '.git' not in path.relative_to(root).parts:
            if path.relative_to(root).as_posix().casefold() not in known:
                added.append(path.relative_to(root).as_posix())
    result = dict(verified_utc=datetime.now(timezone.utc).isoformat(), n_pairs=expected,
                  n_clear=clear, n_uncertain=expected-clear, statuses=dict(statuses), errors=dict(errors),
                  recomputed_metrics=checks, n_evaluated_persons=len(evaluated), exact_match_count=exact,
                  protected_files_checked=len(protected), changed_protected_files=changed,
                  added_files_outside_scope=added, reference_comparison=comparison,
                  passed=not changed and not added)
    destination = scope / ('audit_after_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.json')
    write_json(destination, result)
    print(json.dumps(dict(report=str(destination), **result), ensure_ascii=False, indent=2))
    assert result['passed'], 'Protected files changed or files added outside scope'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--before', type=Path, required=True)
    parser.add_argument('--reference-run', type=Path)
    args = parser.parse_args()
    verify(args.run, args.before, args.reference_run)
