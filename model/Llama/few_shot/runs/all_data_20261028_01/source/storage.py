"""Immutable inputs + append-only, transactionally resumable pair predictions."""
import csv
import hashlib
import itertools
import json
import math
import random
import re
import sqlite3
import os
import uuid
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

LABELS = ('A_BEFORE_B', 'B_BEFORE_A', 'UNCERTAIN')


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def mask_time(text):
    text = re.sub(r'\d+(?:[.,]\d+)*', '<mask>', str(text))
    text = re.sub(r'(?i)(thế\s+kỷ|thế\s+kỉ)\s+[IVXLCDM]+\b', r'\1 <mask>', text)
    return ' '.join(text.split())


def year_value(value):
    try:
        number = Decimal(str(value).strip())
        return int(number) if number.is_finite() and number == number.to_integral_value() else None
    except (InvalidOperation, ValueError):
        return None


def connect(path):
    db = sqlite3.connect(path, timeout=2)
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA foreign_keys=ON')
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('PRAGMA synchronous=NORMAL')
    # An open runner owns the DB lock, including between batch commits.
    db.execute('PRAGMA locking_mode=EXCLUSIVE')
    return db


def prepare(source, out, seed):
    grouped, seen, counts = defaultdict(list), set(), Counter()
    with Path(source).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        if not {'Nhân vật','Năm','Sự kiện'}.issubset(columns or []):
            raise ValueError('Required CSV columns: Nhân vật, Năm, Sự kiện')
        for row_number, row in enumerate(reader, 2):
            counts['source_rows'] += 1
            person = (row.get('Nhân vật') or '').strip()
            year = year_value(row.get('Năm',''))
            text = mask_time(row.get('Sự kiện') or '')
            if not person or year is None or not re.search(r'[^\W\d_]', text.replace('<mask>',''), re.UNICODE):
                counts['invalid_rows'] += 1
                continue
            key = person, year, text.casefold()
            if key in seen:
                counts['duplicate_person_year_masked_text_rows'] += 1
                continue
            seen.add(key)
            grouped[person].append((row_number, year, text))
    db = connect(out/'predictions.sqlite3')
    db.executescript('''
        CREATE TABLE persons(person_id INTEGER PRIMARY KEY, name TEXT NOT NULL, tie_order TEXT NOT NULL);
        CREATE TABLE events(event_id INTEGER PRIMARY KEY, person_id INTEGER NOT NULL REFERENCES persons,
                            source_row INTEGER UNIQUE NOT NULL, year INTEGER NOT NULL, text TEXT NOT NULL);
        CREATE TABLE pairs(pair_id INTEGER PRIMARY KEY, person_id INTEGER NOT NULL REFERENCES persons,
                           event_a INTEGER NOT NULL REFERENCES events, event_b INTEGER NOT NULL REFERENCES events,
                           unique_low INTEGER NOT NULL, unique_high INTEGER NOT NULL, length_hint INTEGER NOT NULL,
                           UNIQUE(unique_low,unique_high));
        CREATE INDEX pairs_by_person ON pairs(person_id);
        CREATE INDEX pairs_by_length ON pairs(length_hint,pair_id);
        CREATE INDEX events_by_person ON events(person_id);
        CREATE TABLE predictions(pair_id INTEGER PRIMARY KEY REFERENCES pairs, predicted TEXT,
                           gold TEXT NOT NULL, first_raw TEXT NOT NULL, first_parse_status TEXT NOT NULL,
                           retry_raw TEXT, retry_parse_status TEXT, parse_status TEXT NOT NULL,
                           error TEXT, attempts INTEGER NOT NULL, input_tokens INTEGER,
                           predicted_utc TEXT NOT NULL);
    ''')
    eid, pid = 0, 0
    for person_id, name in enumerate(sorted(grouped)):
        events = [(eid+i, row, year, text) for i,(row,year,text) in enumerate(grouped[name])]
        tie_order = [e[0] for e in events]
        stable_seed = int.from_bytes(hashlib.sha256(f'{seed}:{name}:ties'.encode()).digest()[:8], 'big')
        random.Random(stable_seed).shuffle(tie_order)
        db.execute('INSERT INTO persons VALUES(?,?,?)', (person_id,name,json.dumps(tie_order)))
        db.executemany('INSERT INTO events VALUES(?,?,?,?,?)', [(e,person_id,row,y,t) for e,row,y,t in events])
        person_pairs = []
        for left, right in itertools.combinations(events,2):
            if left[2] == right[2]:
                counts['same_year_pairs_excluded'] += 1
                continue
            if left[3].casefold() == right[3].casefold():
                counts['identical_masked_text_cross_year_pairs_excluded'] += 1
                continue
            # Gold labels are NOT constructed here. Year is used only to check eligibility.
            swap = hashlib.sha256(f'{seed}:{left[1]}:{right[1]}'.encode()).digest()[0] & 1
            a,b = (right,left) if swap else (left,right)
            person_pairs.append((pid,person_id,a[0],b[0],left[0],right[0],len(a[3])+len(b[3])))
            pid += 1
        if not person_pairs:
            counts['persons_without_eligible_pairs'] += 1
        db.executemany('INSERT INTO pairs VALUES(?,?,?,?,?,?,?)',person_pairs)
        eid += len(events)
    db.commit()
    eligible_people = db.execute('SELECT COUNT(DISTINCT person_id) FROM pairs').fetchone()[0]
    info = dict(source=str(Path(source).resolve()), source_sha256=sha256(source), columns=columns,
                seed=seed, cleaning_counts=dict(counts), n_events=eid, n_persons=len(grouped),
                n_persons_with_pairs=eligible_people, n_pairs=pid,
                pair_policy='every unordered within-person different-year, distinguishable pair once; seeded independent A/B direction',
                year_usage='eligibility check only before inference; gold labels constructed AFTER prediction',
                masking='all Unicode decimal digits, decimals/dates/ages and Roman centuries -> <mask>',
                truncation=False, max_persons=None, max_events=None, max_pairs=None,
                metric_scope='few-shot inference on all remaining eligible source pairs; NOT an independent held-out test',
                support_source='external synthetic examples',excluded_support_pairs=0,
                source_row_definition='CSV logical record number including header as record 1')
    info['schedule']='ascending masked character length for efficient padding; every pair retained'
    write_json(out/'data_info.json',info)
    return db, info


def pending(db, cursor, batch_size):
    return db.execute('''SELECT p.pair_id,p.person_id,p.event_a,p.event_b,p.length_hint,
                            a.text AS text_a,b.text AS text_b
                        FROM pairs p JOIN events a ON a.event_id=p.event_a JOIN events b ON b.event_id=p.event_b
                        LEFT JOIN predictions r ON r.pair_id=p.pair_id
                        WHERE (p.length_hint,p.pair_id)>=(?,?) AND r.pair_id IS NULL
                        ORDER BY p.length_hint,p.pair_id LIMIT ?''',
                      (*cursor,batch_size)).fetchall()


def commit_predictions(db, batch, predictions, timestamp):
    if len(batch) != len(predictions):
        raise ValueError('Batch/prediction size mismatch')
    values=[]
    for pair,result in zip(batch,predictions):
        # Prediction already exists; only NOW fetch years and construct gold.
        ya = db.execute('SELECT year FROM events WHERE event_id=?',(pair['event_a'],)).fetchone()[0]
        yb = db.execute('SELECT year FROM events WHERE event_id=?',(pair['event_b'],)).fetchone()[0]
        gold = 'A_BEFORE_B' if ya < yb else 'B_BEFORE_A'
        label = result.get('label')
        if label is not None and label not in LABELS:
            raise ValueError('Decoder returned a non-label prediction')
        values.append((pair['pair_id'],label,gold,result['first_raw'],result['first_parse_status'],
                       result.get('retry_raw'),result.get('retry_parse_status'),result['parse_status'],
                       result.get('error'),result['attempts'],result.get('input_tokens'),timestamp))
    db.executemany('INSERT INTO predictions VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',values)
    db.commit()


def totals(db):
    row=db.execute('''SELECT COUNT(*) AS processed,
        COALESCE(SUM(predicted='UNCERTAIN'),0) AS uncertain,
        COALESCE(SUM(predicted='UNCERTAIN' AND error IS NULL),0) AS model_uncertain,
        COALESCE(SUM(parse_status='invalid_after_retry'),0) AS invalid,
        COALESCE(SUM(first_parse_status='invalid'),0) AS first_parse_invalid,
        COALESCE(SUM(attempts=2),0) AS retried,
        COALESCE(SUM(error='context_overflow'),0) AS context_overflows,
        COALESCE(SUM(error IS NOT NULL),0) AS errors
        FROM predictions''').fetchone()
    return dict(row)


def f1_from_confusion(matrix):
    scores=[]
    for k in (0,1):
        tp=matrix[k][k]
        fp=sum(row[k] for row in matrix)-tp
        fn=sum(matrix[k])-tp
        scores.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)
    return sum(scores)/2


def summarize(db,out,info):
    from scipy.stats import kendalltau
    state=totals(db)
    complete=state['processed']==info['n_pairs']
    counts=db.execute('SELECT gold,predicted,COUNT(*) AS n FROM predictions GROUP BY gold,predicted').fetchall()
    matrix=[[0,0],[0,0]]
    correct=clear=0
    order_labels=('B_BEFORE_A','A_BEFORE_B')
    fn_uncertain=[0,0]
    for row in counts:
        y=order_labels.index(row['gold'])
        if row['predicted'] in order_labels:
            q=order_labels.index(row['predicted'])
            matrix[y][q]+=row['n']
            clear+=row['n']
            correct+=(y==q)*row['n']
        else:
            fn_uncertain[y]+=row['n']
    all_f1=[]
    for k in (0,1):
        tp=matrix[k][k]
        fp=sum(row[k] for row in matrix)-tp
        fn=sum(matrix[k])-tp+fn_uncertain[k]
        all_f1.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)
    people=[]
    for person in db.execute('SELECT * FROM persons ORDER BY person_id'):
        events=db.execute('SELECT event_id,source_row,year FROM events WHERE person_id=? ORDER BY event_id',(person['person_id'],)).fetchall()
        pairs=db.execute('''SELECT p.event_a,p.event_b,r.predicted,r.error FROM pairs p
                            LEFT JOIN predictions r ON r.pair_id=p.pair_id WHERE p.person_id=?''',(person['person_id'],)).fetchall()
        if not pairs or any(p['predicted'] is None for p in pairs):
            people.append(dict(person_id=person['person_id'],person=person['name'],n_events=len(events),
                               n_pairs=len(pairs),evaluated=False,reason='no_eligible_pairs' if not pairs else 'incomplete'))
            continue
        wins={e['event_id']:0. for e in events}
        uncertain=0
        for pair in pairs:
            if pair['predicted']=='A_BEFORE_B': wins[pair['event_a']]+=1
            elif pair['predicted']=='B_BEFORE_A': wins[pair['event_b']]+=1
            else:
                wins[pair['event_a']]+=.5
                wins[pair['event_b']]+=.5
                uncertain+=1
        tie_order=json.loads(person['tie_order'])
        tie_rank={e:i for i,e in enumerate(tie_order)}
        ordered=sorted(events,key=lambda e:(-wins[e['event_id']],tie_rank[e['event_id']]))
        predicted_rank={e['event_id']:i for i,e in enumerate(ordered)}
        tau=kendalltau([e['year'] for e in events],[predicted_rank[e['event_id']] for e in events]).statistic
        years=[e['year'] for e in ordered]
        comparable=concordant=0
        for i,j in itertools.combinations(range(len(years)),2):
            if years[i]!=years[j]:
                comparable+=1
                concordant+=years[i]<years[j]
        people.append(dict(person_id=person['person_id'],person=person['name'],n_events=len(events),n_pairs=len(pairs),
                           evaluated=True,uncertain_pairs=uncertain,kendall_tau_b=float(tau) if math.isfinite(tau) else None,
                           kendall_tau_comparable=(2*concordant-comparable)/comparable if comparable else None,
                           exact_match=int(years==sorted(years)),predicted_event_ids=[e['event_id'] for e in ordered],
                           predicted_source_rows=[e['source_row'] for e in ordered]))
    evaluated=[p for p in people if p['evaluated']]
    taus=[p['kendall_tau_b'] for p in evaluated if p['kendall_tau_b'] is not None]
    comparable_taus=[p['kendall_tau_comparable'] for p in evaluated if p['kendall_tau_comparable'] is not None]
    result=dict(**state,complete=complete,n_expected_pairs=info['n_pairs'],n_clear_predictions=clear,
                pairwise_accuracy_clear=correct/clear if clear else None,
                macro_f1_clear=f1_from_confusion(matrix) if clear else None,
                coverage_clear=clear/state['processed'] if state['processed'] else 0.,
                pairwise_accuracy_all=correct/info['n_pairs'] if complete and info['n_pairs'] else None,
                macro_f1_all=sum(all_f1)/2,confusion_matrix_clear=matrix,
                class_order=list(order_labels),n_source_persons=info['n_persons'],n_evaluated_persons=len(evaluated),
                kendall_tau_b_mean=sum(taus)/len(taus) if taus else None,
                kendall_tau_comparable_mean=sum(comparable_taus)/len(comparable_taus) if comparable_taus else None,
                exact_match=sum(p['exact_match'] for p in evaluated)/len(evaluated) if evaluated else None,
                exact_match_count=sum(p['exact_match'] for p in evaluated),
                persons_with_uncertain_pairs=sum(p['uncertain_pairs']>0 for p in evaluated),
                metric_scope=info['metric_scope'],ranking='hard pair wins; uncertain=0.5 each; seeded tie-break independent of years',
                ties='same-year pairs excluded from pair metrics; tau-b includes gold ties; exact-match allows arbitrary within-year order')
    # Publish exports only after each complete file is flushed/closed. Existing
    # completed exports are reused after a finalization interruption, not replaced.
    export_id=uuid.uuid4().hex
    persons_tmp=out/f'persons_{export_id}.partial.jsonl'
    predictions_tmp=out/f'predictions_{export_id}.partial.csv'
    if not (out/'persons.jsonl').exists():
        with persons_tmp.open('x',encoding='utf-8') as stream:
            for person in people: stream.write(json.dumps(person,ensure_ascii=False,allow_nan=False)+'\n')
        os.rename(persons_tmp,out/'persons.jsonl')
    if (out/'predictions.csv').exists():
        with (out/'predictions.csv').open(encoding='utf-8-sig',newline='') as stream:
            exported_rows=sum(1 for _ in csv.DictReader(stream))
        if exported_rows!=state['processed']: raise ValueError('Existing export incomplete; SQLite is intact; export to a NEW filename')
    else:
        exported_rows=0
        with predictions_tmp.open('x',encoding='utf-8-sig',newline='') as stream:
            query=db.execute('''SELECT p.pair_id,p.person_id,p.event_a,p.event_b,a.source_row AS source_row_a,
                                b.source_row AS source_row_b,r.predicted,r.gold,r.first_raw,r.first_parse_status,
                                r.retry_raw,r.retry_parse_status,r.parse_status,r.error,r.attempts,r.input_tokens,r.predicted_utc
                                FROM pairs p JOIN predictions r USING(pair_id)
                                JOIN events a ON a.event_id=p.event_a JOIN events b ON b.event_id=p.event_b ORDER BY p.pair_id''')
            writer=csv.writer(stream)
            writer.writerow([column[0] for column in query.description])
            for row in query:
                writer.writerow(row)
                exported_rows+=1
        if exported_rows!=state['processed']: raise ValueError('Export coverage mismatch')
        os.rename(predictions_tmp,out/'predictions.csv')
    result['exported_prediction_rows']=exported_rows
    write_json(out/'metrics.json',result)
    return result
