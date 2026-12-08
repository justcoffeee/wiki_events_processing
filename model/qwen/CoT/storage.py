"""Shared preparation; CoT results preserve absent labels on parse failures."""
import importlib.util
from pathlib import Path

_path=Path(__file__).resolve().parent.parent/'zero_shot/storage.py'
_spec=importlib.util.spec_from_file_location('shared_cot_pair_storage',_path)
_shared=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_shared)
globals().update({k:v for k,v in vars(_shared).items() if not k.startswith('_')})
_original_write_json=_shared.write_json


def _scope_json(path,value):
    if Path(path).name=='data_info.json':
        value['metric_scope']='CoT zero-shot inference on all source data; NOT an independent held-out test'
    return _original_write_json(path,value)


_shared.write_json=_scope_json


def prepare(source,out,seed):
    db,info=_shared.prepare(source,out,seed)
    for name,schema in [('raw_output',"TEXT NOT NULL DEFAULT ''"),('explanation','TEXT'),('parse_error','TEXT'),
                        ('input_tokens','INTEGER'),('generated_tokens','INTEGER'),('truncated','INTEGER NOT NULL DEFAULT 0')]:
        db.execute(f'ALTER TABLE predictions ADD COLUMN {name} {schema}')
    db.commit()
    return db,info


def commit_predictions(db,batch,outputs,timestamp):
    if len(batch)!=len(outputs):raise ValueError('Output count mismatch')
    values=[]
    for pair,result in zip(batch,outputs):
        label=result['label']
        if result['parse_status']=='valid':
            if label not in LABELS:raise ValueError('Parser contract violated')
        elif label is not None:
            raise ValueError('Parse/inference failures must have NO predicted label')
        # Only after the decoder has returned do we create gold labels.
        ya=db.execute('SELECT year FROM events WHERE event_id=?',(pair['event_a'],)).fetchone()[0]
        yb=db.execute('SELECT year FROM events WHERE event_id=?',(pair['event_b'],)).fetchone()[0]
        gold='A_BEFORE_B' if ya<yb else 'B_BEFORE_A'
        # Legacy shared schema is NOT NULL: empty text means absent, NEVER a label.
        values.append((pair['pair_id'],label or '',gold,label or '',result['parse_status'],result.get('error'),
                       None,None,None,timestamp,result['raw_output'],result['explanation'],result.get('parse_error'),
                       result['input_tokens'],result['generated_tokens'],int(result['truncated'])))
    db.executemany('INSERT INTO predictions VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',values)
    db.commit()


def totals(db):
    return dict(db.execute('''SELECT COUNT(*) processed,
        COALESCE(SUM(predicted='UNCERTAIN' AND parse_status='valid'),0) uncertain,
        COALESCE(SUM(predicted='UNCERTAIN' AND parse_status='valid'),0) model_uncertain,
        COALESCE(SUM(parse_status='invalid'),0) invalid,
        COALESCE(SUM(error IS NOT NULL),0) errors,
        COALESCE(SUM(error='context_overflow'),0) context_overflows,
        COALESCE(SUM(parse_status='valid'),0) valid_json,
        COALESCE(SUM(truncated),0) truncated_outputs FROM predictions''').fetchone())


def summarize(db,out,info):
    state=totals(db)
    if state['processed']!=info['n_pairs']:raise ValueError('Cannot summarize incomplete full-data run')
    labels=('B_BEFORE_A','A_BEFORE_B')
    counts=db.execute('SELECT gold,predicted,COUNT(*) n FROM predictions GROUP BY gold,predicted').fetchall()
    matrix=[[0,0],[0,0]]
    absent=[0,0]; uncertain=[0,0]
    for row in counts:
        y=labels.index(row['gold'])
        if row['predicted'] in labels:matrix[y][labels.index(row['predicted'])]+=row['n']
        elif row['predicted']=='UNCERTAIN':uncertain[y]+=row['n']
        else:absent[y]+=row['n']
    clear=sum(map(sum,matrix));correct=sum(matrix[i][i] for i in (0,1))
    def f1(extra):
        scores=[]
        for k in (0,1):
            tp=matrix[k][k];fp=sum(row[k] for row in matrix)-tp;fn=sum(matrix[k])-tp+extra[k]
            scores.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)
        return sum(scores)/2
    people=[]
    for person in db.execute('SELECT * FROM persons ORDER BY person_id'):
        events=db.execute('SELECT event_id,source_row,year FROM events WHERE person_id=? ORDER BY event_id',(person['person_id'],)).fetchall()
        pairs=db.execute('''SELECT p.event_a,p.event_b,r.predicted,r.parse_status FROM pairs p
                           LEFT JOIN predictions r USING(pair_id) WHERE p.person_id=?''',(person['person_id'],)).fetchall()
        invalid=sum(p['parse_status']!='valid' for p in pairs)
        if not pairs or invalid:
            people.append(dict(person_id=person['person_id'],person=person['name'],n_events=len(events),n_pairs=len(pairs),
                               evaluated=False,invalid_or_missing_pairs=invalid,
                               reason='no_eligible_pairs' if not pairs else 'invalid_or_missing_predictions'))
            continue
        wins={e['event_id']:0. for e in events};abstentions=0
        for pair in pairs:
            if pair['predicted']=='A_BEFORE_B':wins[pair['event_a']]+=1
            elif pair['predicted']=='B_BEFORE_A':wins[pair['event_b']]+=1
            else:
                wins[pair['event_a']]+=.5;wins[pair['event_b']]+=.5;abstentions+=1
        rank={eid:i for i,eid in enumerate(json.loads(person['tie_order']))}
        ordered=sorted(events,key=lambda e:(-wins[e['event_id']],rank[e['event_id']]))
        years=[e['year'] for e in ordered];comparable=concordant=0
        for left,right in itertools.combinations(years,2):
            if left!=right:comparable+=1;concordant+=left<right
        difference=2*concordant-comparable
        people.append(dict(person_id=person['person_id'],person=person['name'],n_events=len(events),n_pairs=len(pairs),
                    evaluated=True,uncertain_pairs=abstentions,kendall_tau_b=difference/math.sqrt(comparable*math.comb(len(years),2)),
                    kendall_tau_comparable=difference/comparable,exact_match=int(years==sorted(years)),
                    predicted_event_ids=[e['event_id'] for e in ordered],predicted_source_rows=[e['source_row'] for e in ordered]))
    evaluated=[p for p in people if p['evaluated']]
    result=dict(**state,complete=True,n_expected_pairs=info['n_pairs'],n_clear_predictions=clear,
          pairwise_accuracy_clear=correct/clear if clear else None,macro_f1_clear=f1([0,0]) if clear else None,
          coverage_clear=clear/info['n_pairs'],pairwise_accuracy_valid_json=correct/state['valid_json'] if state['valid_json'] else None,
          macro_f1_valid_json=f1(uncertain) if state['valid_json'] else None,
          pairwise_accuracy_all=correct/info['n_pairs'],macro_f1_all=f1([uncertain[i]+absent[i] for i in (0,1)]),
          confusion_matrix_clear=matrix,class_order=list(labels),n_source_persons=info['n_persons'],
          n_evaluated_persons=len(evaluated),n_persons_with_pairs=info['n_persons_with_pairs'],
          person_ranking_coverage=len(evaluated)/info['n_persons_with_pairs'],
          kendall_tau_b_mean=sum(p['kendall_tau_b'] for p in evaluated)/len(evaluated) if evaluated else None,
          kendall_tau_comparable_mean=sum(p['kendall_tau_comparable'] for p in evaluated)/len(evaluated) if evaluated else None,
          exact_match_count=sum(p['exact_match'] for p in evaluated),
          exact_match=sum(p['exact_match'] for p in evaluated)/len(evaluated) if evaluated else None,
          persons_with_uncertain_pairs=sum(p['uncertain_pairs']>0 for p in evaluated),metric_scope=info['metric_scope'],
          ranking='only persons with every pair parsed valid; wins, UNCERTAIN=0.5 each, seeded year-independent ties',
          absent_label_policy='parse/inference errors have empty label; never imputed; excluded from clear metrics and complete-person ranking')
    if not (out/'persons.jsonl').exists():
        tmp=out/f'persons_{uuid.uuid4().hex}.partial.jsonl'
        with tmp.open('x',encoding='utf-8') as f:
            for person in people:f.write(json.dumps(person,ensure_ascii=False,allow_nan=False)+'\n')
        os.rename(tmp,out/'persons.jsonl')
    if not (out/'predictions.csv').exists():
        tmp=out/f'predictions_{uuid.uuid4().hex}.partial.csv'
        with tmp.open('x',encoding='utf-8-sig',newline='') as f:
            query=db.execute('''SELECT p.pair_id,p.person_id,p.event_a,p.event_b,a.source_row source_row_a,b.source_row source_row_b,
                        r.predicted,r.gold,r.explanation,r.parse_status,r.parse_error,r.error,r.raw_output,
                        r.input_tokens,r.generated_tokens,r.truncated,r.predicted_utc FROM pairs p JOIN predictions r USING(pair_id)
                        JOIN events a ON a.event_id=p.event_a JOIN events b ON b.event_id=p.event_b ORDER BY p.pair_id''')
            writer=csv.writer(f);writer.writerow([c[0] for c in query.description]);writer.writerows(query)
        os.rename(tmp,out/'predictions.csv')
    with (out/'predictions.csv').open(encoding='utf-8-sig',newline='') as f:
        result['exported_prediction_rows']=sum(1 for _ in csv.DictReader(f))
    if result['exported_prediction_rows']!=info['n_pairs']:raise ValueError('Export row count mismatch')
    write_json(out/'metrics.json',result)
    return result
