"""Read-only independent checks: raw JSON, absent labels, metrics, ranking, inputs, protected files."""
import argparse
import csv
import datetime
import hashlib
import itertools
import json
import math
import re
import sqlite3
from collections import Counter
from pathlib import Path
from inference import parse_output
from storage import read_json,write_json,sha256


def verify(run,before,reference):
    here=Path(__file__).resolve().parent;root=here.parents[2]
    run=run.resolve();reference=reference.resolve()
    if not run.is_relative_to(here/'runs'):raise ValueError('Run outside CoT/runs')
    info=read_json(run/'data_info.json');metrics=read_json(run/'metrics.json');completion=read_json(run/'completion.json')
    assert completion['all_pairs_processed'] and metrics['complete']
    expected=info['n_pairs']
    assert expected==metrics['processed']==completion['n_pairs']
    assert sha256(info['source'])==info['source_sha256']
    assert sha256(run/'predictions.csv')==completion['predictions_csv_sha256']
    db=sqlite3.connect((run/'predictions.sqlite3').as_uri()+'?mode=ro',uri=True)
    assert db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
    assert not db.execute('PRAGMA foreign_key_check').fetchall()
    assert db.execute('SELECT COUNT(*) FROM pairs').fetchone()[0]==expected
    assert db.execute('SELECT COUNT(*) FROM predictions').fetchone()[0]==expected
    assert db.execute('SELECT COUNT(*) FROM (SELECT unique_low,unique_high FROM pairs GROUP BY 1,2)').fetchone()[0]==expected
    assert db.execute('''SELECT COUNT(*) FROM pairs p JOIN events a ON a.event_id=p.event_a
        JOIN events b ON b.event_id=p.event_b WHERE a.year=b.year OR a.person_id<>b.person_id OR a.person_id<>p.person_id''').fetchone()[0]==0
    assert db.execute('''SELECT COUNT(*) FROM predictions r JOIN pairs p USING(pair_id)
        JOIN events a ON a.event_id=p.event_a JOIN events b ON b.event_id=p.event_b
        WHERE r.gold<>CASE WHEN a.year<b.year THEN 'A_BEFORE_B' ELSE 'B_BEFORE_A' END''').fetchone()[0]==0
    assert db.execute("SELECT COUNT(*) FROM predictions WHERE parse_status<>'valid' AND predicted<>''").fetchone()[0]==0
    for (text,) in db.execute('SELECT text FROM events'):assert not re.search(r'\d',text)
    counts=Counter();statuses=Counter();errors=Counter();ids=set();parse_reasons=Counter();person_invalid=Counter();quality=Counter()
    with (run/'predictions.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            pair=int(row['pair_id']);assert pair not in ids;ids.add(pair)
            parsed=parse_output(row['raw_output'])
            if row['parse_status']=='valid':
                assert parsed['parse_status']=='valid' and parsed['label']==row['predicted']
                assert parsed['explanation']==row['explanation']
                assert not row['error'] and not row['parse_error']
                keys=list(json.loads(row['raw_output']))
                quality['valid_objects']+=1
                quality['label_emitted_before_explanation']+=keys.index('label')<keys.index('explanation')
                quality['explanation_over_15_whitespace_units']+=len(row['explanation'].split())>15
                quality['multiple_sentence_punctuation_approx']+=len(re.findall(r'[.!?]+',row['explanation']))>1
                quality['explanation_characters_total']+=len(row['explanation'])
            else:
                assert row['predicted']==''
                person_invalid[int(row['person_id'])]+=1
                if row['parse_status']=='invalid':
                    assert parsed['parse_status']=='invalid' and row['parse_error']
                    parse_reasons[row['parse_error'].split(':')[0]]+=1
                else:assert row['parse_status']=='not_generated' and row['error']
            counts[row['gold'],row['predicted']]+=1;statuses[row['parse_status']]+=1
            if row['error']:errors[row['error']]+=1
    assert len(ids)==expected
    labels=('A_BEFORE_B','B_BEFORE_A')
    clear=sum(n for (g,p),n in counts.items() if p in labels)
    uncertain=sum(n for (g,p),n in counts.items() if p=='UNCERTAIN')
    absent=sum(n for (g,p),n in counts.items() if p=='')
    assert clear+uncertain+absent==expected
    correct=sum(counts[label,label] for label in labels)
    def f1(include_uncertain=False,include_absent=False):
        scores=[]
        for label in labels:
            tp=counts[label,label];fp=sum(n for (g,p),n in counts.items() if p==label and g!=label)
            fn=sum(n for (g,p),n in counts.items() if g==label and p in labels and p!=label)
            if include_uncertain:fn+=counts[label,'UNCERTAIN']
            if include_absent:fn+=counts[label,'']
            scores.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)
        return sum(scores)/2
    checks=dict(pairwise_accuracy_clear=correct/clear if clear else None,macro_f1_clear=f1() if clear else None,
                coverage_clear=clear/expected,pairwise_accuracy_all=correct/expected,macro_f1_all=f1(True,True),
                pairwise_accuracy_valid_json=correct/(clear+uncertain) if clear+uncertain else None,
                macro_f1_valid_json=f1(True) if clear+uncertain else None)
    for key,value in checks.items():
        assert metrics[key] is None if value is None else math.isclose(value,metrics[key],abs_tol=1e-12),key
    assert metrics['uncertain']==uncertain and metrics['invalid']==statuses['invalid']
    assert metrics['errors']==sum(errors.values())
    people=[json.loads(line) for line in (run/'persons.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(people)==info['n_persons']
    evaluated=[];taus=[];ctaus=[];exact=0
    for person in people:
        if not person['n_pairs']:
            assert not person['evaluated'] and person['reason']=='no_eligible_pairs'
        elif person_invalid[person['person_id']]:
            assert not person['evaluated'] and person['reason']=='invalid_or_missing_predictions'
        else:
            assert person['evaluated'];evaluated.append(person)
            events=dict(db.execute('SELECT event_id,year FROM events WHERE person_id=?',(person['person_id'],)))
            order=person['predicted_event_ids'];assert len(order)==len(events) and set(order)==set(events)
            years=[events[e] for e in order];comparable=concordant=0
            for a,b in itertools.combinations(years,2):
                if a!=b:comparable+=1;concordant+=a<b
            tau=(2*concordant-comparable)/math.sqrt(comparable*math.comb(len(years),2))
            ctau=(2*concordant-comparable)/comparable
            assert math.isclose(tau,person['kendall_tau_b'],abs_tol=1e-12)
            assert math.isclose(ctau,person['kendall_tau_comparable'],abs_tol=1e-12)
            taus.append(tau);ctaus.append(ctau);exact+=years==sorted(years)
    assert len(evaluated)==metrics['n_evaluated_persons'] and exact==metrics['exact_match_count']
    for key,value in [('kendall_tau_b_mean',sum(taus)/len(taus) if taus else None),
                      ('kendall_tau_comparable_mean',sum(ctaus)/len(ctaus) if ctaus else None),
                      ('exact_match',exact/len(evaluated) if evaluated else None)]:
        assert metrics[key] is None if value is None else math.isclose(value,metrics[key],abs_tol=1e-12),key
    ref=sqlite3.connect((reference/'predictions.sqlite3').as_uri()+'?mode=ro',uri=True)
    hashes={}
    for name,query in [('events','SELECT event_id,person_id,source_row,year,text FROM events ORDER BY event_id'),
                       ('pairs','SELECT pair_id,person_id,event_a,event_b,unique_low,unique_high,length_hint FROM pairs ORDER BY pair_id')]:
        digests=[]
        for connection in (db,ref):
            digest=hashlib.sha256()
            for row in connection.execute(query):digest.update((json.dumps(row,ensure_ascii=False)+'\n').encode())
            digests.append(digest.hexdigest())
        assert digests[0]==digests[1],name
        hashes[name]=digests[0]
    db.close();ref.close()
    protected=read_json(before)['files'];changed=[];known={r['path'].casefold() for r in protected}
    for record in protected:
        path=root/record['path']
        if not path.is_file() or path.stat().st_size!=record['bytes'] or sha256(path)!=record['sha256']:changed.append(record['path'])
    added=[]
    for path in root.rglob('*'):
        if path.is_file() and not path.is_relative_to(here) and '.git' not in path.relative_to(root).parts:
            if path.relative_to(root).as_posix().casefold() not in known:added.append(path.relative_to(root).as_posix())
    result=dict(verified_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),n_pairs=expected,
                n_clear=clear,n_uncertain=uncertain,n_absent_labels=absent,statuses=dict(statuses),errors=dict(errors),
                parse_reasons=dict(parse_reasons),generation_quality_diagnostics=dict(quality),
                recomputed_metrics=checks,n_evaluated_persons=len(evaluated),
                exact_match_count=exact,protected_files_checked=len(protected),changed_protected_files=changed,
                added_files_outside_scope=added,reference_comparison=dict(reference_run=str(reference),
                identical_events_and_oriented_pairs=True,canonical_input_hashes=hashes),passed=not changed and not added)
    destination=here/('audit_after_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.json')
    write_json(destination,result)
    print(json.dumps(dict(report=str(destination),**result),ensure_ascii=False,indent=2))
    assert result['passed'],'Protected files changed or files created outside CoT/'


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,required=True);ap.add_argument('--before',type=Path,required=True)
    ap.add_argument('--reference-run',type=Path,required=True)
    args=ap.parse_args();verify(args.run,args.before,args.reference_run)
