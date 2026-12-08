"""Partition saved Qwen prompt predictions on the existing person-disjoint split."""
import csv
import hashlib
import json
import math
import sqlite3
from collections import defaultdict
from pathlib import Path

from scipy.stats import kendalltau

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
FT = ROOT / 'model/qwen/fine_tune/runs/sft_lora_4epochs_20261024_01'
OLD = {
    'zero_shot': ROOT / 'model/qwen/zero_shot/runs/all_data_20261022_01',
    'few_shot': ROOT / 'model/qwen/few_shot/runs/all_data_3shot_20261023_01',
    'cot': ROOT / 'model/qwen/CoT/runs/all_data_20261023_01',
}
LABELS = ('B_BEFORE_A', 'A_BEFORE_B')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def score(matrix, invalid):
    n = sum(sum(r) for r in matrix) + sum(invalid)
    correct = matrix[0][0] + matrix[1][1]
    f1 = []
    for k in (0, 1):
        tp = matrix[k][k]
        fp = matrix[1-k][k]
        fn = matrix[k][1-k]
        # Invalid predictions are assigned to their gold class as false negatives.
        fn += invalid[k]
        f1.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)
    return dict(n_pairs=n, pairwise_accuracy=correct/n, macro_f1=sum(f1)/2,
                correct=correct, confusion_matrix=matrix, invalid_by_gold=invalid)


def ranking(db, split, predictions):
    result = []
    for pid, name, tie_order in db.execute('SELECT person_id,name,tie_order FROM persons WHERE split=? ORDER BY person_id', (split,)):
        events = db.execute('SELECT event_id,year,source_row FROM events WHERE person_id=? ORDER BY event_id', (pid,)).fetchall()
        pairs = db.execute('SELECT pair_id,event_a,event_b FROM pairs WHERE person_id=?', (pid,)).fetchall()
        if not pairs or any(pair_id not in predictions or predictions[pair_id] not in LABELS for pair_id,_,_ in pairs):
            continue
        wins = {eid: 0 for eid,_,_ in events}
        for pair_id,a,b in pairs:
            wins[a if predictions[pair_id] == LABELS[1] else b] += 1
        tie = {row:i for i,row in enumerate(json.loads(tie_order))}
        ordered = sorted(events, key=lambda e:(-wins[e[0]],tie[e[2]]))
        ranks = {eid:i for i,(eid,_,_) in enumerate(ordered)}
        tau = float(kendalltau([year for _,year,_ in events], [ranks[eid] for eid,_,_ in events]).statistic)
        if not math.isfinite(tau):
            continue
        years = [year for _,year,_ in ordered]
        result.append(dict(person_id=pid, person=name, n_pairs=len(pairs),
                           kendall_tau_b=tau, exact_match=all(a<=b for a,b in zip(years,years[1:]))))
    return result


def main():
    OUT.mkdir(exist_ok=True)
    manifest = json.loads((FT/'data/manifest.json').read_text(encoding='utf-8'))
    source = ROOT/'data process/data_ai.csv'
    assert digest(source) == manifest['source_sha256'], 'Source CSV changed'
    db = sqlite3.connect(f'file:{(FT/"data/dataset.sqlite3").as_posix()}?mode=ro', uri=True)
    pairs = {}
    target = {}
    for pair_id, person_id, split, a, b, gold in db.execute('''SELECT p.pair_id,p.person_id,p.split,a.source_row,b.source_row,p.label
      FROM pairs p JOIN events a ON a.event_id=p.event_a JOIN events b ON b.event_id=p.event_b'''):
        pairs[(min(a,b),max(a,b))] = (pair_id,person_id,split,a,b,gold)
        target[pair_id] = (person_id,split,a,b,gold)
    print(f'target pairs={len(pairs)}', flush=True)
    for variant, old in OLD.items():
        out = OUT/variant
        out.mkdir(exist_ok=True)
        info = json.loads((old/'data_info.json').read_text(encoding='utf-8'))
        assert info['source_sha256'] == manifest['source_sha256']
        config = json.loads((old/'config.json').read_text(encoding='utf-8'))
        provenance = dict(variant=variant, model_id=config['model_id'], source_predictions=str(old/'predictions.csv'),
                          source_predictions_sha256=digest(old/'predictions.csv'), split_file=str(FT/'data/person_splits.jsonl'),
                          split_file_sha256=digest(FT/'data/person_splits.jsonl'), target_manifest=str(FT/'data/manifest.json'),
                          target_dataset=str(FT/'data/dataset.sqlite3'), pair_policy='Only exact source-row pair matches; flip prediction on reversed orientation')
        save(out/'provenance.json',provenance)
        writers = {}; files = {}; matrix = {}; invalid = {}; counts = {}; predictions = {}
        for split in ('train','validation','test'):
            f=(out/f'{split}_predictions.csv').open('w',encoding='utf-8',newline='')
            files[split]=f
            w=csv.writer(f)
            w.writerow(['pair_id','person_id','event_a_source_row','event_b_source_row','predicted','gold','source_pair_id','source_parse_status'])
            writers[split]=w; matrix[split]=[[0,0],[0,0]];invalid[split]=[0,0]
            counts[split]=dict(uncertain=0,parse_invalid=0,missing=0)
        unmatched=0; seen=set(); total=0
        with (old/'predictions.csv').open(encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                total+=1
                a,b=int(row['source_row_a']),int(row['source_row_b'])
                match=pairs.get((min(a,b),max(a,b)))
                if match is None:
                    unmatched+=1;continue
                pair_id,pid,split,ta,tb,gold=match
                if pair_id in seen:raise ValueError(f'duplicate target pair: {pair_id}')
                seen.add(pair_id)
                original_gold=row['gold']
                flipped=(a,b)!=(ta,tb)
                expected = LABELS[1-gold] if flipped else LABELS[gold]
                if original_gold!=expected:raise ValueError(f'Gold mismatch: {variant} pair {pair_id}')
                raw=row.get('predicted','')
                pred = LABELS[1-LABELS.index(raw)] if flipped and raw in LABELS else raw
                if pred in LABELS:matrix[split][gold][LABELS.index(pred)]+=1
                else:
                    invalid[split][gold]+=1
                    if pred=='UNCERTAIN':counts[split]['uncertain']+=1
                    else:counts[split]['parse_invalid']+=1
                predictions[pair_id]=pred
                writers[split].writerow([pair_id,pid,ta,tb,pred,LABELS[gold],row['pair_id'],row.get('parse_status','')])
                if total%200000==0:print(f'{variant}: {total}',flush=True)
        for f in files.values():f.close()
        if total != info['n_pairs']:raise ValueError(f'Incomplete source predictions: {variant} {total}')
        if unmatched != total-len(pairs):raise ValueError(f'Unmatched target pairs: {variant} {unmatched}')
        for split in ('train','validation','test'):
            expected=manifest['splits'][split]['pairs']
            actual=sum(sum(r) for r in matrix[split])+sum(invalid[split])
            if actual!=expected:raise ValueError(f'{variant} {split}: {actual} != {expected}')
            people=ranking(db,split,predictions)
            with (out/f'{split}_persons.jsonl').open('w',encoding='utf-8') as f:
                for p in people:f.write(json.dumps(p,ensure_ascii=False)+'\n')
            m=dict(variant=variant,model_id=config['model_id'],split=split,scope='person-disjoint partition of saved all-source inference',
                   **score(matrix[split],invalid[split]),excluded_source_pairs=unmatched,
                   excluded_same_year_pairs=manifest['splits'][split]['same_year_pairs_excluded'],
                   **counts[split],ranking_evaluated_persons=len(people),
                   kendall_tau_b_mean=sum(p['kendall_tau_b'] for p in people)/len(people) if people else None,
                   exact_match_count=sum(p['exact_match'] for p in people),
                   exact_match=sum(p['exact_match'] for p in people)/len(people) if people else None,
                   invalid_policy='Invalid/UNCERTAIN count wrong in accuracy and as false negatives in macro-F1; ranking only persons with every pair valid',
                   checkpoint=str(old/'model_provenance.json'), predictions=str(out/f'{split}_predictions.csv'))
            save(out/f'{split}_metrics.json',m)
            print(json.dumps({k:m[k] for k in ('variant','split','n_pairs','pairwise_accuracy','macro_f1','uncertain','parse_invalid')},ensure_ascii=False),flush=True)
    db.close()


if __name__=='__main__':main()
