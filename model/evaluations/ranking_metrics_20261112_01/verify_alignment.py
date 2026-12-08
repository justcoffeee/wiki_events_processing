"""Read-only checks that compared runs use matching pairs and split labels."""
import csv
import hashlib
import json
import sqlite3
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
BASE=ROOT/'model/evaluations/lstm_qwen_train_test_20261105_01'
QFT=ROOT/'model/qwen/fine_tune/runs/sft_lora_4epochs_20261024_01'
FULL=[
    'model/qwen/zero_shot/runs/all_data_20261022_01',
    'model/qwen/few_shot/runs/all_data_3shot_20261023_01',
    'model/qwen/CoT/runs/all_data_20261023_01',
    'model/Llama/zero_shot/runs/all_data_20261026_01',
    'model/Llama/few_shot/runs/all_data_20261028_01',
    'model/Llama/CoT_zero_shot/runs/all_data_20261029_04',
]
QUERY='''SELECT p.pair_id,a.source_row,b.source_row FROM pairs p
  JOIN events a ON a.event_id=p.event_a JOIN events b ON b.event_id=p.event_b ORDER BY p.pair_id'''


def ro(path):
    return sqlite3.connect(f'file:{path.resolve().as_posix()}?mode=ro',uri=True)


def main():
    source=ROOT/'data process/data_ai.csv'
    sha=hashlib.file_digest(source.open('rb'),'sha256').hexdigest()
    manifest=json.loads((QFT/'data/manifest.json').read_text(encoding='utf-8'))
    assert sha==manifest['source_sha256']
    baserun=ROOT/FULL[0]
    base=ro(baserun/'predictions.sqlite3')
    full=[]
    for p in FULL[1:]:
        other=ro(ROOT/p/'predictions.sqlite3')
        n=mismatch=0
        for a,b in zip(base.execute(QUERY),other.execute(QUERY),strict=True):
            n+=1;mismatch+=a!=b
        assert n==796766 and mismatch==0,(p,n,mismatch)
        full.append(dict(run=p,pairs=n,mismatched_pair_ids_or_source_rows=mismatch))
        other.close()
    base.close()
    db=ro(QFT/'data/dataset.sqlite3')
    splits=[]
    for split in ('train','validation','test'):
        expected=dict(db.execute('SELECT pair_id,label FROM pairs WHERE split=?',(split,)))
        for variant in ('zero_shot','few_shot','cot'):
            path=BASE/variant/f'{split}_predictions.csv'
            seen=set();bad_gold=0
            with path.open(encoding='utf-8-sig',newline='') as f:
                for row in csv.DictReader(f):
                    pid=int(row['pair_id']);assert pid in expected and pid not in seen
                    seen.add(pid)
                    bad_gold+=row['gold']!=('A_BEFORE_B' if expected[pid]==1 else 'B_BEFORE_A')
            assert len(seen)==len(expected) and bad_gold==0,(variant,split,len(seen),bad_gold)
            splits.append(dict(variant=variant,split=split,pairs=len(seen),missing=0,gold_mismatch=0))
    db.close()
    output=dict(source_sha256=sha,all_source_pair_alignment=full,qwen_partition_alignment=splits)
    (OUT/'pair_alignment.json').write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Verified full-source and split pair alignment',len(full),len(splits),flush=True)


if __name__=='__main__':main()
