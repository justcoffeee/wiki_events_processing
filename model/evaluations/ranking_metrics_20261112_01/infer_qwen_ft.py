"""Resumable inference of missing Qwen fine-tune epoch/split predictions.

Reads frozen tokens and adapters; writes only under ranking_metrics_20261112_01.
"""
import argparse
import csv
import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[3]
RUN=ROOT/'model/qwen/fine_tune/runs/sft_lora_4epochs_20261024_01'
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(RUN/'code'))
from common import read,now,digest
from encoding import Encoded,collate
from engine import completion_logits,eval_plan,load_model,macro_f1,seed_all

LABELS=('B_BEFORE_A','A_BEFORE_B')


def atomic(path,value):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    temp.replace(path)


def finish(db,split,epoch,out,adapter):
    manifest=read(RUN/'data/manifest.json');expected=manifest['splits'][split]['pairs']
    matrix=[[0,0],[0,0]]
    for y,q,n in db.execute('SELECT gold,predicted,COUNT(*) FROM predictions GROUP BY gold,predicted'):
        matrix[y][q]+=n
    assert sum(map(sum,matrix))==expected
    source=sqlite3.connect(f'file:{(RUN/"data/dataset.sqlite3").resolve().as_posix()}?mode=ro',uri=True)
    tmp=out/'predictions.csv.tmp'
    with tmp.open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['pair_id','person_id','event_a_source_row','event_b_source_row','predicted','gold','log_likelihood_b','log_likelihood_a','status'])
        for pair_id,pid,a,b,gold in source.execute('''SELECT p.pair_id,p.person_id,a.source_row,b.source_row,p.label FROM pairs p
               JOIN events a ON a.event_id=p.event_a JOIN events b ON b.event_id=p.event_b WHERE p.split=? ORDER BY p.pair_id''',(split,)):
            q,y,sb,sa=db.execute('SELECT predicted,gold,score_b,score_a FROM predictions WHERE pair_id=?',(pair_id,)).fetchone()
            assert y==gold
            writer.writerow([pair_id,pid,a,b,LABELS[q],LABELS[y],sb,sa,'valid_binary_likelihood'])
    tmp.replace(out/'predictions.csv')
    source.close()
    m=dict(epoch=epoch,split=split,model_id=read(RUN/'config.json')['model_id'],n_pairs=expected,
           pairwise_accuracy=(matrix[0][0]+matrix[1][1])/expected,macro_f1=macro_f1(matrix),
           confusion_matrix=matrix,invalid_predictions=0,uncertain=0,parse_invalid=0,
           checkpoint=str(adapter),predictions=str(out/'predictions.csv'),
           split_manifest=str(RUN/'data/manifest.json'),complete=True)
    atomic(out/'metrics.json',m)
    atomic(out/'completion.json',dict(complete=True,utc=now(),rows=expected))
    print(json.dumps(m),flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--epoch',type=int,choices=(2,3,4),required=True)
    ap.add_argument('--split',choices=('validation','test','train'),required=True)
    args=ap.parse_args()
    out=OUT/f'qwen_ft_epoch_{args.epoch}_{args.split}'
    out.mkdir(exist_ok=True)
    adapter=RUN/'checkpoints'/f'epoch_{args.epoch}'/'adapter'
    cfg=read(RUN/'config.json')
    provenance=dict(adapter=str(adapter),adapter_sha256=digest(adapter/'adapter_model.safetensors'),
                    config=str(RUN/'config.json'),config_sha256=digest(RUN/'config.json'),
                    split=args.split,split_sha256=digest(RUN/'data/person_splits.jsonl'))
    if (out/'provenance.json').exists():assert read(out/'provenance.json')==provenance
    else:atomic(out/'provenance.json',provenance)
    if (out/'completion.json').exists():
        print('Already complete',flush=True);return
    db=sqlite3.connect(out/'predictions.sqlite3')
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('CREATE TABLE IF NOT EXISTS predictions(pair_id INTEGER PRIMARY KEY,predicted INTEGER,gold INTEGER,score_b REAL,score_a REAL,utc TEXT)')
    done={r[0] for r in db.execute('SELECT pair_id FROM predictions')}
    data=Encoded(args.split);plan=eval_plan(data,cfg);pad=read(RUN/'tokens/manifest.json')['pad_token_id']
    seed_all(cfg['seed']);torch.set_num_threads(4)
    model=load_model(cfg,adapter=str(adapter));model.eval()
    start=time.monotonic();last=start
    print(f'{now()} Qwen epoch {args.epoch} {args.split}: {len(done)}/{len(data)}',flush=True)
    try:
        with torch.inference_mode():
            for original in plan:
                indices=np.asarray([i for i in original if int(data.index[i,0]) not in done],dtype=np.int64)
                if not len(indices):continue
                scores=[]
                for candidate in (0,1):
                    batch=collate(data,indices,pad,'cuda',replace_class=candidate)
                    with torch.autocast('cuda',dtype=torch.bfloat16):logits,targets,owners=completion_logits(model,batch)
                    values=-F.cross_entropy(logits,targets,reduction='none')
                    score=torch.zeros(len(indices),dtype=torch.float32,device='cuda').scatter_add_(0,owners,values)
                    scores.append(score.cpu().numpy())
                    del batch,logits,targets,owners,values,score
                matrix=np.stack(scores,axis=1);predicted=matrix.argmax(axis=1)
                assert np.isfinite(matrix).all()
                rows=[(int(data.index[i,0]),int(q),int(data.index[i,4]),float(s[0]),float(s[1]),now()) for i,q,s in zip(indices,predicted,matrix)]
                db.executemany('INSERT INTO predictions VALUES(?,?,?,?,?,?)',rows);db.commit();done.update(r[0] for r in rows)
                if time.monotonic()-last>=30 or len(done)==len(data):
                    elapsed=time.monotonic()-start
                    progress=dict(utc=now(),epoch=args.epoch,split=args.split,processed=len(done),expected=len(data),
                                  elapsed_seconds=elapsed,rate_pairs_per_second=(len(done)/elapsed if elapsed else None),
                                  errors=0,checkpoint=str(adapter))
                    atomic(out/'progress.json',progress);print(json.dumps(progress),flush=True);last=time.monotonic()
        finish(db,args.split,args.epoch,out,adapter)
    except BaseException as e:
        atomic(out/'failure.json',dict(utc=now(),error=repr(e),processed=len(done)))
        raise
    finally:db.close()


if __name__=='__main__':main()
