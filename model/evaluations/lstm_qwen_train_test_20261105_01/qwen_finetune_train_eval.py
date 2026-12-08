"""Resumable train inference for the validation-selected Qwen LoRA adapter."""
import csv
import hashlib
import json
import math
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import kendalltau

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent/'qwen_fine_tune'
RUN=ROOT/'model/qwen/fine_tune/runs/sft_lora_4epochs_20261024_01'
sys.path.insert(0,str(RUN/'code'))
from common import read,now,digest
from encoding import Encoded,collate
from engine import completion_logits,eval_plan,load_model,macro_f1,seed_all

LABELS=('B_BEFORE_A','A_BEFORE_B')

def atomic(path,value):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    temp.replace(path)

def rank(source, predictions):
    result=[]
    for pid,name,tie in source.execute("SELECT person_id,name,tie_order FROM persons WHERE split='train' ORDER BY person_id"):
        evs=source.execute('SELECT event_id,year,source_row FROM events WHERE person_id=? ORDER BY event_id',(pid,)).fetchall()
        pairs=source.execute('SELECT pair_id,event_a,event_b FROM pairs WHERE person_id=?',(pid,)).fetchall()
        if not pairs:continue
        wins={eid:0 for eid,_,_ in evs}
        for pair_id,a,b in pairs:wins[a if predictions[pair_id]==1 else b]+=1
        order={row:i for i,row in enumerate(json.loads(tie))}
        ordered=sorted(evs,key=lambda e:(-wins[e[0]],order[e[2]]))
        ranks={eid:i for i,(eid,_,_) in enumerate(ordered)}
        tau=float(kendalltau([y for _,y,_ in evs],[ranks[eid] for eid,_,_ in evs]).statistic)
        if not math.isfinite(tau):continue
        years=[y for _,y,_ in ordered]
        result.append(dict(person_id=pid,person=name,kendall_tau_b=tau,exact_match=all(a<=b for a,b in zip(years,years[1:]))))
    with (OUT/'train_persons.jsonl').open('w',encoding='utf-8') as f:
        for r in result:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    return dict(ranking_evaluated_persons=len(result),kendall_tau_b_mean=sum(r['kendall_tau_b'] for r in result)/len(result),
                exact_match_count=sum(r['exact_match'] for r in result),exact_match=sum(r['exact_match'] for r in result)/len(result))

def summarize(db):
    source=sqlite3.connect(f'file:{(RUN/"data/dataset.sqlite3").as_posix()}?mode=ro',uri=True)
    predictions={pid:pred for pid,pred in db.execute('SELECT pair_id,predicted FROM predictions')}
    manifest=read(RUN/'data/manifest.json');n=manifest['splits']['train']['pairs']
    assert len(predictions)==n
    matrix=[[0,0],[0,0]]
    for gold,pred,count in db.execute('SELECT gold,predicted,COUNT(*) FROM predictions GROUP BY gold,predicted'):
        matrix[gold][pred]+=count
    with (OUT/'train_predictions.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f);writer.writerow(['pair_id','person_id','event_a_source_row','event_b_source_row','predicted','gold','log_likelihood_b','log_likelihood_a','status'])
        for pair_id,pid,a,b,gold in source.execute("SELECT p.pair_id,p.person_id,a.source_row,b.source_row,p.label FROM pairs p JOIN events a ON a.event_id=p.event_a JOIN events b ON b.event_id=p.event_b WHERE p.split='train' ORDER BY p.pair_id"):
            pred,_,sb,sa=db.execute('SELECT predicted,gold,score_b,score_a FROM predictions WHERE pair_id=?',(pair_id,)).fetchone()
            writer.writerow([pair_id,pid,a,b,LABELS[pred],LABELS[gold],sb,sa,'valid_binary_likelihood'])
    result=dict(model_id=read(RUN/'config.json')['model_id'],variant='fine_tune_lora',split='train',
                scope='train partition seen by adapter during fitting',processed=n,n_pairs=n,expected_pairs=n,
                pairwise_accuracy=(matrix[0][0]+matrix[1][1])/n,macro_f1=macro_f1(matrix),confusion_matrix=matrix,
                invalid_predictions=0,uncertain=0,parse_invalid=0,coverage=1.0,
                excluded_same_year_pairs=manifest['splits']['train']['same_year_pairs_excluded'],
                excluded_rows=manifest['cleaning_counts'],checkpoint=read(RUN/'fit_completed.json')['best_adapter'],
                predictions=str(OUT/'train_predictions.csv'),**rank(source,predictions))
    atomic(OUT/'train_metrics.json',result)
    atomic(OUT/'completion.json',dict(complete=True,completed_utc=now(),n_predictions=n))
    source.close();print(json.dumps(result,ensure_ascii=False),flush=True)

def main():
    OUT.mkdir(exist_ok=True)
    config=read(RUN/'config.json');fit=read(RUN/'fit_completed.json')
    assert fit['epochs_completed']==4 and not fit['test_evaluated_during_training']
    provenance=dict(config=str(RUN/'config.json'),config_sha256=digest(RUN/'config.json'),
                    split_file=str(RUN/'data/person_splits.jsonl'),split_sha256=digest(RUN/'data/person_splits.jsonl'),
                    adapter=fit['best_adapter'],adapter_sha256=digest(Path(fit['best_adapter'])/'adapter_model.safetensors'),
                    evaluation_batch_size=config['eval_batch_size'],evaluation_batch_tokens=config['eval_batch_tokens'],
                    method='same binary conditional log-likelihood as saved validation/test evaluations')
    path=OUT/'provenance.json'
    if path.exists():assert read(path)==provenance
    else:atomic(path,provenance)
    if (OUT/'completion.json').exists():print('Already completed',flush=True);return
    db=sqlite3.connect(OUT/'train_predictions.sqlite3')
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('CREATE TABLE IF NOT EXISTS predictions(pair_id INTEGER PRIMARY KEY,predicted INTEGER,gold INTEGER,score_b REAL,score_a REAL,utc TEXT)')
    done={r[0] for r in db.execute('SELECT pair_id FROM predictions')}
    data=Encoded('train');plan=eval_plan(data,config);pad=read(RUN/'tokens/manifest.json')['pad_token_id']
    seed_all(config['seed']);torch.set_num_threads(4)
    model=load_model(config,adapter=fit['best_adapter']);model.eval()
    start=time.monotonic();last=start
    print(f'{now()} Qwen fine-tune train inference: {len(done)}/{len(data)}',flush=True)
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
                    progress=dict(utc=now(),processed=len(done),expected=len(data),elapsed_seconds=time.monotonic()-start,
                                  checkpoint=fit['best_adapter'],split='train',errors=0)
                    atomic(OUT/'progress.json',progress);print(json.dumps(progress),flush=True);last=time.monotonic()
        summarize(db)
    except BaseException as exc:
        atomic(OUT/'failure.json',dict(utc=now(),error=repr(exc),processed=len(done)))
        raise
    finally:db.close()

if __name__=='__main__':main()
