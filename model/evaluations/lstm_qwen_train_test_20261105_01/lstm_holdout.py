"""Train a fresh BiLSTM on the saved Qwen person split, then evaluate train/test."""
import csv
import hashlib
import json
import math
import random
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import kendalltau
from torch.nn.utils.rnn import pad_sequence

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent/'lstm'
FT=ROOT/'model/qwen/fine_tune/runs/sft_lora_4epochs_20261024_01'
sys.path.insert(0,str(ROOT/'model/LSTM'))
from network import PairBiLSTM

LABELS=('B_BEFORE_A','A_BEFORE_B')
TOKEN_PATTERN=r'<mask>|\w+|[^\w\s]'

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def save(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def log(message):
    line=f'{time.strftime("%Y-%m-%d %H:%M:%S")} {message}'
    with (OUT/'training.log').open('a',encoding='utf-8') as f:f.write(line+'\n')
    print(line,flush=True)

def metrics(matrix,loss_sum,n):
    correct=int(matrix[0,0]+matrix[1,1])
    fs=[]
    for k in (0,1):
        tp=int(matrix[k,k]);fp=int(matrix[1-k,k]);fn=int(matrix[k,1-k])
        fs.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)
    return dict(n_pairs=n,loss=loss_sum/n,pairwise_accuracy=correct/n,macro_f1=sum(fs)/2,
                confusion_matrix=matrix.tolist())

def prepare():
    manifest=json.loads((FT/'data/manifest.json').read_text(encoding='utf-8'))
    source=ROOT/'data process/data_ai.csv'
    if sha(source)!=manifest['source_sha256']:raise ValueError('Source CSV differs from saved split')
    db=sqlite3.connect(f'file:{(FT/"data/dataset.sqlite3").as_posix()}?mode=ro',uri=True)
    people={pid:(name,split,json.loads(tie)) for pid,name,split,tie in db.execute('SELECT person_id,name,split,tie_order FROM persons')}
    events=list(db.execute('SELECT event_id,person_id,source_row,year,text FROM events ORDER BY event_id'))
    event_index={eid:i for i,(eid,*_) in enumerate(events)}
    toks=[re.findall(TOKEN_PATTERN,text.casefold(),re.UNICODE) for _,_,_,_,text in events]
    freq=Counter(t for i,row in enumerate(toks) if people[events[i][1]][1]=='train' for t in row)
    vocab={'<pad>':0,'<unk>':1,'<mask>':2}
    for token,_ in sorted(freq.items(),key=lambda z:(-z[1],z[0])):
        if len(vocab)>=40000:break
        if token not in vocab:vocab[token]=len(vocab)
    seqs=[torch.tensor([vocab.get(t,1) for t in row] or [1],dtype=torch.long) for row in toks]
    pairrows={s:[] for s in ('train','validation','test')}
    by_person=defaultdict(list)
    for pair_id,pid,split,a,b,label in db.execute('SELECT pair_id,person_id,split,event_a,event_b,label FROM pairs ORDER BY pair_id'):
        row=(pair_id,pid,event_index[a],event_index[b],label)
        pairrows[split].append(row)
        if split=='train':by_person[pid].append(row)
    for split in pairrows:
        if len(pairrows[split])!=manifest['splits'][split]['pairs']:raise ValueError(f'{split} pair count differs')
    config=dict(model='PairBiLSTM',source_model_code=str(ROOT/'model/LSTM/network.py'),source_model_code_sha256=sha(ROOT/'model/LSTM/network.py'),
                source_csv=str(source),source_sha256=sha(source),split_file=str(FT/'data/person_splits.jsonl'),
                split_sha256=sha(FT/'data/person_splits.jsonl'),split_manifest=str(FT/'data/manifest.json'),
                seed=42,epochs=4,embedding_dim=96,hidden_size=64,classifier_dim=64,dropout=.2,
                vocab_size=len(vocab),persons_per_batch=64,learning_rate=.001,weight_decay=.0001,
                gradient_clip=1.0,train_policy='Both directions for each train pair; vocabulary built on train events only',
                selection='Lowest validation loss; test evaluated once after all epochs',
                masking=manifest['masking'],missing_duplicate_same_year_policy=manifest['rows_policy']+'; '+manifest['same_year_policy'],
                split_counts=manifest['splits'])
    save(OUT/'config.json',config);save(OUT/'vocab.json',vocab)
    db.close()
    return manifest,people,events,seqs,pairrows,by_person,vocab,config

def batch_for_people(seqs,by_person,person_ids,device):
    indices=sorted({i for pid in person_ids for r in by_person[pid] for i in (r[2],r[3])})
    mapping={value:i for i,value in enumerate(indices)}
    rows=[seqs[i] for i in indices]
    ids=pad_sequence(rows,batch_first=True,padding_value=0).to(device)
    lengths=torch.tensor([len(r) for r in rows],dtype=torch.long)
    a=[];b=[];y=[]
    for pid in person_ids:
        for _,_,left,right,gold in by_person[pid]:
            a.extend((mapping[left],mapping[right]));b.extend((mapping[right],mapping[left]));y.extend((gold,1-gold))
    return ids,lengths,torch.tensor(a,device=device),torch.tensor(b,device=device),torch.tensor(y,device=device)

@torch.inference_mode()
def predict(model,seqs,rows,device,write_to=None):
    model.eval();reps=[]
    for start in range(0,len(seqs),512):
        block=seqs[start:start+512]
        ids=pad_sequence(block,batch_first=True,padding_value=0).to(device)
        lengths=torch.tensor([len(x) for x in block],dtype=torch.long)
        reps.append(model.encode(ids,lengths))
    reps=torch.cat(reps)
    matrix=np.zeros((2,2),dtype=np.int64);loss_sum=0.;preds={}
    handle=None;writer=None
    if write_to is not None:
        handle=write_to.open('w',encoding='utf-8',newline='')
        writer=csv.writer(handle);writer.writerow(['pair_id','person_id','event_a_source_row','event_b_source_row','predicted','gold'])
    try:
        for start in range(0,len(rows),16384):
            block=rows[start:start+16384]
            a=torch.tensor([r[2] for r in block],device=device)
            b=torch.tensor([r[3] for r in block],device=device)
            y=torch.tensor([r[4] for r in block],device=device)
            logits=model.compare(reps,a,b)
            loss_sum+=F.cross_entropy(logits,y,reduction='sum').item()
            pred=logits.argmax(-1).cpu().numpy()
            matrix+=np.bincount((y.cpu().numpy()*2+pred),minlength=4).reshape(2,2)
            if writer:
                for row,q in zip(block,pred):writer.writerow([row[0],row[1],EVENTS[row[2]][2],EVENTS[row[3]][2],LABELS[int(q)],LABELS[row[4]]])
            if write_to is not None:
                for row,q in zip(block,pred):preds[row[0]]=int(q)
    finally:
        if handle:handle.close()
    return metrics(matrix,loss_sum,len(rows)),preds

def rank_metrics(split,people,events,rows,preds):
    groups=defaultdict(list)
    for row in rows:groups[row[1]].append(row)
    ev_by_person=defaultdict(list)
    for eid,pid,source_row,year,_ in events:ev_by_person[pid].append((eid,source_row,year))
    output=[]
    for pid,pairs in groups.items():
        evs=ev_by_person[pid];wins={row:0 for _,row,_ in evs}
        for pair_id,_,a,b,_ in pairs:
            win=events[a][2] if preds[pair_id]==1 else events[b][2]
            wins[win]+=1
        tie={row:i for i,row in enumerate(people[pid][2])}
        ordered=sorted(evs,key=lambda e:(-wins[e[1]],tie[e[1]]))
        rank={row:i for i,(_,row,_) in enumerate(ordered)}
        tau=float(kendalltau([year for _,_,year in evs],[rank[row] for _,row,_ in evs]).statistic)
        if not math.isfinite(tau):continue
        years=[year for _,_,year in ordered]
        output.append(dict(person_id=pid,person=people[pid][0],kendall_tau_b=tau,
                           exact_match=all(a<=b for a,b in zip(years,years[1:]))))
    with (OUT/f'{split}_persons.jsonl').open('w',encoding='utf-8') as f:
        for item in output:f.write(json.dumps(item,ensure_ascii=False)+'\n')
    return dict(ranking_evaluated_persons=len(output),kendall_tau_b_mean=sum(x['kendall_tau_b'] for x in output)/len(output),
                exact_match_count=sum(x['exact_match'] for x in output),exact_match=sum(x['exact_match'] for x in output)/len(output))

def main():
    global EVENTS
    if OUT.exists():raise FileExistsError(f'New run required; preserving {OUT}')
    OUT.mkdir(parents=True)
    torch.set_num_threads(4)
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(42)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    log(f'Preparing person-disjoint split; device={device}')
    manifest,people,EVENTS,seqs,pairrows,by_person,vocab,config=prepare()
    log(f'Prepared train={len(pairrows["train"])} validation={len(pairrows["validation"])} test={len(pairrows["test"])} vocabulary={len(vocab)}')
    model=PairBiLSTM(len(vocab),96,64,64,.2).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    history=[];start_all=time.monotonic()
    for epoch in range(1,5):
        model.train();order=np.random.default_rng(42+epoch).permutation(list(by_person))
        total=0;loss_sum=0.;start=time.monotonic()
        for offset in range(0,len(order),64):
            ids,lengths,a,b,y=batch_for_people(seqs,by_person,order[offset:offset+64],device)
            optimizer.zero_grad(set_to_none=True)
            logits=model(ids,lengths,a,b)
            loss=F.cross_entropy(logits,y)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step()
            total+=len(y);loss_sum+=loss.item()*len(y)
            if offset//64%50==0:log(f'epoch={epoch}/4 train_pairs={total}/{len(pairrows["train"])*2} elapsed_s={time.monotonic()-start:.1f}')
        train,_=predict(model,seqs,pairrows['train'],device)
        validation,_=predict(model,seqs,pairrows['validation'],device)
        record=dict(epoch=epoch,optimization_loss=loss_sum/total,train=train,validation=validation,
                    train_augmentation_pairs=total,epoch_seconds=time.monotonic()-start,elapsed_seconds=time.monotonic()-start_all)
        history.append(record);save(OUT/f'epoch_{epoch:02d}_metrics.json',record);save(OUT/'history.json',history)
        torch.save(dict(epoch=epoch,model=model.state_dict(),optimizer=optimizer.state_dict(),config=config,
                        history=history,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device=='cuda' else []),
                   OUT/f'checkpoint_epoch_{epoch:02d}.pt')
        log(f'epoch={epoch}/4 train_loss={train["loss"]:.6f} val_loss={validation["loss"]:.6f} val_accuracy={validation["pairwise_accuracy"]:.6f} val_macro_f1={validation["macro_f1"]:.6f} checkpoint={OUT/f"checkpoint_epoch_{epoch:02d}.pt"}')
    best=min(history,key=lambda r:r['validation']['loss'])['epoch']
    checkpoint=OUT/f'checkpoint_epoch_{best:02d}.pt'
    model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=False)['model'])
    for split in ('train','test'):
        m,preds=predict(model,seqs,pairrows[split],device,OUT/f'{split}_predictions.csv')
        m.update(rank_metrics(split,people,EVENTS,pairrows[split],preds))
        m.update(split=split,model='LSTM',checkpoint=str(checkpoint),excluded_same_year_pairs=manifest['splits'][split]['same_year_pairs_excluded'],
                 excluded_rows=manifest['cleaning_counts'],invalid_predictions=0,uncertain=0,predictions=str(OUT/f'{split}_predictions.csv'))
        save(OUT/f'{split}_metrics.json',m)
        log(f'{split} accuracy={m["pairwise_accuracy"]:.6f} macro_f1={m["macro_f1"]:.6f} n={m["n_pairs"]}')
    save(OUT/'completion.json',dict(epochs=4,selected_epoch=best,checkpoint=str(checkpoint),selection='validation loss',
                                    total_seconds=time.monotonic()-start_all))
    log(f'Completed 4 epochs; selected epoch={best} by validation loss')

if __name__=='__main__':main()
