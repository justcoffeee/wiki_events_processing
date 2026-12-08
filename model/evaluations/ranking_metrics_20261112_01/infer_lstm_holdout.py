"""Recover missing LSTM holdout epoch predictions; no training or source edits."""
import csv
import argparse
import json
import re
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'model/evaluations/lstm_qwen_train_test_20261105_01/lstm'
DB=ROOT/'model/qwen/fine_tune/runs/sft_lora_4epochs_20261024_01/data/dataset.sqlite3'
OUT=Path(__file__).resolve().parent/'lstm_holdout'
sys.path.insert(0,str(ROOT/'model/LSTM'))
from network import PairBiLSTM

TOKEN_PATTERN=r'<mask>|\w+|[^\w\s]'
LABELS=('B_BEFORE_A','A_BEFORE_B')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--epoch',type=int,choices=(1,2,3,4))
    args=ap.parse_args()
    OUT.mkdir(exist_ok=True)
    cfg=json.loads((BASE/'config.json').read_text(encoding='utf-8'))
    vocab=json.loads((BASE/'vocab.json').read_text(encoding='utf-8'))
    db=sqlite3.connect(f'file:{DB.resolve().as_posix()}?mode=ro',uri=True)
    events=list(db.execute('SELECT event_id,person_id,source_row,year,text FROM events ORDER BY event_id'))
    event_index={eid:i for i,(eid,*_) in enumerate(events)}
    seqs=[torch.tensor([vocab.get(t,1) for t in re.findall(TOKEN_PATTERN,text.casefold(),re.UNICODE)] or [1],dtype=torch.long) for _,_,_,_,text in events]
    pairs={split:[] for split in ('train','validation','test')}
    for pair_id,pid,split,a,b,gold in db.execute('SELECT pair_id,person_id,split,event_a,event_b,label FROM pairs ORDER BY pair_id'):
        pairs[split].append((pair_id,pid,event_index[a],event_index[b],gold))
    torch.set_num_threads(4);device='cpu'
    start=time.monotonic()
    for epoch in ([args.epoch] if args.epoch else (1,2,3,4)):
        model=PairBiLSTM(len(vocab),cfg['embedding_dim'],cfg['hidden_size'],cfg['classifier_dim'],cfg['dropout'])
        checkpoint=torch.load(BASE/f'checkpoint_epoch_{epoch:02d}.pt',map_location='cpu',weights_only=False)
        model.load_state_dict(checkpoint['model']);model.eval()
        reps=[]
        with torch.inference_mode():
            for k in range(0,len(seqs),512):
                block=seqs[k:k+512]
                x=pad_sequence(block,batch_first=True,padding_value=0)
                lengths=torch.tensor([len(s) for s in block],dtype=torch.long)
                reps.append(model.encode(x,lengths))
        reps=torch.cat(reps)
        for split in ('train','validation','test'):
            path=OUT/f'epoch_{epoch}_{split}_predictions.csv'
            if path.exists():
                print('Preserved',path,flush=True);continue
            tmp=path.with_suffix('.csv.tmp');n=0;loss_sum=0.;matrix=np.zeros((2,2),dtype=np.int64)
            with tmp.open('w',encoding='utf-8',newline='') as f,torch.inference_mode():
                writer=csv.writer(f);writer.writerow(['pair_id','person_id','event_a_source_row','event_b_source_row','predicted','gold'])
                for k in range(0,len(pairs[split]),16384):
                    block=pairs[split][k:k+16384]
                    a=torch.tensor([r[2] for r in block]);b=torch.tensor([r[3] for r in block]);y=torch.tensor([r[4] for r in block])
                    logits=model.compare(reps,a,b);pred=logits.argmax(-1).numpy()
                    loss_sum+=F.cross_entropy(logits,y,reduction='sum').item()
                    matrix+=np.bincount((y.numpy()*2+pred),minlength=4).reshape(2,2)
                    for row,q in zip(block,pred):
                        writer.writerow([row[0],row[1],events[row[2]][2],events[row[3]][2],LABELS[int(q)],LABELS[row[4]]])
                    n+=len(block)
                    if n%131072<16384:
                        print(f'epoch {epoch} split {split}: {n}/{len(pairs[split])} elapsed={time.monotonic()-start:.1f}s',flush=True)
            tmp.replace(path)
            f1=[]
            for i in (0,1):
                tp=matrix[i,i];fp=matrix[1-i,i];fn=matrix[i,1-i]
                f1.append(2*tp/(2*tp+fp+fn))
            metric=dict(epoch=epoch,split=split,n_pairs=n,loss=loss_sum/n,pairwise_accuracy=np.trace(matrix)/n,
                        macro_f1=sum(f1)/2,confusion_matrix=matrix.tolist(),checkpoint=str(BASE/f'checkpoint_epoch_{epoch:02d}.pt'),predictions=str(path))
            (OUT/f'epoch_{epoch}_{split}_metrics.json').write_text(json.dumps(metric,indent=2),encoding='utf-8')
            print('Completed',epoch,split,n,flush=True)
        del model,reps
    db.close()


if __name__=='__main__':main()
