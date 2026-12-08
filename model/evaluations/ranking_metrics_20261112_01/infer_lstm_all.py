"""Inference only: recover missing per-epoch LSTM predictions from saved checkpoints."""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

ROOT=Path(__file__).resolve().parents[3]
RUN=ROOT/'model/LSTM/runs/all_data_4epochs_01'
OUT=Path(__file__).resolve().parent/'lstm_all'
sys.path.insert(0,str(ROOT/'model/LSTM'))
from network import PairBiLSTM


def main():
    OUT.mkdir(exist_ok=True)
    cfg=json.loads((RUN/'config.json').read_text(encoding='utf-8'))
    vocab=json.loads((RUN/'vocab.json').read_text(encoding='utf-8'))
    data=np.load(RUN/'prepared.npz')
    event_rows=[json.loads(s) for s in (RUN/'events.jsonl').open(encoding='utf-8')]
    persons=json.loads((RUN/'persons.json').read_text(encoding='utf-8'))
    assert len(event_rows)==len(data['token_offsets'])-1
    ids=data['token_ids']; offsets=data['token_offsets']
    seqs=[torch.from_numpy(ids[offsets[i]:offsets[i+1]].astype(np.int64)) for i in range(len(offsets)-1)]
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(4)
    a=data['a']; b=data['b']; labels=data['labels']; po=data['pair_offsets']
    # Original training set has both directions; save one per unordered pair.
    selected=np.flatnonzero(a<b)
    assert len(selected)==796766
    start=time.monotonic()
    for epoch in range(1,5):
        target=OUT/f'epoch_{epoch}_predictions.csv'
        if target.exists():
            print(f'Existing output preserved: {target}',flush=True)
            continue
        model=PairBiLSTM(len(vocab),cfg['embedding_dim'],cfg['hidden_size'],cfg['classifier_dim'],cfg['dropout']).to(device)
        raw=torch.load(RUN/f'checkpoint_epoch_{epoch:02d}.pt',map_location='cpu',weights_only=False)
        model.load_state_dict(raw['model_state'] if 'model_state' in raw else raw['model'])
        model.eval()
        reps=[]
        with torch.inference_mode():
            for i in range(0,len(seqs),512):
                block=seqs[i:i+512]
                x=pad_sequence(block,batch_first=True,padding_value=0).to(device)
                lens=torch.tensor([len(s) for s in block],dtype=torch.long)
                reps.append(model.encode(x,lens).cpu())
        reps=torch.cat(reps).to(device)
        tmp=OUT/f'.epoch_{epoch}_predictions.csv.tmp'
        count=0
        with tmp.open('w',encoding='utf-8',newline='') as f,torch.inference_mode():
            writer=csv.writer(f);writer.writerow(['person','event_a_source_row','event_b_source_row','year_a','year_b','predicted','gold'])
            for k in range(0,len(selected),16384):
                idx=selected[k:k+16384]
                aa=torch.from_numpy(a[idx].astype(np.int64)).to(device)
                bb=torch.from_numpy(b[idx].astype(np.int64)).to(device)
                pred=model.compare(reps,aa,bb).argmax(-1).cpu().numpy()
                for j,q in zip(idx,pred):
                    ea,eb=event_rows[a[j]],event_rows[b[j]]
                    writer.writerow([ea['person'],ea['source_line'],eb['source_line'],ea['year'],eb['year'],
                                     'A_BEFORE_B' if q==1 else 'B_BEFORE_A','A_BEFORE_B' if labels[j]==1 else 'B_BEFORE_A'])
                count+=len(idx)
                if count%131072<16384:
                    print(f'epoch {epoch}/4 {count}/{len(selected)} elapsed={time.monotonic()-start:.1f}s output={target}',flush=True)
        tmp.replace(target)
        print(f'Completed epoch {epoch}: {count} predictions in {target}',flush=True)
        del model,reps
        if device=='cuda':torch.cuda.empty_cache()


if __name__=='__main__':main()
