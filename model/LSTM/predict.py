"""Load final BiLSTM and predict a masked pair. No year feature accepted."""
import argparse
import json
from pathlib import Path
import torch
from torch.nn.utils.rnn import pad_sequence
from data import mask_time, tokenize
from network import PairBiLSTM


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--a',required=True)
    ap.add_argument('--b',required=True)
    args = ap.parse_args()
    config=json.loads((args.run/'config.json').read_text(encoding='utf-8'))
    vocab=json.loads((args.run/'vocab.json').read_text(encoding='utf-8'))
    model=PairBiLSTM(len(vocab),config['embedding_dim'],config['hidden_size'],config['classifier_dim'],config['dropout'])
    model.load_state_dict(torch.load(args.run/'model.pt',map_location='cpu',weights_only=True))
    model.eval()
    texts=[mask_time(args.a),mask_time(args.b)]
    rows=[torch.tensor([vocab.get(t,1) for t in tokenize(text)] or [1]) for text in texts]
    with torch.inference_mode():
        logits=model(pad_sequence(rows,batch_first=True),torch.tensor([len(r) for r in rows]),torch.tensor([0]),torch.tensor([1]))
        probability=logits.softmax(-1)[0,1].item()
    print(json.dumps(dict(label='A_BEFORE_B' if probability>.5 else 'B_BEFORE_A',probability_a_before_b=probability,masked_inputs=texts),ensure_ascii=False))


if __name__ == '__main__':
    main()
