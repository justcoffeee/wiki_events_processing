"""Shared BiLSTM sentence encoder + pair classifier; vocabulary from train only."""
import copy
import random
import re
from collections import Counter
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from common import (LABELS, dataset, new_run, prediction_meta, read_json, read_rows,
                    save_config, seed_all, write_json, write_rows)


def tokens(text):
    return re.findall(r'<mask>|\w+|[^\w\s]', text.casefold(), re.UNICODE)


def overflows(row, max_length):
    return any(len(tokens(row[field])) > max_length for field in ('text1', 'text2'))


class PairBiLSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_size, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.encoder = nn.LSTM(embedding_dim, hidden_size, batch_first=True, bidirectional=True)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size*8, 2))

    def encode(self, ids, lengths):
        packed = pack_padded_sequence(self.embedding(ids), lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.encoder(packed)
        return torch.cat((h[-2], h[-1]), -1)

    def forward(self, a, alen, b, blen):
        a, b = self.encode(a, alen), self.encode(b, blen)
        return self.classifier(torch.cat((a, b, torch.abs(a-b), a*b), -1))


def batch_tensors(rows, vocab, max_length, device):
    result = []
    for field in ('text1', 'text2'):
        seqs = [[vocab.get(t, 1) for t in tokens(r[field])[:max_length]] or [1] for r in rows]
        lengths = torch.tensor([len(s) for s in seqs])
        ids = torch.zeros((len(seqs), int(lengths.max())), dtype=torch.long)
        for i, seq in enumerate(seqs):
            ids[i, :len(seq)] = torch.tensor(seq)
        result.extend((ids.to(device), lengths))
    return result


def train(args):
    data, sha, _ = dataset(args.dataset)
    seed_all(args.seed)
    torch.set_num_threads(args.threads)
    device = 'cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    train_rows = read_rows(data/'train_pairs.jsonl')
    val_rows = read_rows(data/'validation_pairs.jsonl')
    if any(overflows(r, args.max_length) for r in train_rows + val_rows):
        raise ValueError('BiLSTM context overflow: increase --max-length or prepare a new shared dataset with --max-event-chars')
    counts = Counter(t for r in train_rows for field in ('text1', 'text2') for t in tokens(r[field]))
    vocab = {'<pad>': 0, '<unk>': 1}
    for token, _ in counts.most_common(args.vocab_size - 2):
        if token not in vocab:
            vocab[token] = len(vocab)
    model = PairBiLSTM(len(vocab), args.embedding_dim, args.hidden_size, args.dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    out = new_run(args.out)
    save_config(out, args, dict(dataset_sha256=sha, device=device, model='BiLSTM', method='supervised'))
    write_json(out/'vocab.json', vocab)
    history, best, best_state = [], -1., None
    rng = random.Random(args.seed)
    for epoch in range(args.epochs):
        rng.shuffle(train_rows)
        model.train()
        total_loss = 0.
        for start in range(0, len(train_rows), args.batch_size):
            rows = train_rows[start:start+args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits = model(*batch_tensors(rows, vocab, args.max_length, device))
            loss = nn.functional.cross_entropy(logits, torch.tensor([r['label'] for r in rows], device=device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            total_loss += loss.item() * len(rows)
        model.eval()
        correct = 0
        with torch.inference_mode():
            for start in range(0, len(val_rows), args.batch_size):
                rows = val_rows[start:start+args.batch_size]
                pred = model(*batch_tensors(rows, vocab, args.max_length, device)).argmax(-1).tolist()
                correct += sum(q == r['label'] for q, r in zip(pred, rows))
        acc = correct / len(val_rows)
        history.append(dict(epoch=epoch+1, train_loss=total_loss/len(train_rows), validation_accuracy=acc))
        print(history[-1], flush=True)
        if acc > best:
            best, best_state = acc, copy.deepcopy({k:v.cpu() for k,v in model.state_dict().items()})
    torch.save(best_state, out/'best.pt')
    write_json(out/'history.json', history)


def predict(args):
    data, sha, _ = dataset(args.dataset)
    config = read_json(args.checkpoint/'config.json')
    if config['dataset_sha256'] != sha:
        raise ValueError('BiLSTM was trained on a different dataset')
    seed_all(args.seed)
    torch.set_num_threads(args.threads)
    device = 'cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    vocab = read_json(args.checkpoint/'vocab.json')
    model = PairBiLSTM(len(vocab), config['embedding_dim'], config['hidden_size'], config['dropout']).to(device)
    model.load_state_dict(torch.load(args.checkpoint/'best.pt', map_location=device, weights_only=True))
    model.eval()
    out = new_run(args.out)
    prediction_meta(out, data, sha, args, dict(model='BiLSTM', model_id=str(args.checkpoint), method='supervised', training_config=config))
    predictions = []
    rows = read_rows(data/f'{args.split}_pairs.jsonl')
    with torch.inference_mode():
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start+args.batch_size]
            valid = [r for r in batch if not overflows(r, config['max_length'])]
            predictions.extend(dict(pair_id=r['pair_id'], label='UNCERTAIN', error='context_overflow')
                               for r in batch if overflows(r, config['max_length']))
            if not valid:
                continue
            probs = model(*batch_tensors(valid, vocab, config['max_length'], device)).softmax(-1)[:, 1].tolist()
            predictions.extend(dict(pair_id=r['pair_id'], label=LABELS[int(p > .5)], probability_a_before_b=p)
                               for r, p in zip(valid, probs))
    write_rows(out/'predictions.jsonl', predictions)
