"""Ask each trained model about every pair in the opposite order (B, A). No training.

  python -X utf8 swap.py phobert | lstm | qwen [--shard 0 --shards 2] [--limit N]

Columns: forward / reverse = P(first event shown happens before the second).
"""
import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EVAL = ROOT / 'model/evaluations'
RUN = ROOT / 'model/qwen/fine_tune/runs/sft_lora_4epochs_20261024_01'
sys.dont_write_bytecode = True
sys.path.insert(0, str(EVAL / 'phobert_clean_test_20261231_01'))
import infer  # noqa: E402


def write(name, rows):
    with (HERE / f'{name}_swap.csv').open('w', encoding='utf-8', newline='') as f:
        out = csv.writer(f)
        out.writerow(['pair_id', 'forward', 'reverse'])
        out.writerows(rows)


def test_pairs():
    with infer.database() as db:
        events = {r[0]: r[1] for r in db.execute('SELECT event_id,text FROM events')}
        pairs = db.execute("SELECT pair_id,event_a,event_b FROM pairs WHERE split='test' ORDER BY pair_id").fetchall()
    return events, pairs


def phobert(args):
    events, _ = test_pairs()
    saved = infer.read_csv(infer.HERE / 'epoch_1_all_digits_predictions.csv')[:args.limit]
    predict, _, _ = infer.predictor(1)
    reverse = predict([events[int(r['event_b'])] for r in saved], [events[int(r['event_a'])] for r in saved])
    return [(r['pair_id'], r['probability_a_before_b'], p) for r, p in zip(saved, reverse)]


def lstm(args):
    import torch
    from torch.nn.utils.rnn import pad_sequence
    sys.path.insert(0, str(ROOT / 'model/LSTM'))
    from network import PairBiLSTM
    base = EVAL / 'lstm_qwen_train_test_20261105_01/lstm'
    cfg = json.loads((base / 'config.json').read_text(encoding='utf-8'))
    vocab = json.loads((base / 'vocab.json').read_text(encoding='utf-8'))
    events, pairs = test_pairs()
    pairs = pairs[:args.limit]
    ids = sorted({e for p in pairs for e in p[1:]})
    at = {e: i for i, e in enumerate(ids)}
    seqs = [torch.tensor([vocab.get(t, 1) for t in re.findall(r'<mask>|\w+|[^\w\s]', events[e].casefold())] or [1]) for e in ids]
    model = PairBiLSTM(len(vocab), cfg['embedding_dim'], cfg['hidden_size'], cfg['classifier_dim'], cfg['dropout'])
    model.load_state_dict(torch.load(base / 'checkpoint_epoch_04.pt', map_location='cpu', weights_only=False)['model'])
    model.eval()
    with torch.inference_mode():
        reps = torch.cat([model.encode(pad_sequence(seqs[k:k + 512], batch_first=True), torch.tensor([len(s) for s in seqs[k:k + 512]]))
                          for k in range(0, len(seqs), 512)])
        a, b = (torch.tensor([at[p[i]] for p in pairs]) for i in (1, 2))
        f, r = (model.compare(reps, x, y).softmax(-1)[:, 1].tolist() for x, y in ((a, b), (b, a)))
    return [(p[0], x, y) for p, x, y in zip(pairs, f, r)]


def qwen(args):
    """Same prompt, tokens, batching and likelihood comparison as the original LoRA evaluation."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer
    sys.path.insert(0, str(RUN / 'code'))
    from common import read
    from encoding import Encoded, collate, prefix_ids
    from engine import batches_from_order, completion_logits, load_model, seed_all
    cfg, tokens = read(RUN / 'config.json'), read(RUN / 'tokens/manifest.json')
    tok = AutoTokenizer.from_pretrained(cfg['model_path'], local_files_only=True)
    events, pairs = test_pairs()
    original = Encoded('test')

    class Data:
        """Reversed prompts in the layout collate() expects; `forward=True` rebuilds the original for checking."""
        def __init__(self, forward):
            chosen = [(events[p[1]], events[p[2]]) if forward else (events[p[2]], events[p[1]]) for p in pairs]
            self.prefix = [ids for k in range(0, len(chosen), 512) for ids in prefix_ids(tok, chosen[k:k + 512])]
            self.index = np.array([[p[0], 0, len(x) + 4, len(x), 0] for p, x in zip(pairs, self.prefix)])
        def row(self, i):
            return self.prefix[i] + tokens['suffix_ids'][0], len(self.prefix[i]), 0

    pairs = pairs[:args.limit]
    check = Data(True)
    for i in range(0, len(pairs), max(1, len(pairs) // 500)):
        ids, prefix, _ = original.row(i)
        assert original.index[i, 0] == pairs[i][0] and ids[:prefix] == check.prefix[i], 'prompt differs from the original run'
    del check
    data = Data(False)
    order = np.argsort(data.index[:, 2], kind='stable')
    plan = batches_from_order(data, order, cfg['eval_batch_size'], cfg['eval_batch_tokens'])[args.shard::args.shards]
    seed_all(cfg['seed'])
    model = load_model(cfg, adapter=str(RUN / 'checkpoints/epoch_1/adapter')).eval()
    saved = {int(r['pair_id']): float(r['log_likelihood_a']) - float(r['log_likelihood_b'])
             for r in infer.read_csv(RUN / 'evaluation/test/predictions.csv')}
    sigmoid = lambda z: float(1 / (1 + np.exp(-z)))
    rows, start, last = [], time.time(), time.time()
    with torch.inference_mode():
        for n, batch in enumerate(plan, 1):
            scores = []
            for candidate in (0, 1):
                inputs = collate(data, batch, tokens['pad_token_id'], 'cuda', replace_class=candidate)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits, targets, owners = completion_logits(model, inputs)
                values = -F.cross_entropy(logits, targets, reduction='none')
                scores.append(torch.zeros(len(batch), device='cuda').scatter_add_(0, owners, values).cpu().numpy())
            for i, margin in zip(batch, scores[1] - scores[0]):
                pair = pairs[i][0]
                rows.append((pair, sigmoid(saved[pair]), sigmoid(float(margin))))
            if time.time() - last > 60:
                last = time.time()
                print(f'{n}/{len(plan)} batches, {len(rows)} pairs, {len(rows) / (last - start):.0f}/s', flush=True)
    print(f'{len(rows)} pairs in {time.time() - start:.0f}s')
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=('phobert', 'lstm', 'qwen'))
    parser.add_argument('--limit', type=int)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    args = parser.parse_args()
    result = globals()[args.model](args)
    suffix = f'_{args.shard}of{args.shards}' if args.shards > 1 else ''
    write(args.model + ('_smoke' if args.limit else '') + suffix, sorted(result, key=lambda r: int(r[0])))
