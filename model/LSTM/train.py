"""Train all valid data for exactly four epochs; every metric is TRAIN ONLY."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import csv
import datetime
import importlib.metadata
import json
import random
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from data import prepare, sha256, write_json
from network import PairBiLSTM

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False


def environment():
    info = dict(python=sys.version, torch=torch.__version__, numpy=np.__version__,
                free_disk_gib=shutil.disk_usage(HERE).free/2**30, cuda=torch.cuda.is_available(),
                metric_scope='TRAINING DATA ONLY; no estimate of generalization')
    if info['cuda']:
        free, total = torch.cuda.mem_get_info()
        info.update(gpu=torch.cuda.get_device_name(), cuda_version=torch.version.cuda,
                    cudnn_version=torch.backends.cudnn.version(), free_vram_gib=free/2**30,
                    total_vram_gib=total/2**30)
    return info


def new_run(out):
    out = Path(out).resolve()
    if (HERE/'runs').resolve() not in out.parents:
        raise ValueError(f'Output must be a NEW directory under {HERE / "runs"}')
    out.mkdir(parents=True, exist_ok=False)
    return out


def sequences(arrays):
    ids, offsets = arrays['token_ids'], arrays['token_offsets']
    return [torch.from_numpy(ids[offsets[i]:offsets[i+1]].astype(np.int64)) for i in range(len(offsets)-1)]


def person_batch(arrays, seqs, people, device):
    rows, aa, bb, yy = [], [], [], []
    for person in people:
        start, end = arrays['event_offsets'][person:person+2]
        pstart, pend = arrays['pair_offsets'][person:person+2]
        base = len(rows)
        rows.extend(seqs[start:end])
        aa.append(arrays['a'][pstart:pend]-start+base)
        bb.append(arrays['b'][pstart:pend]-start+base)
        yy.append(arrays['labels'][pstart:pend])
    lengths = torch.tensor([len(row) for row in rows], dtype=torch.long)
    ids = pad_sequence(rows, batch_first=True, padding_value=0).to(device)
    indices = [torch.from_numpy(np.concatenate(values).astype(np.int64)).to(device) for values in (aa,bb,yy)]
    return ids, lengths, *indices


def confusion_metrics(confusion):
    n = int(confusion.sum())
    correct = int(np.trace(confusion))
    scores = []
    for k in (0,1):
        tp = int(confusion[k,k])
        fp = int(confusion[:,k].sum())-tp
        fn = int(confusion[k,:].sum())-tp
        scores.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)
    return dict(accuracy=correct/n, macro_f1=sum(scores)/2, correct=correct,
                n_pairs=n, confusion_matrix=confusion.tolist())


@torch.inference_mode()
def measure_training_set(model, arrays, seqs, args, device, progress):
    model.eval()
    encoded = []
    for start in range(0, len(seqs), args.eval_event_batch):
        rows = seqs[start:start+args.eval_event_batch]
        lengths = torch.tensor([len(row) for row in rows], dtype=torch.long)
        ids = pad_sequence(rows, batch_first=True, padding_value=0).to(device)
        encoded.append(model.encode(ids, lengths))
    representations = torch.cat(encoded)
    confusion = np.zeros((2,2), dtype=np.int64)
    loss_sum = 0.
    for start in range(0, len(arrays['labels']), args.eval_pair_batch):
        end = start+args.eval_pair_batch
        a, b, y = [torch.from_numpy(arrays[key][start:end].astype(np.int64)).to(device) for key in ('a','b','labels')]
        logits = model.compare(representations, a, b)
        loss_sum += torch.nn.functional.cross_entropy(logits, y, reduction='sum').item()
        values = (y*2+logits.argmax(-1)).cpu().numpy()
        confusion += np.bincount(values, minlength=4).reshape(2,2)
    result = confusion_metrics(confusion)
    result['loss'] = loss_sum/len(arrays['labels'])
    return result


def cpu_state(model):
    return {k:value.detach().cpu().clone() for k,value in model.state_dict().items()}


def run(args, out):
    env = environment()
    write_json(out/'environment.json', env)
    if env['free_disk_gib'] < 2:
        raise RuntimeError('Less than 2 GiB free disk space')
    if args.device == 'cuda' and not env['cuda']:
        raise RuntimeError('CUDA requested but unavailable; use --device cpu or auto')
    device = 'cuda' if args.device != 'cpu' and env['cuda'] else 'cpu'
    seed_all(args.seed)
    torch.set_num_threads(args.threads)
    args_dict = {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    config = dict(**args_dict, selected_device=device, metric_scope='train_only', epochs_total=4,
                  architecture='shared single-layer bidirectional LSTM -> pair MLP [a,b,abs(a-b),a*b]',
                  batching='all pairs for each person; encode each sentence once per optimizer batch; no pair subsampling',
                  loss='unweighted cross entropy; both pair orientations => exactly balanced labels',
                  checkpoint_policy='save each completed epoch; final epoch 4, no validation selection',
                  deterministic_algorithms=True, allow_tf32=False)
    write_json(out/'config.json', config)
    source_dir = out/'source'
    source_dir.mkdir()
    for name in ('train.py','data.py','network.py','predict.py'):
        shutil.copyfile(HERE/name, source_dir/name)
    write_json(out/'source_hashes.json', {p.name:sha256(p) for p in source_dir.iterdir()})
    with (out/'training.log').open('x', encoding='utf-8', buffering=1) as log:
        def progress(message):
            stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
            line = f'{stamp} {message}'
            log.write(line+'\n')
            print(line, flush=True)
        progress(f'Preparing ALL source rows: {args.data}; device={device}; exact epochs=4')
        arrays, vocab, info = prepare(args.data, out, args.vocab_size)
        progress(f'Prepared events={info["n_valid_events"]} persons={info["n_persons"]} pairs={info["n_training_pairs"]} labels={info["label_counts"]} max_tokens={info["max_tokens_per_event"]}')
        seqs = sequences(arrays)
        model = PairBiLSTM(len(vocab), args.embedding_dim, args.hidden_size, args.classifier_dim, args.dropout).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        write_json(out/'model_info.json', dict(parameters=sum(p.numel() for p in model.parameters()),
                   vocabulary_size=len(vocab), classes={'0':'B_BEFORE_A','1':'A_BEFORE_B'}))
        people = np.flatnonzero(np.diff(arrays['pair_offsets']) > 0)
        start_epoch, history = 0, []
        if args.resume:
            checkpoint = torch.load(args.resume, map_location='cpu', weights_only=False)
            for key in ('seed','embedding_dim','hidden_size','classifier_dim','dropout','lr','weight_decay','vocab_size','persons_per_batch'):
                if checkpoint['config'][key] != config[key]:
                    raise ValueError(f'Resume configuration differs: {key}')
            if checkpoint['source_sha256'] != info['source_sha256'] or checkpoint['vocab'] != vocab:
                raise ValueError('Resume source/vocabulary differs')
            start_epoch = checkpoint['completed_epochs']
            if not 0 < start_epoch < 4:
                raise ValueError('Resume requires checkpoint after epoch 1, 2 or 3')
            model.load_state_dict(checkpoint['model'])
            optimizer.load_state_dict(checkpoint['optimizer'])
            torch.set_rng_state(checkpoint['torch_rng'])
            if device == 'cuda':
                torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
            history = checkpoint['history']
            progress(f'Resumed completed_epochs={start_epoch}; will finish epoch 4')
        fields = ['epoch','optimization_loss','online_train_accuracy','online_train_macro_f1',
                  'train_loss','train_accuracy','train_macro_f1','n_training_pairs','n_persons',
                  'optimizer_steps','epoch_seconds','train_measurement_seconds','metric_scope']
        with (out/'metrics.csv').open('x', newline='', encoding='utf-8') as metric_stream:
            writer = csv.DictWriter(metric_stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows({k:r[k] for k in fields} for r in history)
            metric_stream.flush()
            for epoch in range(start_epoch, 4):
                begin = time.monotonic()
                model.train()
                order = np.random.default_rng(args.seed+epoch).permutation(people)
                online_confusion = np.zeros((2,2), dtype=np.int64)
                total_loss, seen_pairs, steps = 0., 0, 0
                for start in range(0, len(order), args.persons_per_batch):
                    ids, lengths, a, b, y = person_batch(arrays, seqs, order[start:start+args.persons_per_batch], device)
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(ids, lengths, a, b)
                    loss = torch.nn.functional.cross_entropy(logits, y)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
                    optimizer.step()
                    count = len(y)
                    seen_pairs += count
                    total_loss += loss.item()*count
                    online_confusion += np.bincount((y*2+logits.detach().argmax(-1)).cpu().numpy(), minlength=4).reshape(2,2)
                    steps += 1
                    if steps % args.log_every == 0:
                        progress(f'epoch={epoch+1}/4 step={steps} pairs={seen_pairs}/{len(arrays["labels"])} optimization_loss={total_loss/seen_pairs:.6f} elapsed_s={time.monotonic()-begin:.1f}')
                if seen_pairs != len(arrays['labels']):
                    raise RuntimeError('Epoch did not cover every prepared training pair')
                progress(f'epoch={epoch+1}/4 all pairs trained; measuring TRAINING SET with final epoch weights')
                measured_at = time.monotonic()
                train_metrics = measure_training_set(model, arrays, seqs, args, device, progress)
                online = confusion_metrics(online_confusion)
                record = dict(epoch=epoch+1, optimization_loss=total_loss/seen_pairs,
                              online_train_accuracy=online['accuracy'], online_train_macro_f1=online['macro_f1'],
                              train_loss=train_metrics['loss'], train_accuracy=train_metrics['accuracy'],
                              train_macro_f1=train_metrics['macro_f1'], n_training_pairs=seen_pairs,
                              n_persons=len(people), optimizer_steps=steps, epoch_seconds=time.monotonic()-begin,
                              train_measurement_seconds=time.monotonic()-measured_at, metric_scope='train_only',
                              train_confusion_matrix=train_metrics['confusion_matrix'])
                history.append(record)
                writer.writerow({k:record[k] for k in fields})
                metric_stream.flush()
                write_json(out/f'epoch_{epoch+1:02d}_metrics.json', record)
                torch.save(dict(completed_epochs=epoch+1, model=cpu_state(model), optimizer=optimizer.state_dict(),
                           history=history, config=config, source_sha256=info['source_sha256'], vocab=vocab,
                           torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if device=='cuda' else []),
                           out/f'checkpoint_epoch_{epoch+1:02d}.pt')
                progress(json.dumps(record))
            if len(history) != 4 or history[-1]['epoch'] != 4:
                raise RuntimeError('Four complete epochs not recorded')
            torch.save(cpu_state(model), out/'model.pt')
            write_json(out/'history.json', history)
            write_json(out/'completion.json', dict(status='completed', completed_epochs=4,
                       metric_scope='train_only', model_sha256=sha256(out/'model.pt'),
                       source_sha256_after=sha256(args.data), source_unchanged=sha256(args.data)==info['source_sha256']))
            progress('COMPLETED exactly 4 epochs. All reported metrics are on TRAINING DATA, not generalization.')


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,default=ROOT/'data process/data_ai.csv')
    ap.add_argument('--out',type=Path,help='New directory under model/LSTM/runs; defaults to timestamp')
    ap.add_argument('--epochs',type=int,choices=[4],default=4)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--embedding-dim',type=int,default=96)
    ap.add_argument('--hidden-size',type=int,default=64)
    ap.add_argument('--classifier-dim',type=int,default=64)
    ap.add_argument('--dropout',type=float,default=.2)
    ap.add_argument('--vocab-size',type=int,default=40000)
    ap.add_argument('--persons-per-batch',type=int,default=64)
    ap.add_argument('--lr',type=float,default=.001)
    ap.add_argument('--weight-decay',type=float,default=.0001)
    ap.add_argument('--gradient-clip',type=float,default=1.)
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--eval-event-batch',type=int,default=512)
    ap.add_argument('--eval-pair-batch',type=int,default=16384)
    ap.add_argument('--log-every',type=int,default=20)
    ap.add_argument('--device',choices=['auto','cuda','cpu'],default='auto')
    ap.add_argument('--resume',type=Path)
    return ap


def main():
    args = parser().parse_args()
    for key in ('embedding_dim','hidden_size','classifier_dim','persons_per_batch','threads','eval_event_batch','eval_pair_batch','log_every'):
        if getattr(args,key) <= 0:
            raise ValueError(f'{key} must be positive')
    if args.vocab_size < 3 or not 0 <= args.dropout < 1 or args.lr <= 0 or args.weight_decay < 0 or args.gradient_clip <= 0:
        raise ValueError('Invalid vocabulary/dropout/optimizer parameters')
    if args.out is None:
        args.out = HERE/'runs'/datetime.datetime.now().strftime('all_data_%Y%m%d_%H%M%S')
    out = new_run(args.out)
    write_json(out/'started.json', dict(status='started', command=sys.argv, created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    try:
        run(args, out)
    except BaseException as exc:
        write_json(out/'failure.json', dict(error=type(exc).__name__, message=str(exc), traceback=traceback.format_exc(),
                   note='Not completed. Existing checkpoints/logs are preserved; resume a completed epoch checkpoint into a NEW run.'))
        raise


if __name__ == '__main__':
    main()
