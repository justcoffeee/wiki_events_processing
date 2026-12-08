"""Additive experiment entrypoint. Run from repository root with Python -B -X utf8."""
import argparse
import sys
from pathlib import Path
sys.dont_write_bytecode = True
from common import ROOT, environment, new_run, write_json


def parser():
    p = argparse.ArgumentParser(description='Comparable temporal event ordering experiments')
    sub = p.add_subparsers(dest='cmd', required=True)
    def command(name):
        c = sub.add_parser(name)
        c.add_argument('--out', type=Path, required=True, help='New directory under model/{experiments,phobert,qwen}/runs/')
        return c
    def shared(c, prediction=False):
        c.add_argument('--dataset', type=Path, required=True)
        c.add_argument('--seed', type=int, default=42)
        if prediction:
            c.add_argument('--split', choices=['validation', 'test'], default='test')
    def training(c, lr):
        c.add_argument('--epochs', type=int, default=3)
        c.add_argument('--batch-size', type=int, default=16)
        c.add_argument('--lr', type=float, default=lr)
        c.add_argument('--max-length', type=int, default=256)
    def llm(c):
        c.add_argument('--family', choices=['qwen', 'llama'], required=True)
        c.add_argument('--model-id', required=True, help='HF model ID or local model directory')
        c.add_argument('--revision', default='main', help='Use a commit SHA for reproducibility')
        c.add_argument('--allow-download', action='store_true', help='Explicit opt-in to downloading model weights')
        c.add_argument('--quantization', choices=['none', '4bit'], default='none')
        c.add_argument('--quant-type', choices=['nf4', 'fp4'], default='nf4')
        c.add_argument('--double-quant', action=argparse.BooleanOptionalAction, default=True)
        c.add_argument('--dtype', choices=['float32', 'float16', 'bfloat16'], default='bfloat16')
        c.add_argument('--min-free-disk-gib', type=float, default=5.)
    command('doctor')
    c = command('prepare')
    c.add_argument('--data', type=Path, default=ROOT/'data process'/'data_ai.csv')
    c.add_argument('--seed', type=int, default=42)
    c.add_argument('--val-ratio', type=float, default=.15)
    c.add_argument('--test-ratio', type=float, default=.15)
    c.add_argument('--max-events', type=int, default=12)
    c.add_argument('--max-persons', type=int, help='Smoke dataset only; changes dataset fingerprint')
    c.add_argument('--max-event-chars', type=int, help='Optional shared text prefix limit BEFORE all model tokenizers')
    c = command('bilstm-train'); shared(c); training(c, 1e-3)
    c.add_argument('--embedding-dim', type=int, default=128)
    c.add_argument('--hidden-size', type=int, default=128)
    c.add_argument('--dropout', type=float, default=.2)
    c.add_argument('--vocab-size', type=int, default=40000)
    c.add_argument('--threads', type=int, default=4)
    c.add_argument('--cpu', action='store_true')
    c = command('bilstm-predict'); shared(c, True)
    c.add_argument('--checkpoint', type=Path, required=True)
    c.add_argument('--batch-size', type=int, default=64)
    c.add_argument('--threads', type=int, default=4)
    c.add_argument('--cpu', action='store_true')
    c = command('phobert-train'); shared(c); training(c, 2e-5)
    c.add_argument('--model-id', default='vinai/phobert-base')
    c.add_argument('--allow-download', action='store_true')
    c = command('phobert-predict'); shared(c, True)
    c.add_argument('--checkpoint', type=Path, required=True)
    c.add_argument('--reference-only', action='store_true')
    c.add_argument('--batch-size', type=int, default=32)
    c.add_argument('--max-length', type=int, default=256)
    c.add_argument('--cpu', action='store_true')
    c = command('prompt'); shared(c, True); llm(c)
    c.add_argument('--method', choices=['zero-shot', 'few-shot', 'cot'], required=True)
    c.add_argument('--shots', type=int, default=4)
    c.add_argument('--max-length', type=int, default=2048)
    c.add_argument('--max-new-tokens', type=int, default=64)
    c.add_argument('--adapter', type=Path, help='LoRA/QLoRA checkpoint directory')
    c = command('finetune'); shared(c); llm(c); training(c, 2e-5)
    c.set_defaults(batch_size=1, max_length=1024)
    c.add_argument('--method', choices=['full', 'lora', 'qlora'], required=True)
    c.add_argument('--rank', type=int, default=16)
    c.add_argument('--alpha', type=int, default=32)
    c.add_argument('--lora-dropout', type=float, default=.05)
    c.add_argument('--target-modules', default='all-linear')
    c.add_argument('--gradient-accumulation', type=int, default=16)
    c.add_argument('--execute-training', action='store_true')
    c = command('evaluate'); shared(c, True)
    c.add_argument('--predictions', type=Path, required=True)
    c = command('aggregate')
    c.add_argument('--metrics', type=Path, nargs='+', required=True)
    return p


def main():
    args = parser().parse_args()
    for key in ('epochs', 'batch_size', 'max_length', 'shots', 'max_persons', 'max_event_chars', 'embedding_dim', 'hidden_size', 'rank', 'alpha', 'gradient_accumulation', 'max_new_tokens', 'threads'):
        value = getattr(args, key, None)
        if value is not None and value <= 0:
            raise ValueError(f'{key} must be positive')
    if args.cmd == 'doctor':
        out = new_run(args.out)
        result = environment()
        write_json(out/'environment.json', result)
        print(result)
    elif args.cmd == 'prepare':
        from prepare import prepare
        prepare(args)
    elif args.cmd.startswith('bilstm-'):
        import bilstm
        (bilstm.train if args.cmd.endswith('train') else bilstm.predict)(args)
    elif args.cmd.startswith('phobert-'):
        import phobert
        (phobert.train if args.cmd.endswith('train') else phobert.predict)(args)
    elif args.cmd in ('prompt', 'finetune'):
        import llm
        (llm.predict if args.cmd == 'prompt' else llm.finetune)(args)
    elif args.cmd in ('evaluate', 'aggregate'):
        import evaluate
        (evaluate.evaluate if args.cmd == 'evaluate' else evaluate.aggregate)(args)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'{type(exc).__name__}: {exc}', file=sys.stderr)
        raise
