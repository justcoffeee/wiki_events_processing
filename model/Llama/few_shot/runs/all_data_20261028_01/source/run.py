"""Full-dataset TinyLlama few-shot; batched, strict-parsed, resumable inference."""
import argparse
import datetime
import importlib.metadata
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path
from examples import select_examples
from storage import connect, prepare, pending, commit_predictions, totals, summarize, sha256, write_json, read_json

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
LOCAL_MODEL=HERE.parent/'zero_shot/runs/all_data_20261026_01/model'
MODEL_ID='TinyLlama/TinyLlama-1.1B-Chat-v1.0'
REVISION='fe8a4ea1ffedaf415f4da2f062534de366a451e6'


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def local_stamp():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=7))).strftime('%Y%m%d_%H%M%S')


def within_run(path):
    path=Path(path).resolve()
    if (HERE/'runs').resolve() not in path.parents:
        raise ValueError(f'Run must be below {HERE / "runs"}')
    return path


def environment():
    import torch
    result=dict(python=sys.version,platform=sys.platform,free_disk_gib=shutil.disk_usage(HERE).free/2**30,
                cuda=torch.cuda.is_available(),packages={})
    for name in ('torch','transformers','tokenizers','numpy','scipy'):
        result['packages'][name]=importlib.metadata.version(name)
    if result['cuda']:
        free,total=torch.cuda.mem_get_info()
        result.update(gpu=torch.cuda.get_device_name(),free_vram_gib=free/2**30,total_vram_gib=total/2**30,
                      cuda_version=torch.version.cuda,cudnn_version=torch.backends.cudnn.version())
    return result


def progress_file(out,value):
    # This mutable progress cache belongs ONLY to this run. Predictions are
    # append-only SQLite records; resume derives completed work from the DB.
    temporary=out/'progress.next.json'
    with temporary.open('w',encoding='utf-8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)
    os.replace(temporary,out/'progress.json')


def execute(args):
    if args.resume:
        out=within_run(args.resume)
        config=read_json(out/'config.json')
        info=read_json(out/'data_info.json')
        if sha256(config['data'])!=info['source_sha256']:
            raise ValueError('Source CSV changed since preparation; refusing to mix datasets')
        db=connect(out/'predictions.sqlite3')
        if (out/'completion.json').exists():
            print('Already complete. Existing results are preserved.',flush=True)
            print(read_json(out/'metrics.json'),flush=True)
            db.close()
            return
    else:
        out=within_run(args.out or HERE/'runs'/('all_data_'+local_stamp()))
        out.mkdir(parents=True,exist_ok=False)
        selected=select_examples(args.examples_file,args.shots,args.data)
        config=dict(data=str(args.data.resolve()),model_id=args.model_id,model_path=str(args.model_path.resolve()),
                    revision=args.revision,seed=args.seed,batch_size=args.batch_size or 16,dtype=args.dtype,
                    max_input_tokens=args.max_input_tokens,max_new_tokens=args.max_new_tokens,
                    created_utc=utc_now(),created_timezone='Asia/Saigon',
                    method='few-shot',family='llama',fine_tune=False,few_shot_examples=args.shots,
                    support_origin=selected['origin'],excluded_support_pairs=0,chain_of_thought=False,
                    decode='greedy free generation; exact one-line label parse; one format retry',
                    schema_version='llama_few_shot_all_v1',
                    metric_scope='all remaining eligible source pairs; NOT independent holdout',
                    examples_sha256=sha256(args.examples_file))
        write_json(out/'examples.json',selected)
        write_json(out/'config.json',config)
        source=out/'source'
        source.mkdir()
        for name in ('run.py','storage.py','inference.py','examples.py','synthetic_examples.json'):
            shutil.copyfile(HERE/name,source/name)
        write_json(out/'source_hashes.json',{p.name:sha256(p) for p in source.iterdir()})
        print(f'{utc_now()} Preparing EVERY source row into {out}',flush=True)
        db,info=prepare(args.data,out,args.seed)
    attempts=out/'attempts'
    attempts.mkdir(exist_ok=True)
    attempt=attempts/(local_stamp()+f'_{os.getpid()}')
    attempt.mkdir(exist_ok=False)
    write_json(attempt/'started.json',dict(started_utc=utc_now(),command=sys.argv,resume=bool(args.resume)))
    attempt_source=attempt/'source'
    attempt_source.mkdir()
    for name in ('run.py','storage.py','inference.py','examples.py','synthetic_examples.json'):
        shutil.copyfile(HERE/name,attempt_source/name)
    write_json(attempt/'runtime.json',dict(batch_size=args.batch_size or config['batch_size'],
               cuda_cache_clear_every=args.cuda_cache_clear_every,
               cuda_cache_budget_gib=args.cuda_cache_budget_gib,
               source_hashes={p.name:sha256(p) for p in attempt_source.iterdir()}))
    # All temporary/cache data is inside this run, including on resume.
    for name,value in [('HF_HOME',out/'cache'),('HF_HUB_CACHE',out/'cache/hub'),
                       ('HF_DATASETS_CACHE',out/'cache/datasets'),('TORCH_HOME',out/'cache/torch'),
                       ('PYTORCH_KERNEL_CACHE_PATH',out/'cache/kernels')]:
        os.environ[name]=str(value)
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TOKENIZERS_PARALLELISM']='false'
    started=time.monotonic()
    log=(out/'progress.jsonl').open('a',encoding='utf-8',buffering=1)
    try:
        import torch
        import random
        import numpy as np
        from inference import LabelDecoder,SYSTEM_PROMPT,RETRY_REMINDER
        torch.set_num_threads(args.threads)
        random.seed(config['seed']);np.random.seed(config['seed']);torch.manual_seed(config['seed'])
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(config['seed'])
        torch.backends.cudnn.benchmark=False
        env=environment()
        write_json(attempt/'environment.json',env)
        if not env['cuda']:
            raise RuntimeError('This full-data runner requires CUDA; CPU runtime is not practical')
        if env['free_disk_gib']<3:
            raise RuntimeError('Need at least 3 GiB free disk headroom')
        model_path=Path(config['model_path'])
        if not (model_path/'model.safetensors').is_file():
            raise FileNotFoundError(f'Local model snapshot missing: {model_path}')
        print(f'{utc_now()} Loading {config["model_id"]} locally; {info["n_pairs"]} total pairs; batch={args.batch_size or config["batch_size"]}',flush=True)
        demonstrations=read_json(out/'examples.json')
        if demonstrations['shots']!=config['few_shot_examples'] or len(demonstrations['examples'])!=3:
            raise ValueError('Saved demonstration count mismatch')
        decoder=LabelDecoder(model_path,demonstrations['examples'],config['dtype'],'cuda',
                             config['max_input_tokens'],config['max_new_tokens'])
        if not (out/'prompt.json').exists():
            write_json(out/'prompt.json',dict(system=SYSTEM_PROMPT,user_schema={'A':'masked event text','B':'masked event text'},
                       examples=demonstrations['examples'],shots=3,retry_reminder=RETRY_REMINDER,
                       labels=['A_BEFORE_B','B_BEFORE_A','UNCERTAIN'],chain_of_thought=False,
                       decoding='greedy free generation, strict exact-label parse, at most one retry'))
            write_json(out/'model_provenance.json',dict(model_id=config['model_id'],model_path=config['model_path'],
                       revision=config['revision'],loading='existing local snapshot, read-only; local_files_only=True',
                       weights_sha256=sha256(model_path/'model.safetensors'),dtype=config['dtype']))
        elif (read_json(out/'prompt.json')['system']!=SYSTEM_PROMPT or
              read_json(out/'prompt.json')['examples']!=demonstrations['examples'] or
              read_json(out/'prompt.json')['retry_reminder']!=RETRY_REMINDER):
            raise ValueError('Prompt changed: cannot resume results from a different prompt')
        state=totals(db)
        initial=state['processed']
        cursor=(-1,-1)
        batch_size=args.batch_size or config['batch_size']
        last_log=initial
        last_time=time.monotonic()
        last_input_tokens=0
        chunks=0
        cache_every=args.cuda_cache_clear_every
        cache_budget=args.cuda_cache_budget_gib
        timings=dict(query_seconds=0.,inference_seconds=0.,commit_seconds=0.,cache_clear_seconds=0.)
        last_control=None
        def report(status):
            nonlocal last_log,last_time
            current=totals(db)
            elapsed=time.monotonic()-started
            speed=(current['processed']-initial)/elapsed if elapsed else 0.
            value=dict(status=status,updated_utc=utc_now(),**current,total_pairs=info['n_pairs'],
                       fraction=current['processed']/info['n_pairs'] if info['n_pairs'] else 1.,
                       elapsed_attempt_seconds=elapsed,pairs_per_second=speed,
                       eta_seconds=(info['n_pairs']-current['processed'])/speed if speed else None,
                       batch_size=batch_size,last_batch_max_input_tokens=last_input_tokens,
                       cuda_allocated_gib=torch.cuda.memory_allocated()/2**30,
                       cuda_reserved_gib=torch.cuda.memory_reserved()/2**30,
                       cuda_peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                       cuda_cache_clear_every=cache_every,cuda_cache_budget_gib=cache_budget,
                       timing_totals=timings)
            progress_file(out,value)
            log.write(json.dumps(value,ensure_ascii=False)+'\n')
            print(f'{utc_now()} {status}: {current["processed"]}/{info["n_pairs"]} '
                  f'({value["fraction"]:.2%}) speed={speed:.1f} pairs/s uncertain={current["uncertain"]} '
                  f'invalid={current["invalid"]} errors={current["errors"]} eta_s={value["eta_seconds"]}',flush=True)
            last_log=current['processed'];last_time=time.monotonic()
            return value
        report('running')
        while True:
            control_file=out/'runtime_control.json'
            if control_file.exists():
                try:
                    control=read_json(control_file)
                except (ValueError,OSError):
                    control=None
                if control is not None and control!=last_control:
                    if set(control)-{'batch_size','cuda_cache_clear_every','cuda_cache_budget_gib'}:
                        raise ValueError('Runtime control may change ONLY resource settings')
                    new_batch=int(control.get('batch_size',batch_size))
                    new_every=int(control.get('cuda_cache_clear_every',cache_every))
                    new_budget=float(control.get('cuda_cache_budget_gib',cache_budget))
                    if not 1<=new_batch<=1024 or not 1<=new_every<=1024 or not 1<=new_budget<=6:
                        raise ValueError('Invalid resource control values')
                    batch_size,cache_every,cache_budget=new_batch,new_every,new_budget
                    log.write(json.dumps(dict(status='resource_control',updated_utc=utc_now(),**control))+'\n')
                    last_control=control
            tick=time.monotonic()
            batch=pending(db,cursor,batch_size)
            timings['query_seconds']+=time.monotonic()-tick
            if not batch: break
            # The decoder receives only two MASKED strings; no year/person/ID/gold.
            tick=time.monotonic()
            outputs=decoder.infer([(p['text_a'],p['text_b']) for p in batch])
            timings['inference_seconds']+=time.monotonic()-tick
            last_input_tokens=max(r['input_tokens'] for r in outputs)
            tick=time.monotonic()
            commit_predictions(db,batch,outputs,utc_now())
            timings['commit_seconds']+=time.monotonic()-tick
            chunks+=1
            if chunks % cache_every == 0 or torch.cuda.memory_reserved()/2**30>cache_budget:
                # Length-varying batches can fragment the CUDA allocator on
                # Windows/WDDM. Free inactive blocks; keep model/KV tensors.
                tick=time.monotonic()
                torch.cuda.empty_cache()
                timings['cache_clear_seconds']+=time.monotonic()-tick
            cursor=(batch[-1]['length_hint'],batch[-1]['pair_id']+1)
            state['processed']+=len(batch)
            if args.max_invalid_rate is not None:
                state['invalid']+=sum(r['parse_status']=='invalid_after_retry' for r in outputs)
                if state['processed'] and state['invalid']/state['processed']>args.max_invalid_rate:
                    stopped=report('paused_invalid_format_rate')
                    write_json(attempt/'format_threshold_stop.json',dict(
                        stopped_utc=utc_now(),threshold=args.max_invalid_rate,
                        processed=stopped['processed'],invalid=stopped['invalid'],
                        invalid_rate=stopped['invalid']/stopped['processed'],
                        note='Stopped immediately after a committed batch; resume only with user authorization'))
                    return
            if state['processed']-last_log>=args.log_every or time.monotonic()-last_time>=30:
                report('running')
        state=report('inference_finished')
        if state['processed']!=info['n_pairs']:
            raise RuntimeError('Coverage incomplete: do not report full-data success')
        del decoder
        torch.cuda.empty_cache()
        if not (out/'metrics.json').exists():
            metrics=summarize(db,out,info)
        else:
            metrics=read_json(out/'metrics.json')
        if sha256(config['data'])!=info['source_sha256']:
            raise RuntimeError('Source CSV changed during execution')
        write_json(out/'completion.json',dict(status='completed',completed_utc=utc_now(),n_pairs=state['processed'],
                   all_pairs_processed=True,source_unchanged=True,metric_scope=config['metric_scope'],
                   excluded_support_pairs=0,predictions_csv_sha256=sha256(out/'predictions.csv')))
        write_json(attempt/'finished.json',dict(status='completed',ended_utc=utc_now(),elapsed_seconds=time.monotonic()-started))
        report('completed')
        print(json.dumps(metrics,ensure_ascii=False,indent=2),flush=True)
    except BaseException as exc:
        state=totals(db)
        value=dict(status='failed_or_interrupted',error=type(exc).__name__,message=str(exc),**state,
                   total_pairs=info['n_pairs'],updated_utc=utc_now(),traceback=traceback.format_exc(),
                   resume_command=f'python -B -X utf8 model/Llama/zero_shot/run.py --resume "{out}"')
        write_json(attempt/'failure.json',value)
        progress_file(out,value)
        print(json.dumps(value,ensure_ascii=False),flush=True)
        raise
    finally:
        db.close();log.close()


def parser():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,default=ROOT/'data process/data_ai.csv')
    ap.add_argument('--out',type=Path)
    ap.add_argument('--resume',type=Path)
    ap.add_argument('--model-path',type=Path,default=LOCAL_MODEL)
    ap.add_argument('--model-id',default=MODEL_ID)
    ap.add_argument('--revision',default=REVISION)
    ap.add_argument('--shots',type=int,default=3)
    ap.add_argument('--examples-file',type=Path,default=HERE/'synthetic_examples.json')
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--batch-size',type=int,default=None)
    ap.add_argument('--dtype',choices=['bfloat16','float16','float32'],default='bfloat16')
    ap.add_argument('--max-input-tokens',type=int,default=2048)
    ap.add_argument('--max-new-tokens',type=int,default=12)
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--log-every',type=int,default=4096)
    ap.add_argument('--cuda-cache-clear-every',type=int,default=8)
    ap.add_argument('--cuda-cache-budget-gib',type=float,default=2.)
    ap.add_argument('--max-invalid-rate',type=float,default=None,
                    help='Pause after a committed batch if invalid schema outputs exceed this fraction')
    return ap


if __name__=='__main__':
    args=parser().parse_args()
    if args.resume and args.out: raise ValueError('Use either --resume or --out')
    if args.batch_size is not None and args.batch_size<=0: raise ValueError('batch-size must be positive')
    if args.shots!=3: raise ValueError('Exactly three examples are required')
    if min(args.max_input_tokens,args.max_new_tokens,args.threads,args.log_every,args.cuda_cache_clear_every)<=0: raise ValueError('Invalid context/thread/log parameters')
    if not 1<=args.cuda_cache_budget_gib<=6: raise ValueError('Cache budget must be between 1 and 6 GiB')
    if args.max_invalid_rate is not None and not 0<=args.max_invalid_rate<=1:
        raise ValueError('max-invalid-rate must be between 0 and 1')
    execute(args)
