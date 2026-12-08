"""Full-dataset Qwen CoT zero-shot; free JSON, short evidence, resumable, no training."""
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
from storage import connect, prepare, pending, commit_predictions, totals, summarize, sha256, write_json, read_json

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
LOCAL_MODEL=(HERE.parent/'runs/qwen05b_zero_shot_smoke_02/cache/models--Qwen--Qwen2.5-0.5B-Instruct/'
             'snapshots/7ae557604adf67be50417f59c2c2f167def9a775')
MODEL_ID='Qwen/Qwen2.5-0.5B-Instruct'
REVISION='7ae557604adf67be50417f59c2c2f167def9a775'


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
        config=dict(data=str(args.data.resolve()),model_id=args.model_id,model_path=str(args.model_path.resolve()),
                    revision=args.revision,seed=args.seed,batch_size=args.batch_size or 128,dtype=args.dtype,
                    max_input_tokens=args.max_input_tokens,created_utc=utc_now(),created_timezone='Asia/Saigon',
                    method='CoT zero-shot',fine_tune=False,few_shot_examples=0,chain_of_thought=True,max_new_tokens=args.max_new_tokens,
                    decode='free greedy JSON generation; brief evidence then label; no grammar constraint or label imputation',
                    schema_version='qwen_cot_json_all_v1',metric_scope='all-source-data inference; NOT independent holdout')
        write_json(out/'config.json',config)
        source=out/'source'
        source.mkdir()
        for name in ('run.py','storage.py','inference.py','batching.py'):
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
    for name in ('run.py','storage.py','inference.py','batching.py'):
        shutil.copyfile(HERE/name,attempt_source/name)
    write_json(attempt/'runtime.json',dict(batch_size=args.batch_size or config['batch_size'],
               cuda_cache_clear_every=args.cuda_cache_clear_every,
               cuda_cache_budget_gib=args.cuda_cache_budget_gib,
               source_hashes={p.name:sha256(p) for p in attempt_source.iterdir()}))
    shared=attempt/'shared'
    shared.mkdir()
    shutil.copyfile(HERE.parent/'zero_shot/storage.py',shared/'storage.py')
    write_json(attempt/'shared_hashes.json',{'storage.py':sha256(shared/'storage.py')})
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
        from inference import JsonDecoder,SYSTEM_PROMPT,LABELS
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
        decoder=JsonDecoder(model_path,config['dtype'],config['max_input_tokens'],config['max_new_tokens'])
        if not (out/'generation_parameters.json').exists():
            write_json(out/'generation_parameters.json',dict(
                inherited_model_generation_config=decoder.model.generation_config.to_dict(),
                explicit_overrides=dict(do_sample=False,num_beams=1,max_new_tokens=config['max_new_tokens'],
                    use_cache=True,logits_to_keep=1,pad_token_id=decoder.tokenizer.pad_token_id),
                note='Temperature/top_p/top_k are ignored with do_sample=False; inherited repetition penalty remains active.'))
        if not (out/'prompt.json').exists():
            write_json(out/'prompt.json',dict(system=SYSTEM_PROMPT,user_schema={'A':'masked event text','B':'masked event text'},
                       output_keys=['explanation','label'],labels=list(LABELS),examples=[],chain_of_thought=True,
                       rationale='one brief sentence grounded only in supplied text; no extended reasoning',
                       decoding='unconstrained greedy JSON; strict parser; failures have no label'))
            write_json(out/'model_provenance.json',dict(model_id=config['model_id'],model_path=config['model_path'],
                       revision=config['revision'],loading='local_files_only=True; existing cache snapshot; no new download',
                       weights_sha256=sha256(model_path/'model.safetensors'),dtype=config['dtype']))
        elif read_json(out/'prompt.json')['system']!=SYSTEM_PROMPT:
            raise ValueError('Prompt changed: cannot resume results from a different prompt')
        token_buckets=args.token_buckets or db.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='token_schedule'").fetchone()[0]>0
        if token_buckets:
            from batching import build_token_buckets
            import hashlib
            fingerprint=hashlib.sha256((SYSTEM_PROMPT+sha256(model_path/'tokenizer.json')).encode()).hexdigest()
            build_token_buckets(db,out,decoder,fingerprint)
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
            if token_buckets:
                from batching import pending_bucket
                batch=pending_bucket(db,cursor,batch_size)
            else:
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
                   predictions_csv_sha256=sha256(out/'predictions.csv')))
        write_json(attempt/'finished.json',dict(status='completed',ended_utc=utc_now(),elapsed_seconds=time.monotonic()-started))
        report('completed')
        print(json.dumps(metrics,ensure_ascii=False,indent=2),flush=True)
    except BaseException as exc:
        state=totals(db)
        value=dict(status='failed_or_interrupted',error=type(exc).__name__,message=str(exc),**state,
                   total_pairs=info['n_pairs'],updated_utc=utc_now(),traceback=traceback.format_exc(),
                   resume_command=f'python -B -X utf8 model/Qwen/CoT/run.py --resume "{out}"')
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
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--batch-size',type=int,default=None)
    ap.add_argument('--dtype',choices=['bfloat16','float16','float32'],default='bfloat16')
    ap.add_argument('--max-input-tokens',type=int,default=4096)
    ap.add_argument('--max-new-tokens',type=int,default=96)
    ap.add_argument('--token-buckets',action='store_true',help='Schedule by exact input token length; resume retains stored schedule')
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--log-every',type=int,default=4096)
    ap.add_argument('--cuda-cache-clear-every',type=int,default=8)
    ap.add_argument('--cuda-cache-budget-gib',type=float,default=2.)
    return ap


if __name__=='__main__':
    args=parser().parse_args()
    if args.resume and args.out: raise ValueError('Use either --resume or --out')
    if args.batch_size is not None and args.batch_size<=0: raise ValueError('batch-size must be positive')
    if min(args.max_new_tokens,args.max_input_tokens,args.threads,args.log_every,args.cuda_cache_clear_every)<=0: raise ValueError('Invalid context/thread/log parameters')
    if not 1<=args.cuda_cache_budget_gib<=6: raise ValueError('Cache budget must be between 1 and 6 GiB')
    execute(args)
