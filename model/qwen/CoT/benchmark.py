"""Synthetic generation resource probe, never reads evaluation data/gold."""
import argparse
import datetime
import json
import os
import time
from pathlib import Path


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--batches',type=int,nargs='+',default=[64,128,256])
    ap.add_argument('--max-new-tokens',type=int,default=96)
    args=ap.parse_args()
    here=Path(__file__).resolve().parent
    out=here/'benchmarks'/datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    for key in ('HF_HOME','TORCH_HOME','PYTORCH_KERNEL_CACHE_PATH'):os.environ[key]=str(out/'cache'/key)
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TOKENIZERS_PARALLELISM']='false'
    import torch
    from inference import JsonDecoder
    from run import LOCAL_MODEL,environment
    torch.set_num_threads(4)
    decoder=JsonDecoder(LOCAL_MODEL,max_new_tokens=args.max_new_tokens)
    probes=[('Cô bắt đầu một công việc.','Cô kết thúc công việc đó.'),
            ('Ông tham gia một hội nghị khoa học.','Ông viết một bài báo nghiên cứu.'),
            ('Bà nghỉ hưu.','Bà được tuyển dụng vào công ty.')]
    decoder.infer(probes)
    rows=[]
    for size in args.batches:
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();start=time.monotonic()
        result=decoder.infer([probes[i%len(probes)] for i in range(size)])
        seconds=time.monotonic()-start
        row=dict(batch=size,seconds=seconds,pairs_per_second=size/seconds,
                 generated_tokens=sum(r['generated_tokens'] for r in result),
                 peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                 valid_json=sum(r['parse_status']=='valid' for r in result),raw_examples=result[:3])
        rows.append(row)
        print(json.dumps(row,ensure_ascii=False),flush=True)
        with (out/f'batch_{size}.json').open('x',encoding='utf-8') as f:json.dump(row,f,ensure_ascii=False,indent=2)
    with (out/'environment.json').open('x',encoding='utf-8') as f:json.dump(environment(),f,indent=2)
    print(out,flush=True)
