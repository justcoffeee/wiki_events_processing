"""Synthetic throughput/memory probe only; never reads gold/evaluation records."""
import os
import sys
import datetime
import time
import argparse
from pathlib import Path

HERE=Path(__file__).resolve().parent
stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=7))).strftime('%Y%m%d_%H%M%S')
OUT=HERE/'benchmarks'/stamp
OUT.mkdir(parents=True,exist_ok=False)
os.environ['HF_HOME']=str(OUT/'cache')
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'

import torch
from storage import write_json
from inference import LabelDecoder

torch.set_num_threads(4)
path=HERE.parent/'runs/qwen05b_zero_shot_smoke_02/cache/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775'
decoder=LabelDecoder(path)
decoder.validate_prefix_cache()
pair=('Ông bắt đầu học tại trường đại học, tham gia nghiên cứu và thành lập một nhóm chuyên môn. '
      'Sau khi hoàn thành chương trình, ông tham gia một dự án với các đồng nghiệp.',
      'Ông rời nhóm nghiên cứu, được bổ nhiệm làm trưởng khoa và điều hành một chương trình mới. '
      'Sau đó ông nghỉ hưu và dành thời gian viết sách.')
parser=argparse.ArgumentParser()
parser.add_argument('--batches',type=int,nargs='+',default=[8,16,32,64])
args=parser.parse_args()
rows=[]
for batch in args.batches:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    decoder.infer([pair]*batch)
    torch.cuda.synchronize()
    begin=time.monotonic()
    for _ in range(3): decoder.infer([pair]*batch)
    torch.cuda.synchronize()
    elapsed=time.monotonic()-begin
    row=dict(batch_size=batch,input_tokens=len(decoder.token_rows([pair])[0]),
             pairs_per_second=batch*3/elapsed,elapsed_seconds=elapsed,
             allocated_gib=torch.cuda.memory_allocated()/2**30,
             reserved_gib=torch.cuda.memory_reserved()/2**30,
             peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
    rows.append(row)
    print(row,flush=True)
write_json(OUT/'synthetic_benchmark.json',dict(probe='synthetic sentences; no dataset or gold labels used',results=rows))
print(OUT,flush=True)
