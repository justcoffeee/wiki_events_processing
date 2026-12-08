"""Sequentially evaluate Qwen checkpoints that lack saved predictions.

The epoch-2 validation job may already be running when this starts. Wait for its
completion, then process only missing checkpoint/split combinations.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

OUT=Path(__file__).resolve().parent
SCRIPT=OUT/'infer_qwen_ft.py'
ORDER=[(ep,split) for ep in (2,3,4) for split in ('validation','test')]
ORDER += [(ep,'train') for ep in (2,3,4)]


def atomic(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    tmp.replace(path)


def main():
    first=OUT/'qwen_ft_epoch_2_validation'
    while not (first/'completion.json').exists():
        if (first/'failure.json').exists():
            raise RuntimeError(f'Initial epoch-2 validation failed: {first}')
        time.sleep(10)
    for ep,split in ORDER:
        folder=OUT/f'qwen_ft_epoch_{ep}_{split}'
        if (folder/'completion.json').exists():continue
        atomic(OUT/'qwen_queue.json',dict(epoch=ep,split=split,status='running',remaining=ORDER[ORDER.index((ep,split)):]))
        with (OUT/'qwen_queue.log').open('a',encoding='utf-8') as log:
            log.write(f'BEGIN epoch={ep} split={split}\n');log.flush()
            result=subprocess.run([sys.executable,str(SCRIPT),'--epoch',str(ep),'--split',split],stdout=log,stderr=log)
            log.write(f'END epoch={ep} split={split} exit={result.returncode}\n');log.flush()
        if result.returncode or not (folder/'completion.json').exists():
            atomic(OUT/'qwen_queue.json',dict(epoch=ep,split=split,status='failed',exit_code=result.returncode))
            raise RuntimeError(f'Inference failed epoch={ep} split={split}, exit={result.returncode}')
    atomic(OUT/'qwen_queue.json',dict(status='completed',jobs=len(ORDER)))
    print('All missing Qwen fine-tune checkpoint/split predictions completed',flush=True)


if __name__=='__main__':main()
