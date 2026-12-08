"""Verify new Qwen predictions, compute strict ranking, and refresh result.md."""
import csv
import argparse
import json
import sys
from pathlib import Path

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT))
from compute import qft_split
from build_report import build


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--completed-only',action='store_true')
    args=ap.parse_args()
    jobs=[(ep,split) for ep in (2,3,4) for split in ('validation','test','train')]
    verified=0
    for ep,split in jobs:
        folder=OUT/f'qwen_ft_epoch_{ep}_{split}'
        completion=folder/'completion.json';prediction=folder/'predictions.csv';metric=folder/'metrics.json'
        if not all(p.exists() for p in (completion,prediction,metric)):
            if args.completed_only:continue
            raise FileNotFoundError(f'Incomplete Qwen job: epoch {ep} {split}')
        c=json.loads(completion.read_text(encoding='utf-8'))
        m=json.loads(metric.read_text(encoding='utf-8'))
        with prediction.open(encoding='utf-8-sig',newline='') as f:
            n=sum(1 for _ in csv.DictReader(f))
        assert c['complete'] and n==c['rows']==m['n_pairs'],(ep,split,n,c,m)
        name=f'qwen_ft_epoch_{ep}_{split}'
        qft_split(name,split,prediction)
        verified+=1
    build()
    print(f'Verified {verified} Qwen jobs and refreshed ranking rows',flush=True)


if __name__=='__main__':main()
