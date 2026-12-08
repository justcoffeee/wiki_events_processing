"""Load a saved LoRA adapter and return one exact pairwise label."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from prepare import mask_time
from train import LABELS, SYSTEM, attach_lora, load_adapter


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--epoch', type=int, choices=(1,2,3,4))
    ap.add_argument('--event-a', required=True)
    ap.add_argument('--event-b', required=True)
    args = ap.parse_args()
    cfg = json.loads((args.run/'config.json').read_text(encoding='utf-8'))
    selected = json.loads((args.run/'selection.json').read_text(encoding='utf-8'))['selected_epoch']
    epoch = args.epoch or selected
    tokenizer = AutoTokenizer.from_pretrained(cfg['model_path'], local_files_only=True, trust_remote_code=False)
    events = []
    for text in (args.event_a, args.event_b):
        masked = mask_time(text)
        ids = tokenizer.encode(masked, add_special_tokens=False)[:cfg['max_event_tokens']]
        events.append(tokenizer.decode(ids, skip_special_tokens=True))
    user = json.dumps({'A':events[0], 'B':events[1]}, ensure_ascii=False)
    ids = tokenizer.apply_chat_template(
        [{'role':'system','content':SYSTEM}, {'role':'user','content':user}],
        tokenize=True, add_generation_prompt=True)
    if hasattr(ids,'input_ids'):
        ids = ids.input_ids
    if len(ids) + 8 > cfg['max_sequence_tokens']:
        raise ValueError('Prompt too long for the trained sequence limit')
    model = AutoModelForCausalLM.from_pretrained(
        cfg['model_path'], local_files_only=True, trust_remote_code=False,
        dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map='cuda', attn_implementation='sdpa')
    attach_lora(model,cfg)
    checkpoint = args.run/f'checkpoint-epoch-{epoch}'
    load_adapter(model,torch.load(checkpoint/'adapter_model.pt',map_location='cpu',weights_only=True))
    model.eval()
    first = torch.tensor([cfg['first_label_token_ids'][label] for label in LABELS],device='cuda')
    with torch.inference_mode():
        logits = model(input_ids=torch.tensor([ids],device='cuda'),use_cache=False,logits_to_keep=1).logits[0,-1]
        label = LABELS[int(logits[first].argmax())]
    print(json.dumps({'label':label,'epoch':epoch,'model_id':cfg['model_id'],
                      'checkpoint':str(checkpoint.resolve())},ensure_ascii=False))


if __name__=='__main__':
    main()
