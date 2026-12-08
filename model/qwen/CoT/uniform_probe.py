"""Synthetic equal-length versus padded prompt timing; no evaluation data."""
import datetime,json,os,time
from pathlib import Path

if __name__=='__main__':
    here=Path(__file__).resolve().parent
    out=here/'benchmarks'/('uniform_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True,exist_ok=False)
    for key in ('HF_HOME','TORCH_HOME','PYTORCH_KERNEL_CACHE_PATH'):os.environ[key]=str(out/'cache'/key)
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TOKENIZERS_PARALLELISM']='false'
    import torch
    from inference import JsonDecoder,conversation
    from run import LOCAL_MODEL
    torch.set_num_threads(4)
    decoder=JsonDecoder(LOCAL_MODEL)
    pair=('Bà nghỉ hưu.','Bà được tuyển dụng vào công ty.')
    row=decoder.tokenizer.apply_chat_template(conversation(*pair),tokenize=True,return_dict=False,
              add_generation_prompt=True,enable_thinking=False)
    size=64
    base=torch.tensor([row]*size,device='cuda')
    records=[]
    with torch.inference_mode():
        for padding in (1,0,0,1):
            ids=torch.cat((torch.full((size,padding),decoder.tokenizer.pad_token_id,device='cuda'),base),dim=1)
            mask=torch.cat((torch.zeros((size,padding),device='cuda',dtype=torch.long),torch.ones_like(base)),dim=1)
            torch.cuda.synchronize();start=time.monotonic()
            result=decoder.model.generate(input_ids=ids,attention_mask=mask,do_sample=False,num_beams=1,
                        max_new_tokens=96,use_cache=True,logits_to_keep=1,pad_token_id=decoder.tokenizer.pad_token_id)
            torch.cuda.synchronize();seconds=time.monotonic()-start
            tokens=result[:,ids.shape[1]:].cpu()
            raw=decoder.tokenizer.batch_decode(tokens,skip_special_tokens=True)
            record=dict(batch=size,left_padding=padding,seconds=seconds,decoded_steps=tokens.shape[1],
                        physical_tokens_per_second=tokens.numel()/seconds,raw_first=raw[0])
            records.append(record);print(json.dumps(record,ensure_ascii=False),flush=True)
    with (out/'result.json').open('x',encoding='utf-8') as f:json.dump(records,f,ensure_ascii=False,indent=2)
    print(out,flush=True)
