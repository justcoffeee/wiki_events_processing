"""Optional CUDA Graph experiment on synthetic inputs; does not access evaluation data."""
import datetime
import json
import os
import time
from pathlib import Path
import torch


class GraphEngine:
    def __init__(self,decoder,batch,capacity=736):
        from transformers import StaticCache
        self.decoder=decoder;self.model=decoder.model;self.batch=batch;self.capacity=capacity
        self.steps=decoder.max_new_tokens;self.pad=decoder.tokenizer.pad_token_id
        eos=self.model.generation_config.eos_token_id
        self.eos=torch.tensor(eos if isinstance(eos,list) else [eos],device='cuda')
        self.penalty=self.model.generation_config.repetition_penalty
        self.cache=StaticCache(config=self.model.config,max_cache_len=capacity)
        self.token=torch.zeros((batch,1),dtype=torch.long,device='cuda')
        self.positions=torch.zeros_like(self.token)
        self.history=torch.full((batch,self.steps),self.pad,dtype=torch.long,device='cuda')
        self.index=torch.ones((1,),dtype=torch.long,device='cuda')
        self.finished=torch.zeros(batch,dtype=torch.bool,device='cuda')
        self.repeat_history=torch.zeros((batch,capacity),dtype=torch.long,device='cuda')
        self.key_valid=torch.ones((batch,capacity),dtype=torch.bool,device='cuda')
        self.slots=torch.arange(capacity,device='cuda')[None,:]
        self.minimum=torch.finfo(self.model.dtype).min
        self.attention=torch.zeros((batch,1,1,capacity),dtype=self.model.dtype,device='cuda')
        self.graph=None

    def choose(self,logits):
        scores=logits.float()
        selected=scores.gather(1,self.repeat_history)
        penalized=torch.where(selected<0,selected*self.penalty,selected/self.penalty)
        scores.scatter_(1,self.repeat_history,penalized)
        return scores.argmax(-1)

    def step(self):
        logits=self.model(input_ids=self.token,position_ids=self.positions,
                          attention_mask={'full_attention':self.attention},past_key_values=self.cache,
                          use_cache=True,logits_to_keep=1).logits[:,-1,:]
        chosen=self.choose(logits)
        chosen=torch.where(self.finished,self.pad,chosen)
        self.history.scatter_(1,self.index.expand(self.batch,1),chosen[:,None])
        self.finished.logical_or_(torch.isin(chosen,self.eos))
        self.repeat_history.scatter_(1,self.cache.layers[0].cumulative_length.expand(self.batch,1),chosen[:,None])
        self.token.copy_(chosen[:,None]);self.positions.add_(1);self.index.add_(1)
        allowed=self.key_valid & (self.slots<=self.cache.layers[0].cumulative_length)
        self.attention.fill_(self.minimum).masked_fill_(allowed[:,None,None,:],0.)

    def prefill(self,ids,mask):
        width=ids.shape[1]
        if width+self.steps>self.capacity:raise ValueError('Graph capacity exceeded')
        self.cache.reset();self.history.fill_(self.pad);self.finished.zero_();self.index.fill_(1)
        # Unused slots repeat an ALREADY present prompt token, so the repetition
        # penalty set exactly equals prompt + generated tokens (no invented EOS).
        self.repeat_history.copy_(ids[:,:1].expand(self.batch,self.capacity))
        self.repeat_history[:,:width].copy_(ids)
        self.key_valid.fill_(True);self.key_valid[:,:width].copy_(mask.bool())
        allowed=self.key_valid[:,None,None,:] & (self.slots[:,None,None,:]<=torch.arange(width,device='cuda')[None,None,:,None])
        attention=torch.zeros_like(allowed,dtype=self.model.dtype).masked_fill_(~allowed,self.minimum)
        positions=(mask.cumsum(-1)-1).masked_fill(mask==0,1)
        logits=self.model(input_ids=ids,position_ids=positions,attention_mask={'full_attention':attention},
                          past_key_values=self.cache,use_cache=True,logits_to_keep=1).logits[:,-1,:]
        chosen=self.choose(logits)
        self.history[:,0].copy_(chosen);self.token.copy_(chosen[:,None]);self.positions.copy_(mask.sum(-1)[:,None])
        self.repeat_history[:,width].copy_(chosen);self.finished.copy_(torch.isin(chosen,self.eos))
        allowed=self.key_valid & (self.slots<=width)
        self.attention.fill_(self.minimum).masked_fill_(allowed[:,None,None,:],0.)

    @torch.inference_mode()
    def infer_tokens(self,ids,mask):
        if ids.shape[0]!=self.batch:raise ValueError('Graph batch mismatch')
        self.prefill(ids,mask)
        if self.graph is None:
            side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):self.step()
            torch.cuda.current_stream().wait_stream(side)
            self.prefill(ids,mask);torch.cuda.synchronize()
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):self.step()
            self.prefill(ids,mask)
        for _ in range(self.steps-1):self.graph.replay()
        return self.history.cpu().tolist()


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--batch',type=int,default=2)
    ap.add_argument('--capacity',type=int,default=736)
    args=ap.parse_args()
    here=Path(__file__).resolve().parent
    out=here/'benchmarks'/('graph_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True,exist_ok=False)
    import shutil
    shutil.copyfile(__file__,out/'graph_source.py')
    for key in ('HF_HOME','TORCH_HOME','PYTORCH_KERNEL_CACHE_PATH'):os.environ[key]=str(out/'cache'/key)
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TOKENIZERS_PARALLELISM']='false'
    from inference import JsonDecoder,conversation
    from run import LOCAL_MODEL
    torch.set_num_threads(4)
    decoder=JsonDecoder(LOCAL_MODEL)
    pool=[('Cô bắt đầu một công việc.','Cô kết thúc công việc đó.'),
          ('Ông tham gia một hội nghị khoa học.','Ông viết một bài báo nghiên cứu.'),
          ('Bà nghỉ hưu.','Bà được tuyển dụng vào công ty.')]
    pairs=[pool[i%len(pool)] for i in range(args.batch)]
    start=time.monotonic()
    baseline=decoder.infer(pairs)
    baseline_seconds=time.monotonic()-start
    torch.cuda.empty_cache()
    rows=decoder.tokenizer.apply_chat_template([conversation(a,b) for a,b in pairs],tokenize=True,
           return_dict=False,padding=False,add_generation_prompt=True,enable_thinking=False)
    width=max(map(len,rows))
    ids=torch.tensor([[decoder.tokenizer.pad_token_id]*(width-len(row))+row for row in rows],device='cuda')
    mask=torch.tensor([[0]*(width-len(row))+[1]*len(row) for row in rows],device='cuda')
    result={}
    try:
        engine=GraphEngine(decoder,len(pairs),capacity=args.capacity)
        start=time.monotonic();tokens=engine.infer_tokens(ids,mask);seconds=time.monotonic()-start
        raw=decoder.tokenizer.batch_decode(tokens,skip_special_tokens=True)
        expected=[r['raw_output'] for r in baseline]
        # Mask trailing generated pads exactly as HF.generate does after EOS.
        result=dict(status='passed' if raw==expected else 'mismatch',seconds_first=seconds,
                    baseline_seconds=baseline_seconds,batch=args.batch,capacity=args.capacity,
                    exact_match_count=sum(a==b for a,b in zip(raw,expected)),baseline_raw=expected,graph_raw=raw)
        start=time.monotonic();tokens=engine.infer_tokens(ids,mask)
        result['seconds_replay']=time.monotonic()-start
    except Exception as exc:
        import traceback
        result=dict(status='unsupported_or_error',error=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
    with (out/'result.json').open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k not in ('baseline_raw','graph_raw')},ensure_ascii=False,indent=2),flush=True)
    print(out,flush=True)
