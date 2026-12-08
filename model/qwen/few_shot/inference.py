"""Few-shot adapter for the same constrained decoder used by zero-shot."""
import importlib.util
import json
from pathlib import Path
import torch
from examples import messages

_path = Path(__file__).resolve().parent.parent / 'zero_shot/inference.py'
_spec = importlib.util.spec_from_file_location('shared_qwen_decoder', _path)
_shared = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_shared)
SYSTEM_PROMPT = _shared.SYSTEM_PROMPT


class LabelDecoder(_shared.LabelDecoder):
    def __init__(self, model_path, dtype='bfloat16', device='cuda', max_input_tokens=4096, examples=()):
        if not examples: raise ValueError('Few-shot inference requires demonstrations')
        self.examples = list(examples)
        super().__init__(model_path, dtype, device, max_input_tokens)
        self.prefix_messages = messages(self.examples, SYSTEM_PROMPT)
        self.prefix_ids = self.tokenizer.apply_chat_template(self.prefix_messages,
                    tokenize=True, return_dict=False, add_generation_prompt=False, enable_thinking=False)
        with torch.inference_mode():
            prefix = torch.tensor([self.prefix_ids], device=device)
            self.prefix_cache = self.model(input_ids=prefix, attention_mask=torch.ones_like(prefix),
                                          use_cache=True, logits_to_keep=1).past_key_values

    def token_rows(self, pairs):
        conversations = [self.prefix_messages + [{'role':'user','content':json.dumps({'A':a,'B':b},ensure_ascii=False)}]
                         for a,b in pairs]
        rows = self.tokenizer.apply_chat_template(conversations, tokenize=True, return_dict=False,
                     padding=False, add_generation_prompt=True, enable_thinking=False)
        if len(pairs)==1 and rows and isinstance(rows[0],int): rows=[rows]
        for row in rows:
            if row[:len(self.prefix_ids)] != self.prefix_ids:
                raise ValueError('Few-shot shared prefix differs from complete conversation')
        return rows
