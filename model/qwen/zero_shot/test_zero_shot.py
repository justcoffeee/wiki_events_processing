import csv
import json
import math
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from storage import prepare,pending,commit_predictions,summarize,connect,mask_time,totals

HERE=Path(__file__).resolve().parent


class Contracts(unittest.TestCase):
    def test_complete_unique_pairs_resume_and_ties(self):
        (HERE/'runs').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='unit_',dir=HERE/'runs') as tmp:
            root=Path(tmp)
            source=root/'data.csv'
            with source.open('w',encoding='utf-8-sig',newline='') as stream:
                writer=csv.writer(stream)
                writer.writerow(['Nhân vật','Năm','Sự kiện'])
                writer.writerows([
                    ['A',1900,'Bắt đầu học năm 1900'],['A',1901,'Tốt nghiệp năm 1901'],
                    ['A',1901,'Nhận bằng năm 1901'],['A',1902,'Đi làm năm 1902'],
                    ['A',1902,'Đi làm năm 1902'],['B',2000,'Hoàn thành dự án năm 2000'],
                    ['B',2001,'Hoàn thành dự án năm 2001'],['B',2002,'Nghỉ hưu năm 2002'],
                    ['C',1980,'Xuất bản năm 1980'],['C',1980,'Nhận giải năm 1980'],
                    ['D','','Thiếu năm'],
                ])
            out=root/'run'
            out.mkdir()
            db,info=prepare(source,out,42)
            self.assertEqual(info['n_pairs'],7)
            self.assertEqual(info['n_events'],9)
            self.assertEqual(totals(db)['processed'],0)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM predictions').fetchone()[0],0)
            batch=pending(db,(-1,-1),3)
            predictions=[]
            for pair in batch:
                ya=db.execute('SELECT year FROM events WHERE event_id=?',(pair['event_a'],)).fetchone()[0]
                yb=db.execute('SELECT year FROM events WHERE event_id=?',(pair['event_b'],)).fetchone()[0]
                predictions.append({'label':'A_BEFORE_B' if ya<yb else 'B_BEFORE_A'})
            commit_predictions(db,batch,predictions,'test')
            db.close()
            db=connect(out/'predictions.sqlite3')
            self.assertEqual(totals(db)['processed'],3)
            remaining=pending(db,(-1,-1),100)
            self.assertEqual(len(remaining),4)
            self.assertFalse({p['pair_id'] for p in batch}&{p['pair_id'] for p in remaining})
            predictions=[]
            for pair in remaining:
                ya=db.execute('SELECT year FROM events WHERE event_id=?',(pair['event_a'],)).fetchone()[0]
                yb=db.execute('SELECT year FROM events WHERE event_id=?',(pair['event_b'],)).fetchone()[0]
                predictions.append({'label':'A_BEFORE_B' if ya<yb else 'B_BEFORE_A'})
            commit_predictions(db,remaining,predictions,'test')
            result=summarize(db,out,info)
            self.assertTrue(result['complete'])
            self.assertEqual(result['pairwise_accuracy_clear'],1)
            self.assertEqual(result['macro_f1_clear'],1)
            self.assertEqual(result['n_evaluated_persons'],2)
            person_a=next(json.loads(s) for s in (out/'persons.jsonl').read_text(encoding='utf-8').splitlines() if json.loads(s).get('person')=='A')
            self.assertEqual(person_a['exact_match'],1)
            self.assertAlmostEqual(person_a['kendall_tau_b'],math.sqrt(5/6))
            self.assertEqual(person_a['kendall_tau_comparable'],1)
            with self.assertRaises(sqlite3.IntegrityError):
                commit_predictions(db,batch,[{'label':'UNCERTAIN'}]*len(batch),'test')
            db.rollback()
            self.assertEqual(totals(db)['processed'],7)
            db.close()

    def test_no_metadata_in_prompt_and_label_only(self):
        from inference import conversation,SYSTEM_PROMPT
        text=mask_time('12/03/1980, thế kỷ XIX')
        self.assertEqual(text,'<mask>/<mask>/<mask>, thế kỷ <mask>')
        messages=conversation('a','b')
        self.assertEqual(len(messages),2)
        self.assertEqual(json.loads(messages[1]['content']),{'A':'a','B':'b'})
        self.assertNotIn('suy luận',SYSTEM_PROMPT)
        self.assertNotIn('ví dụ',SYSTEM_PROMPT)

    def test_prefix_cache_matches_full_forward(self):
        import torch
        from transformers import Qwen2Config,Qwen2ForCausalLM
        from inference import LabelDecoder
        torch.set_num_threads(1)
        torch.manual_seed(42)
        config=Qwen2Config(vocab_size=32,hidden_size=16,intermediate_size=32,num_hidden_layers=2,
                           num_attention_heads=2,num_key_value_heads=1,max_position_embeddings=128)
        decoder=object.__new__(LabelDecoder)
        decoder.device='cpu'
        decoder.tokenizer=SimpleNamespace(pad_token_id=0)
        decoder.model=Qwen2ForCausalLM(config).eval()
        decoder.prefix_ids=[5,6,7]
        decoder.first_tokens=torch.tensor([1,2,3])
        with torch.inference_mode():
            decoder.prefix_cache=decoder.model(input_ids=torch.tensor([[5,6,7]]),use_cache=True,logits_to_keep=1).past_key_values
        rows=[[5,6,7,8,9],[5,6,7,10,11,12,13]]
        full=decoder.full_logits(rows)
        cached=decoder.cached_logits(rows)
        self.assertTrue(torch.allclose(full,cached,atol=1e-6), (full,cached))
        self.assertTrue(torch.equal(full.argmax(-1),cached.argmax(-1)))
        self.assertTrue(torch.allclose(cached,decoder.cached_logits(rows),atol=1e-6))
        self.assertEqual(decoder.prefix_cache.get_seq_length(),3)


if __name__=='__main__': unittest.main()
