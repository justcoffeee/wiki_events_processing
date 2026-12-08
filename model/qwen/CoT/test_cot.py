import csv
import json
import tempfile
import unittest
from pathlib import Path
from inference import parse_output,conversation
from storage import prepare,pending,commit_predictions,summarize,connect,totals

HERE=Path(__file__).resolve().parent


class Contracts(unittest.TestCase):
    def test_token_buckets_cover_every_pair_once_and_resume(self):
        from batching import build_token_buckets,pending_bucket
        from types import SimpleNamespace
        (HERE/'runs').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=HERE/'runs') as tmp:
            root=Path(tmp);source=root/'data.csv';out=root/'run';out.mkdir()
            with source.open('x',encoding='utf-8',newline='') as f:
                w=csv.writer(f);w.writerow(['Nhân vật','Năm','Sự kiện'])
                w.writerows([['A',1900,'Học'],['A',1901,'Tốt nghiệp'],['A',1902,'Đi làm việc tại công ty']])
            db,info=prepare(source,out,42)
            fake=SimpleNamespace(token_rows=lambda pairs:[list(range(len(a)+len(b))) for a,b in pairs])
            original=[tuple(r) for r in db.execute('SELECT * FROM pairs ORDER BY pair_id')]
            build_token_buckets(db,out,fake,'fixed-test-fingerprint')
            seen=set();cursor=(-1,-1)
            while True:
                batch=pending_bucket(db,cursor,2)
                if not batch:break
                self.assertEqual(len({r['length_hint'] for r in batch}),1)
                self.assertFalse(seen & {r['pair_id'] for r in batch})
                seen.update(r['pair_id'] for r in batch)
                output=dict(**parse_output('bad'),raw_output='bad',error=None,input_tokens=10,generated_tokens=1,truncated=False)
                commit_predictions(db,batch,[output]*len(batch),'test')
                cursor=(batch[-1]['length_hint'],batch[-1]['pair_id']+1)
            self.assertEqual(len(seen),info['n_pairs'])
            self.assertEqual(original,[tuple(r) for r in db.execute('SELECT * FROM pairs ORDER BY pair_id')])
            db.close();db=connect(out/'predictions.sqlite3')
            build_token_buckets(db,out,fake,'fixed-test-fingerprint')
            self.assertFalse(pending_bucket(db,(-1,-1),2))
            with self.assertRaises(ValueError):build_token_buckets(db,out,fake,'changed-fingerprint')
            db.close()

    def test_strict_json_and_no_label_imputation(self):
        good='{"explanation":"Văn bản không nêu quan hệ thời gian.","label":"UNCERTAIN"}'
        self.assertEqual(parse_output(good)['label'],'UNCERTAIN')
        for raw in ['A_BEFORE_B','```json\n'+good+'\n```','prefix '+good,
                    '{"label":"A_BEFORE_B"}', '{"label":"BAD","explanation":"x"}',
                    '{"label":"A_BEFORE_B","label":"B_BEFORE_A","explanation":"x"}',
                    '{"label":"A_BEFORE_B","explanation":""}',good+' extra']:
            result=parse_output(raw)
            self.assertEqual(result['parse_status'],'invalid')
            self.assertIsNone(result['label'])

    def test_prompt_has_only_two_event_texts_and_no_demonstrations(self):
        prompt=conversation('nội dung A','nội dung B')
        self.assertEqual([m['role'] for m in prompt],['system','user'])
        self.assertEqual(json.loads(prompt[1]['content']),{'A':'nội dung A','B':'nội dung B'})
        self.assertIn('Không dùng kiến thức bên ngoài',prompt[0]['content'])

    def test_resume_missing_labels_metrics_and_ranking_coverage(self):
        (HERE/'runs').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=HERE/'runs') as tmp:
            root=Path(tmp);source=root/'source.csv';out=root/'run';out.mkdir()
            with source.open('x',encoding='utf-8',newline='') as f:
                w=csv.writer(f);w.writerow(['Nhân vật','Năm','Sự kiện'])
                w.writerows([['A',1900,'Bắt đầu học năm 1900'],['A',1901,'Tốt nghiệp năm 1901'],
                             ['B',1900,'Nhập học năm 1900'],['B',1901,'Đi làm năm 1901']])
            db,info=prepare(source,out,42)
            batch=pending(db,(-1,-1),10)
            first=batch[:1];second=batch[1:]
            invalid=dict(**parse_output('not JSON'),raw_output='not JSON',error=None,input_tokens=10,generated_tokens=3,truncated=False)
            commit_predictions(db,first,[invalid],'test')
            db.close();db=connect(out/'predictions.sqlite3')
            remaining=pending(db,(-1,-1),10)
            self.assertEqual(len(remaining),1)
            pair=remaining[0]
            ya=db.execute('SELECT year FROM events WHERE event_id=?',(pair['event_a'],)).fetchone()[0]
            yb=db.execute('SELECT year FROM events WHERE event_id=?',(pair['event_b'],)).fetchone()[0]
            raw=json.dumps(dict(explanation='Một căn cứ trong câu.',label='A_BEFORE_B' if ya<yb else 'B_BEFORE_A'))
            output=dict(**parse_output(raw),raw_output=raw,error=None,input_tokens=10,generated_tokens=20,truncated=False)
            commit_predictions(db,remaining,[output],'test')
            result=summarize(db,out,info)
            self.assertEqual(totals(db)['invalid'],1)
            self.assertEqual(totals(db)['uncertain'],0)
            self.assertEqual(db.execute("SELECT predicted FROM predictions WHERE parse_status='invalid'").fetchone()[0],'')
            self.assertEqual(result['pairwise_accuracy_clear'],1.)
            self.assertEqual(result['pairwise_accuracy_all'],.5)
            self.assertEqual(result['n_evaluated_persons'],1)
            self.assertEqual(result['exact_match'],1.)
            db.close()


if __name__=='__main__':unittest.main()
