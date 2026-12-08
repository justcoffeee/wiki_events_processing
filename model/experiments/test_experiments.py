"""Contract tests for leakage, abstentions, ranking and output protection."""
import argparse
import csv
import json
import random
import tempfile
import unittest
from pathlib import Path
from common import RUNS, dataset, mask_time, new_run, parse_prediction, read_json, read_rows
from evaluate import metrics
from prepare import prepare


class Contracts(unittest.TestCase):
    def test_reorganized_layout(self):
        from common import ROOT, RUN_ROOTS
        from phobert import original, ORIGINAL_SCRIPT
        module = original()
        self.assertEqual(module.DATA_FILE, ROOT/'data process'/'data_ai.csv')
        self.assertEqual(module.MODEL_DIR, ROOT/'model/phobert/order_model')
        self.assertTrue(ORIGINAL_SCRIPT.is_file())
        self.assertTrue(module.MODEL_DIR.is_dir())
        for run_root in RUN_ROOTS:
            run_root.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(prefix='layout_', dir=run_root) as tmp:
                created = new_run(Path(tmp)/'fresh')
                self.assertTrue(created.is_dir())
                with self.assertRaises(FileExistsError):
                    new_run(created)
        with self.assertRaises(ValueError):
            new_run(ROOT/'model/qwen/not_a_run')

    def test_mask_and_parser(self):
        self.assertEqual(mask_time('Năm 1998–2000, 12/03; 1.234; thế kỷ XIX'),
                         'Năm <mask>–<mask>, <mask>/<mask>; <mask>; thế kỷ <mask>')
        self.assertEqual(parse_prediction('```json\n{"label":"A_BEFORE_B"}\n```'), ('A_BEFORE_B', None))
        for bad in ('A_BEFORE_B', '{"label":"WRONG"}', 'Reason A_BEFORE_B {"label":"B_BEFORE_A"}', '[]', 'null'):
            self.assertEqual(parse_prediction(bad)[1], 'invalid_json_or_label')

    def test_metrics_ranking_and_failures(self):
        pairs = [dict(pair_id=str(i), person='p', a_id=a, b_id=b, label=y)
                 for i, (a,b,y) in enumerate([('e0','e1',1), ('e0','e2',0), ('e1','e2',0)])]
        timelines = [dict(person='p', events=[dict(event_id=f'e{i}', year=y) for i,y in enumerate([2,3,1])])]
        perfect = [dict(pair_id=p['pair_id'], label='A_BEFORE_B' if p['label'] else 'B_BEFORE_A') for p in pairs]
        result, _ = metrics(pairs, timelines, perfect)
        for key in ('accuracy', 'macro_f1', 'kendall_tau', 'exact_match'):
            self.assertEqual(result[key], 1)
        reverse = [dict(pair_id=p['pair_id'], label='B_BEFORE_A' if p['label'] else 'A_BEFORE_B') for p in pairs]
        result, _ = metrics(pairs, timelines, reverse)
        self.assertEqual(result['kendall_tau'], -1)
        result, _ = metrics(pairs, timelines, [dict(pair_id='0', label='UNCERTAIN', error='invalid_json_or_label')])
        self.assertEqual((result['accuracy'], result['macro_f1'], result['missing'], result['parse_errors']), (0,0,2,1))
        self.assertEqual(result['n_persons'], 1)
        with self.assertRaises(ValueError):
            metrics(pairs, timelines, [perfect[0], perfect[0]])

    def test_dataset_disjoint_complete_reproducible(self):
        RUNS.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='contracts_', dir=RUNS) as tmp:
            root = Path(tmp)
            source = root/'source.csv'
            with source.open('w', encoding='utf-8-sig', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['Nhân vật', 'Năm', 'Sự kiện'])
                for i in range(12):
                    # Non-numeric distinguishing text survives masking.
                    name = chr(65+i)
                    for year, event in [(1900,'bắt đầu'), (1901,'học'), (1901,'thi'), (1902,'nghỉ')]:
                        writer.writerow([name,year,f'{name} {event} năm {year}'])
                writer.writerow(['A','','thiếu năm'])
                writer.writerow(['A',1900,'A bắt đầu năm 1900'])
                writer.writerow(['A',1904,'sự kiện chung 1904'])
                writer.writerow(['B',1905,'sự kiện chung 1905'])
            def run(name):
                args = argparse.Namespace(out=root/name, data=source, seed=42, val_ratio=.2,
                                          test_ratio=.2, max_events=12, max_persons=None, max_event_chars=None)
                prepare(args)
                return root/name
            a, b = run('a'), run('b')
            self.assertEqual(read_json(a/'manifest.json'), read_json(b/'manifest.json'))
            people = read_json(a/'split_persons.json')
            self.assertFalse(set(people['train']) & set(people['test']))
            self.assertFalse(set(people['validation']) & set(people['test']))
            self.assertFalse(set(people['train']) & set(people['validation']))
            texts = []
            for split in people:
                timelines = read_rows(a/f'{split}_timelines.jsonl')
                pairs = read_rows(a/f'{split}_pairs.jsonl')
                self.assertEqual(len(pairs), sum(len(t['events'])*(len(t['events'])-1)//2 for t in timelines))
                texts.append({e['text'] for t in timelines for e in t['events']})
                for t in timelines:
                    self.assertEqual(len(t['events']), len({e['year'] for e in t['events']}))
                for pair in pairs:
                    self.assertNotRegex(pair['text1']+pair['text2'], r'\d')
            self.assertFalse(texts[0] & texts[1] or texts[1] & texts[2] or texts[0] & texts[2])
            dataset(a)
            with self.assertRaises(FileExistsError):
                new_run(a)
            with (a/'test_pairs.jsonl').open('a', encoding='utf-8') as f:
                f.write('\n')
            with self.assertRaises(ValueError):
                dataset(a)

    def test_fewshot_and_supervision(self):
        from llm import choose_examples, encode_supervised, messages
        rows = [dict(pair_id=f'train:{i}', text1='A', text2='B', label=i%2, year=1900, person='SECRET') for i in range(8)]
        selected = choose_examples(rows, 4, 42)
        self.assertEqual(selected, choose_examples(rows, 4, 42))
        self.assertEqual(sum(r['label'] for r in selected), 2)
        self.assertNotIn('SECRET', json.dumps(messages(rows[0], 'cot', [])))
        class Tokenizer:
            eos_token_id = 9
            def apply_chat_template(self, *args, **kwargs): return [1,2,3]
            def encode(self, *args, **kwargs): return [4,5]
        item = encode_supervised(Tokenizer(), rows[:1], 6)[0]
        self.assertEqual(item['labels'], [-100,-100,-100,4,5,9])
        with self.assertRaises(ValueError):
            encode_supervised(Tokenizer(), rows, 5)

    def test_real_chat_template_contract(self):
        # No downloaded model: exercise the INSTALLED tokenizer API, whose
        # return_dict default changed across Transformers releases.
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast
        from llm import render, messages, preflight
        tokenizer = Tokenizer(models.WordLevel({'[UNK]':0, '[EOS]':1}, unk_token='[UNK]'))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        tok = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token='[UNK]', eos_token='[EOS]')
        tok.chat_template = "{% for m in messages %}{{ m['role'] + ': ' + m['content'] + '\\n' }}{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"
        ids = render(tok, messages(dict(text1='a', text2='b'), 'zero-shot', []))
        self.assertIsInstance(ids, list)
        self.assertTrue(all(isinstance(i, int) for i in ids))
        args = argparse.Namespace(min_free_disk_gib=0, execute_training=False)
        with self.assertRaisesRegex(RuntimeError, '--execute-training'):
            preflight(args, None, training=True)


if __name__ == '__main__':
    unittest.main()
