import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from data import mask_time, parse_year, prepare
from network import PairBiLSTM
from train import HERE, new_run, person_batch, sequences


class LSTMContracts(unittest.TestCase):
    def fixture(self, path):
        with path.open('w', encoding='utf-8-sig', newline='') as stream:
            writer=csv.writer(stream)
            writer.writerow(['Nhân vật','Năm','Sự kiện','Score'])
            writer.writerows([
                ['A',1900,'Bắt đầu học năm 1900',1],
                ['A',1901,'Tốt nghiệp năm 1901',1],
                ['A',1901,'Nhận bằng năm 1901',1],
                ['A',1902,'Đi làm năm 1902',1],
                ['A',1902,'Đi làm năm 1902',1],
                ['B',2000,'Hoàn thành công trình năm 2000',1],
                ['B',2001,'Hoàn thành công trình năm 2001',1],
                ['B',2002,'Nghỉ hưu năm 2002',1],
                ['C',1980,'Xuất bản sách năm 1980',1],
                ['C',1980,'Nhận giải thưởng năm 1980',1],
                ['D','','Thiếu năm',1],
            ])

    def test_mask_years_and_balanced_full_pairs(self):
        self.assertEqual(mask_time('12/03/1998, 1.234 tuổi; thế kỷ XIX'), '<mask>/<mask>/<mask>, <mask> tuổi; thế kỷ <mask>')
        for value in ('NaN','Infinity','','1900.5'):
            self.assertIsNone(parse_year(value))
        self.assertEqual(parse_year('-300.0'), -300)
        (HERE/'runs').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='test_data_',dir=HERE/'runs') as tmp:
            root=Path(tmp)
            source=root/'source.csv'
            self.fixture(source)
            out=new_run(root/'prepared')
            arrays,vocab,info=prepare(source,out,64)
            self.assertEqual(info['n_valid_events'],9)
            self.assertEqual(info['n_training_pairs'],14)
            self.assertEqual(info['label_counts'],{'B_BEFORE_A':7,'A_BEFORE_B':7})
            self.assertEqual(info['cleaning_counts']['same_year_unordered_pairs_excluded'],2)
            self.assertEqual(info['cleaning_counts']['identical_masked_text_cross_year_pairs_excluded'],1)
            self.assertEqual(info['n_persons_with_pairs'],2)
            pairs={(int(a),int(b)):int(y) for a,b,y in zip(arrays['a'],arrays['b'],arrays['labels'])}
            for (a,b),label in pairs.items():
                self.assertEqual(pairs[(b,a)],1-label)
            texts=[json.loads(line)['text'] for line in (out/'events.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertFalse(any(any(c.isdecimal() for c in text) for text in texts))
            seqs=sequences(arrays)
            ids,lengths,a,b,y=person_batch(arrays,seqs,[1,0],'cpu')
            model=PairBiLSTM(len(vocab),8,8,8,0)
            logits=model(ids,lengths,a,b)
            self.assertEqual(tuple(logits.shape),(14,2))
            loss=torch.nn.functional.cross_entropy(logits,y)
            loss.backward()
            self.assertGreater(float(model.embedding.weight.grad.abs().sum()),0)
            with self.assertRaises(FileExistsError): new_run(out)

    def test_four_complete_epochs_and_reproducible_resume(self):
        (HERE/'runs').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='test_cli_',dir=HERE/'runs') as tmp:
            root=Path(tmp)
            source=root/'source.csv'
            self.fixture(source)
            base=[sys.executable,'-B','-X','utf8',str(HERE/'train.py'),'--data',str(source),
                  '--epochs','4','--device','cpu','--threads','1','--embedding-dim','8',
                  '--hidden-size','8','--classifier-dim','8','--vocab-size','64','--persons-per-batch','1','--log-every','1']
            first=subprocess.run(base+['--out',str(root/'full')],capture_output=True,text=True,encoding='utf-8',timeout=120)
            self.assertEqual(first.returncode,0,first.stdout+first.stderr)
            history=json.loads((root/'full/history.json').read_text())
            self.assertEqual([r['epoch'] for r in history],[1,2,3,4])
            self.assertTrue(all(r['n_training_pairs']==14 and r['metric_scope']=='train_only' for r in history))
            second=subprocess.run(base+['--resume',str(root/'full/checkpoint_epoch_02.pt'),'--out',str(root/'resumed')],capture_output=True,text=True,encoding='utf-8',timeout=120)
            self.assertEqual(second.returncode,0,second.stdout+second.stderr)
            original=torch.load(root/'full/model.pt',weights_only=True)
            resumed=torch.load(root/'resumed/model.pt',weights_only=True)
            for key in original:
                self.assertTrue(torch.equal(original[key],resumed[key]),key)


if __name__=='__main__':
    unittest.main()
