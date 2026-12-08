import csv
import json
import tempfile
import unittest
from pathlib import Path
from examples import messages, select_examples

HERE = Path(__file__).resolve().parent


class FewShotContracts(unittest.TestCase):
    def test_fixed_balanced_external_examples_and_schema(self):
        (HERE/'runs').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=HERE/'runs') as tmp:
            source=Path(tmp)/'source.csv'
            with source.open('x',encoding='utf-8',newline='') as f:
                w=csv.writer(f); w.writerow(['Nhân vật','Năm','Sự kiện'])
                w.writerow(['X',1900,'Một nội dung đánh giá riêng biệt.'])
            selected=select_examples(HERE/'synthetic_examples.json',3,source)
            self.assertEqual(selected['label_counts'],{'A_BEFORE_B':2,'B_BEFORE_A':1})
            self.assertFalse(selected['evaluation_overlap'])
            self.assertEqual(select_examples(HERE/'synthetic_examples.json',4,source)['label_counts'],
                             {'A_BEFORE_B':2,'B_BEFORE_A':2})
            prompt=messages(selected['examples'],'system')
            self.assertEqual([m['role'] for m in prompt],['system','user','assistant','user','assistant','user','assistant'])
            for m in prompt[1::2]:
                self.assertEqual(set(json.loads(m['content'])),{'A','B'})
            self.assertEqual(selected,select_examples(HERE/'synthetic_examples.json',3,source))

    def test_evaluation_overlap_is_rejected(self):
        (HERE/'runs').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=HERE/'runs') as tmp:
            source=Path(tmp)/'source.csv'
            example=json.loads((HERE/'synthetic_examples.json').read_text(encoding='utf-8'))['examples'][0]
            with source.open('x',encoding='utf-8',newline='') as f:
                w=csv.writer(f); w.writerow(['Nhân vật','Năm','Sự kiện'])
                w.writerow(['X',1900,example['A']])
            with self.assertRaisesRegex(ValueError,'overlaps evaluation'):
                select_examples(HERE/'synthetic_examples.json',3,source)


if __name__=='__main__': unittest.main()
