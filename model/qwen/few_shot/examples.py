"""Fixed external demonstrations; evaluation data are used only to reject overlap."""
import csv
import json
from collections import Counter
from storage import mask_time, read_json, sha256


def select_examples(path, shots, source):
    data = read_json(path)
    if not isinstance(data.get('origin'), str) or not data['origin'].strip():
        raise ValueError('External example set must declare its origin')
    pool = data['examples']
    if not 2 <= shots <= len(pool):
        raise ValueError(f'Use 2..{len(pool)} shots; odd counts have minimum imbalance of one')
    selected = pool[:shots]
    ids, texts, pairs = set(), set(), set()
    for example in selected:
        if example['id'] in ids: raise ValueError('Duplicate demonstration ID')
        ids.add(example['id'])
        if example['label'] not in ('A_BEFORE_B', 'B_BEFORE_A'):
            raise ValueError('Demonstrations must have clear A/B labels')
        for key in ('A', 'B'):
            text = example[key]
            if not text.strip() or text != mask_time(text):
                raise ValueError('Demonstrations must already be masked and nonempty')
            texts.add(text.casefold())
        pair = tuple(sorted((example['A'].casefold(), example['B'].casefold())))
        if pair[0] == pair[1] or pair in pairs: raise ValueError('Duplicate demonstration pair')
        pairs.add(pair)
    counts = Counter(e['label'] for e in selected)
    if abs(counts['A_BEFORE_B']-counts['B_BEFORE_A']) > 1:
        raise ValueError('Demonstrations must balance the two labels as closely as possible')
    checked = 0
    with source.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'Nhân vật', 'Năm', 'Sự kiện'}.issubset(reader.fieldnames or []):
            raise ValueError('Missing required data columns')
        for row in reader:
            checked += 1
            if mask_time(row.get('Sự kiện') or '').casefold() in texts:
                raise ValueError('External demonstration overlaps evaluation event; refusing leakage')
    return dict(origin=data['origin'], source_file=str(path.resolve()), source_sha256=sha256(path),
                shots=shots, label_counts=dict(counts), selection='fixed first N examples, no evaluation-based selection',
                balance='even: equal; odd: absolute label-count difference one',
                checked_source_rows_for_overlap=checked, evaluation_overlap=False, examples=selected)


def messages(examples, system):
    result = [{'role': 'system', 'content': system}]
    for example in examples:
        result.extend([{'role':'user','content':json.dumps({'A':example['A'],'B':example['B']},ensure_ascii=False)},
                       {'role':'assistant','content':example['label']}])
    return result
