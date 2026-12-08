"""All-data, balanced pair preparation. No splitting, sampling or truncation."""
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np

SCHEMA_VERSION = 'lstm_all_data_v1'
TOKEN_PATTERN = r'<mask>|\w+|[^\w\s]'


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def mask_time(text):
    text = re.sub(r'\d+(?:[.,]\d+)*', '<mask>', str(text))
    text = re.sub(r'(?i)(thế\s+kỷ|thế\s+kỉ)\s+[IVXLCDM]+\b', r'\1 <mask>', text)
    return ' '.join(text.split())


def tokenize(text):
    return re.findall(TOKEN_PATTERN, text.casefold(), re.UNICODE)


def parse_year(value):
    try:
        year = Decimal(str(value).strip())
        if not year.is_finite() or year != year.to_integral_value():
            return None
        return int(year)
    except (InvalidOperation, ValueError):
        return None


def prepare(source, out, vocab_size):
    grouped = defaultdict(list)
    counts = Counter()
    seen = set()
    with Path(source).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        if not {'Nhân vật', 'Năm', 'Sự kiện'}.issubset(columns or []):
            raise ValueError('CSV requires Nhân vật, Năm, Sự kiện')
        for line, row in enumerate(reader, 2):
            counts['source_rows'] += 1
            person = (row.get('Nhân vật') or '').strip()
            year = parse_year(row.get('Năm', ''))
            text = mask_time(row.get('Sự kiện') or '')
            if not person or year is None or not re.search(r'[^\W\d_]', text.replace('<mask>', ''), re.UNICODE):
                counts['invalid_rows_removed'] += 1
                continue
            key = (person, year, text.casefold())
            if key in seen:
                counts['duplicate_person_year_masked_text_rows_removed'] += 1
                continue
            seen.add(key)
            grouped[person].append(dict(person=person, year=year, text=text, source_line=line))
    persons = sorted(grouped)
    events, a, b, labels = [], [], [], []
    event_offsets, pair_offsets = [0], [0]
    for person in persons:
        start = len(events)
        evs = grouped[person]
        for event in evs:
            event['event_id'] = len(events)
            events.append(event)
        person_pairs = 0
        for i in range(len(evs)):
            for j in range(i+1, len(evs)):
                if evs[i]['year'] == evs[j]['year']:
                    counts['same_year_unordered_pairs_excluded'] += 1
                    continue
                if evs[i]['text'].casefold() == evs[j]['text'].casefold():
                    counts['identical_masked_text_cross_year_pairs_excluded'] += 1
                    continue
                label = int(evs[i]['year'] < evs[j]['year'])
                a.extend((start+i, start+j))
                b.extend((start+j, start+i))
                labels.extend((label, 1-label))
                person_pairs += 2
        if person_pairs == 0:
            counts['persons_without_orderable_pairs'] += 1
        event_offsets.append(len(events))
        pair_offsets.append(len(a))
    if not labels:
        raise ValueError('No valid, different-year, distinguishable event pairs')
    token_rows = [tokenize(e['text']) for e in events]
    frequencies = Counter(t for row in token_rows for t in row)
    vocab = {'<pad>': 0, '<unk>': 1, '<mask>': 2}
    for token, _ in sorted(frequencies.items(), key=lambda item: (-item[1], item[0])):
        if len(vocab) >= vocab_size:
            break
        if token not in vocab:
            vocab[token] = len(vocab)
    encoded = [[vocab.get(token, 1) for token in row] or [1] for row in token_rows]
    offsets = np.cumsum([0]+[len(row) for row in encoded], dtype=np.int64)
    flat = np.asarray([token for row in encoded for token in row], dtype=np.int32)
    arrays = dict(a=np.asarray(a, dtype=np.int32), b=np.asarray(b, dtype=np.int32),
                  labels=np.asarray(labels, dtype=np.int64), token_ids=flat, token_offsets=offsets,
                  event_offsets=np.asarray(event_offsets, dtype=np.int64),
                  pair_offsets=np.asarray(pair_offsets, dtype=np.int64))
    np.savez_compressed(out/'prepared.npz', **arrays)
    with (out/'events.jsonl').open('x', encoding='utf-8') as stream:
        for event in events:
            stream.write(json.dumps(event, ensure_ascii=False)+'\n')
    write_json(out/'vocab.json', vocab)
    write_json(out/'persons.json', persons)
    write_json(out/'tokenizer.json', dict(type='unicode_regex', lowercase=True, pattern=TOKEN_PATTERN,
               masking='all Unicode decimal digits, numeric decimals, Roman centuries -> <mask>',
               special_tokens={'pad':0, 'unk':1, 'mask':2}, truncation=False))
    participating = np.unique(np.concatenate((arrays['a'], arrays['b'])))
    info = dict(schema_version=SCHEMA_VERSION, source=str(Path(source).resolve()), source_sha256=sha256(source),
                columns=columns, cleaning_counts=dict(counts), n_valid_events=len(events),
                n_events_participating_in_pairs=len(participating), n_persons=len(persons),
                n_persons_with_pairs=sum(pair_offsets[i+1]>pair_offsets[i] for i in range(len(persons))),
                n_unordered_pairs=len(labels)//2, n_training_pairs=len(labels),
                label_counts={'B_BEFORE_A':labels.count(0), 'A_BEFORE_B':labels.count(1)},
                vocabulary_size=len(vocab), vocabulary_limit=vocab_size,
                token_count=len(flat), unknown_tokens=int(np.count_nonzero(flat == 1)),
                max_tokens_per_event=max(map(len, encoded)), mean_tokens_per_event=len(flat)/len(events),
                split='all_valid_data_train_only', max_persons=None, max_events=None, max_pairs=None,
                pair_policy='all within-person different-year pairs with both orientations; exclude identical masked texts',
                year_usage='labels and audit metadata only; never encoder/classifier input',
                artifacts={name:sha256(out/name) for name in ['prepared.npz','events.jsonl','vocab.json','persons.json','tokenizer.json']})
    write_json(out/'data_info.json', info)
    return arrays, vocab, info
