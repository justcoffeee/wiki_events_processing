"""Create disjoint-person supervised pairs without exposing years to the prompt."""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import random
import re
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path


def mask_time(text: str) -> str:
    # Same substitutions as model/Llama/CoT_zero_shot/storage.py.
    text = re.sub(r'\d+(?:[.,]\d+)*', '<mask>', str(text))
    text = re.sub(r'(?i)(thế\s+kỷ|thế\s+kỉ)\s+[IVXLCDM]+\b', r'\1 <mask>', text)
    return ' '.join(text.split())


def year_value(value: str) -> int | None:
    try:
        number = Decimal(str(value).strip())
        return int(number) if number.is_finite() and number == number.to_integral_value() else None
    except (InvalidOperation, ValueError):
        return None


def digest(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def stable_int(*parts: object) -> int:
    return int.from_bytes(hashlib.sha256(':'.join(map(str, parts)).encode()).digest()[:8], 'big')


def pair_rows(name: str, events: list[tuple[int, int, str]], seed: int):
    for (row_a, year_a, text_a), (row_b, year_b, text_b) in itertools.combinations(events, 2):
        if year_a == year_b or text_a.casefold() == text_b.casefold():
            continue
        if stable_int(seed, row_a, row_b, 'orientation') & 1:
            row_a, row_b = row_b, row_a
            year_a, year_b = year_b, year_a
            text_a, text_b = text_b, text_a
        yield {
            'person': name, 'source_row_a': row_a, 'source_row_b': row_b,
            'event_a': text_a, 'event_b': text_b,
            'year_a': year_a, 'year_b': year_b,
            'label': 'A_BEFORE_B' if year_a < year_b else 'B_BEFORE_A',
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--train-pairs', type=int, default=4096)
    ap.add_argument('--eval-pairs', type=int, default=512)
    ap.add_argument('--train-per-person', type=int, default=8)
    ap.add_argument('--eval-max-person-pairs', type=int, default=40)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)

    grouped: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    seen = set()
    counts = Counter()
    with args.source.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        if not {'Nhân vật', 'Năm', 'Sự kiện'}.issubset(columns or []):
            raise ValueError(f'CSV columns {columns}; need Nhân vật, Năm, Sự kiện')
        for row_number, row in enumerate(reader, 2):
            counts['source_rows'] += 1
            person = (row.get('Nhân vật') or '').strip()
            year = year_value(row.get('Năm', ''))
            text = mask_time(row.get('Sự kiện') or '')
            if not person or year is None or not re.search(r'[^\W\d_]', text.replace('<mask>', ''), re.UNICODE):
                counts['invalid_rows'] += 1
                continue
            key = (person, year, text.casefold())
            if key in seen:
                counts['duplicate_person_year_masked_text_rows'] += 1
                continue
            seen.add(key)
            grouped[person].append((row_number, year, text))

    names = sorted(grouped)
    random.Random(args.seed).shuffle(names)
    n_test = max(1, round(len(names) * .1))
    n_val = max(1, round(len(names) * .1))
    person_lists = {
        'test': sorted(names[:n_test]),
        'validation': sorted(names[n_test:n_test+n_val]),
        'train': sorted(names[n_test+n_val:]),
    }
    person_sets = {k: set(v) for k, v in person_lists.items()}
    assert not any(person_sets[a] & person_sets[b] for a, b in itertools.combinations(person_sets, 2))
    split_doc = {'seed': args.seed, 'method': 'shuffle sorted cleaned person names, 80/10/10',
                 'persons': person_lists, 'source_sha256': digest(args.source), 'source_columns': columns}
    (args.out/'person_split.json').write_text(json.dumps(split_doc, ensure_ascii=False, indent=2), encoding='utf-8')

    train_candidates = []
    eval_candidates = {'validation': [], 'test': []}
    eligible_pair_counts = Counter()
    for name in sorted(grouped):
        split = next(k for k, v in person_sets.items() if name in v)
        pairs = list(pair_rows(name, grouped[name], args.seed))
        eligible_pair_counts[split] += len(pairs)
        counts[f'{split}_persons_with_pairs'] += bool(pairs)
        if split == 'train':
            rng = random.Random(stable_int(args.seed, name, 'train-sample'))
            train_candidates.extend(rng.sample(pairs, min(len(pairs), args.train_per_person)))
        elif 1 <= len(pairs) <= args.eval_max_person_pairs:
            eval_candidates[split].append((name, pairs))

    rng = random.Random(args.seed + 1)
    rng.shuffle(train_candidates)
    selected = {'train': train_candidates[:args.train_pairs]}
    for split in ('validation', 'test'):
        groups = eval_candidates[split]
        random.Random(stable_int(args.seed, split, 'eval-order')).shuffle(groups)
        rows = []
        for _, pairs in groups:
            if len(rows) + len(pairs) <= args.eval_pairs:
                rows.extend(pairs)
        selected[split] = rows
    if any(not rows for rows in selected.values()):
        raise RuntimeError('One split has no selected pairs')

    info = {'source': str(args.source.resolve()), 'source_sha256': digest(args.source),
            'source_columns': columns, 'seed': args.seed, 'cleaning_counts': dict(counts),
            'eligible_pairs_by_split': dict(eligible_pair_counts),
            'selected_pairs_by_split': {k: len(v) for k, v in selected.items()},
            'selected_persons_by_split': {k: len({r['person'] for r in v}) for k, v in selected.items()},
            'label_counts': {k: dict(Counter(r['label'] for r in v)) for k, v in selected.items()},
            'sampling': {'train_pairs': args.train_pairs, 'train_per_person': args.train_per_person,
                         'eval_pairs': args.eval_pairs, 'eval_max_person_pairs': args.eval_max_person_pairs,
                         'eval_person_graphs_complete': True},
            'masking': 'all Unicode decimal digits, decimals/dates/ages and Roman centuries -> <mask>',
            'year_usage': 'labels and evaluation only; not included in model input',
            'same_year_policy': 'excluded', 'duplicate_policy': 'collapse identical (person, year, masked text)',
            'identical_masked_text_cross_year_policy': 'excluded'}
    for split, rows in selected.items():
        with (args.out/f'{split}.jsonl').open('x', encoding='utf-8') as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    (args.out/'data_info.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(info, ensure_ascii=False))


if __name__ == '__main__':
    main()
