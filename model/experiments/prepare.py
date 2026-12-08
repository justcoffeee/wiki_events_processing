"""Character-disjoint, immutable dataset; no model ever receives gold years."""
import csv
import itertools
import random
import re
from collections import Counter, defaultdict
from common import digest, mask_time, new_run, write_json, write_rows


def prepare(args):
    if not 0 < args.val_ratio < 1 or not 0 < args.test_ratio < 1 or args.val_ratio + args.test_ratio >= 1:
        raise ValueError('Invalid split ratios')
    if args.max_events < 2:
        raise ValueError('max-events must be >= 2')
    out = new_run(args.out)
    rng = random.Random(args.seed)
    counts = Counter()
    by_person = defaultdict(list)
    owners = defaultdict(set)
    with open(args.data, encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        required = {'Nhân vật', 'Năm', 'Sự kiện'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f'Missing required columns: {required}')
        for line, row in enumerate(reader, 2):
            counts['source_rows'] += 1
            person = (row['Nhân vật'] or '').strip()
            text = (row['Sự kiện'] or '').strip()
            year = (row['Năm'] or '').strip()
            if not person or not text or not re.fullmatch(r'-?\d+(?:\.0+)?', year):
                counts['missing_or_invalid_rows'] += 1
                continue
            text = mask_time(text)
            if args.max_event_chars and len(text) > args.max_event_chars:
                counts['texts_clipped_to_shared_char_limit'] += 1
                text = text[:args.max_event_chars].rsplit(' ', 1)[0].strip()
            if not re.search(r'[^\W\d_]', text.replace('<mask>', ''), re.UNICODE):
                counts['empty_after_mask'] += 1
                continue
            by_person[person].append((int(float(year)), text, line))
            owners[text.casefold()].add(person)
    eligible = {}
    for person in sorted(by_person):
        seen_text = set()
        years = defaultdict(list)
        for year, text, line in by_person[person]:
            key = text.casefold()
            # Remove shared text across characters, even before split, to prevent
            # identical sentences becoming memorization shortcuts across splits.
            if len(owners[key]) > 1:
                counts['cross_person_duplicate_rows'] += 1
                continue
            if key in seen_text:
                counts['within_person_duplicate_or_conflicting_rows'] += 1
                continue
            seen_text.add(key)
            years[year].append((year, text, line))
        # Select one event per tied year with seeded RNG. Gold order is strict;
        # no artificial target order is introduced within a same-year group.
        events = []
        for year in sorted(years):
            group = years[year]
            counts['same_year_rows_removed'] += len(group) - 1
            events.append(rng.choice(group))
        if len(events) < 2:
            counts['persons_with_fewer_than_two_years'] += 1
            continue
        if len(events) > args.max_events:
            counts['events_removed_by_cap'] += len(events) - args.max_events
            events = rng.sample(events, args.max_events)
        rng.shuffle(events)  # gold rank must never be encoded in event IDs/order
        eligible[person] = events
    persons = sorted(eligible)
    rng.shuffle(persons)
    if args.max_persons:
        persons = persons[:args.max_persons]
    if len(persons) < 3:
        raise ValueError('Need at least 3 eligible persons')
    nv = max(1, int(len(persons) * args.val_ratio))
    nt = max(1, int(len(persons) * args.test_ratio))
    splits = dict(validation=persons[:nv], test=persons[nv:nv+nt], train=persons[nv+nt:])
    if not splits['train']:
        raise ValueError('Empty train split')
    artifacts = {}
    split_counts = {}
    for split, people in splits.items():
        timelines, pairs = [], []
        for person in people:
            # Names/years appear only in private evaluation metadata, never prompts.
            events = [{'event_id': f'e{i}', 'text': t, 'year': y, 'source_line': line}
                      for i, (y, t, line) in enumerate(eligible[person])]
            timelines.append(dict(person=person, events=events))
            for i, j in itertools.combinations(range(len(events)), 2):
                if rng.random() < .5:
                    i, j = j, i
                a, b = events[i], events[j]
                pairs.append(dict(pair_id=f'{split}:{len(pairs)}', person=person,
                                  a_id=a['event_id'], b_id=b['event_id'],
                                  text1=a['text'], text2=b['text'],
                                  label=int(a['year'] < b['year'])))
        rng.shuffle(pairs)
        write_rows(out / f'{split}_pairs.jsonl', pairs)
        write_rows(out / f'{split}_timelines.jsonl', timelines)
        # Adapter format used verbatim by original PhoBERT train function.
        with (out / f'{split}_pairs.csv').open('x', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['text1', 'text2', 'label'])
            writer.writeheader()
            writer.writerows({k: p[k] for k in writer.fieldnames} for p in pairs)
        split_counts[split] = dict(persons=len(people), pairs=len(pairs), events=sum(len(t['events']) for t in timelines))
    write_json(out / 'split_persons.json', splits)
    for p in out.iterdir():
        artifacts[p.name] = digest(p)
    write_json(out / 'manifest.json', dict(schema_version=1, seed=args.seed,
               source=str(args.data.resolve()), source_sha256=digest(args.data),
               masking='all_unicode_digits_and_roman_centuries_v1',
               policy='cross-person masked text removed; first duplicate text kept; random one per year; complete pairs per capped timeline',
               max_events=args.max_events, max_persons=args.max_persons,
               max_event_chars=args.max_event_chars,
               val_ratio=args.val_ratio, test_ratio=args.test_ratio,
               cleaning_counts=dict(counts), splits=split_counts, artifacts=artifacts))
    print(split_counts)
    print(out)
