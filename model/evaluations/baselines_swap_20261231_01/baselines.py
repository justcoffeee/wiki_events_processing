"""Simple baselines on the shared person-level split: random, keyword rule, TF-IDF + logistic regression.

Everything is fitted on the train split; the regularisation strength is chosen on validation.
"""
import csv
import json
import re
import sqlite3
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DB = ROOT / 'model/qwen/fine_tune/runs/sft_lora_4epochs_20261024_01/data/dataset.sqlite3'
LABELS = np.array(['B_BEFORE_A', 'A_BEFORE_B'])
EARLY = re.compile(r'\b(sinh ra|chào đời|sinh năm|sinh ngày|tuổi thơ|thời thơ ấu|theo học|nhập học|tốt nghiệp|'
                   r'trung học|đại học|bắt đầu|lần đầu|đầu tiên|ra mắt|gia nhập|đầu tay)\b', re.I)
LATE = re.compile(r'\b(qua đời|mất|từ trần|tử trận|an táng|nghỉ hưu|giải nghệ|từ chức|truy tặng|cuối cùng|'
                  r'tưởng niệm|di sản|bị xử tử|kỷ niệm)\b', re.I)


def load():
    with sqlite3.connect(f'file:{DB.as_posix()}?mode=ro', uri=True) as db:
        events = db.execute('SELECT e.event_id,e.text,p.split FROM events e JOIN persons p USING(person_id) '
                            'ORDER BY e.event_id').fetchall()
        row_of = {e[0]: i for i, e in enumerate(events)}
        pairs = {}
        for split in ('train', 'validation', 'test'):
            rows = db.execute('SELECT pair_id,person_id,event_a,event_b,label FROM pairs WHERE split=? '
                              'ORDER BY pair_id', (split,)).fetchall()
            pairs[split] = np.array([(p, q, row_of[a], row_of[b], y) for p, q, a, b, y in rows])
    return events, pairs


def save(name, pairs, predicted):
    with (HERE / f'{name}_test_predictions.csv').open('w', encoding='utf-8', newline='') as f:
        out = csv.writer(f)
        out.writerow(['pair_id', 'person_id', 'predicted', 'gold'])
        out.writerows(zip(pairs[:, 0], pairs[:, 1], LABELS[predicted.astype(int)], LABELS[pairs[:, 4]]))


def main():
    start = time.time()
    events, pairs = load()
    texts = [e[1] for e in events]
    test = pairs['test']
    rng = np.random.default_rng(42)
    guess = rng.random(len(test)) < .5
    save('random', test, guess)
    lateness = np.array([len(LATE.findall(t)) - len(EARLY.findall(t)) for t in texts])
    a, b = lateness[test[:, 2]], lateness[test[:, 3]]
    save('keyword', test, np.where(a == b, guess, a < b))  # no signal: same coin flip as random
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, dtype=np.float32,
                                 token_pattern=r'<mask>|\w+')
    vectorizer.fit(t for t, e in zip(texts, events) if e[2] == 'train')
    x = vectorizer.transform(texts)
    print('features', x.shape, f'{time.time() - start:.0f}s', flush=True)
    # Difference of the two events, no intercept: swapping A and B exactly flips the prediction.
    def diff(split):
        return x[pairs[split][:, 2]] - x[pairs[split][:, 3]]
    train, validation = diff('train'), diff('validation')
    def fit(c):
        model = LogisticRegression(C=c, fit_intercept=False, max_iter=300).fit(train, pairs['train'][:, 4])
        return c, model.coef_[0], int(model.n_iter_[0]), float(((validation @ model.coef_[0] > 0) == pairs['validation'][:, 4]).mean())
    fits = Parallel(n_jobs=3, prefer='threads')(delayed(fit)(c) for c in (.03, .1, .3, 1, 3))
    best = max(fits, key=lambda r: r[3])
    save('tfidf', test, diff('test') @ best[1] > 0)
    names = vectorizer.get_feature_names_out()
    order = np.argsort(best[1])
    info = dict(keyword=dict(early=EARLY.pattern, late=LATE.pattern, test_pairs_with_signal=float((a != b).mean()),
                             note='Keywords were written by hand once, before any test score was computed, and not tuned.'),
                tfidf=dict(features=len(names), train_pairs=len(pairs['train']), chosen_C=best[0],
                           validation_accuracy={str(c): v for c, _, _, v in fits},
                           iterations={str(c): n for c, _, n, _ in fits},
                           strongest_later=[names[i] for i in order[:20]],
                           strongest_earlier=[names[i] for i in order[::-1][:20]]))
    (HERE / 'baselines_info.json').write_text(json.dumps(info, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(info['tfidf'], ensure_ascii=False), f'{time.time() - start:.0f}s')


if __name__ == '__main__':
    main()
