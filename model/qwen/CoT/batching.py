"""Exact input-token length scheduling; no gold labels and no input modifications."""
import json
import time
from pathlib import Path
from storage import write_json,read_json


def build_token_buckets(db,out,decoder,fingerprint):
    config=dict(fingerprint=fingerprint,schedule='all pairs, exact prompt-token length buckets; no padding within a batch',
                labels_used=False,years_used=False)
    manifest=out/'token_buckets_config.json'
    if manifest.exists():
        if read_json(manifest)!=config:raise ValueError('Token schedule fingerprint changed; use a new run')
    else:write_json(manifest,config)
    db.execute('CREATE TABLE IF NOT EXISTS token_schedule(pair_id INTEGER PRIMARY KEY REFERENCES pairs,token_length INTEGER NOT NULL)')
    db.execute('CREATE INDEX IF NOT EXISTS token_schedule_by_length ON token_schedule(token_length,pair_id)')
    db.commit()
    query=db.execute('''SELECT p.pair_id,a.text,b.text FROM pairs p
                        JOIN events a ON a.event_id=p.event_a JOIN events b ON b.event_id=p.event_b
                        LEFT JOIN token_schedule s USING(pair_id) WHERE s.pair_id IS NULL ORDER BY p.pair_id''')
    count=db.execute('SELECT COUNT(*) FROM token_schedule').fetchone()[0]
    started=time.monotonic();last=started
    print(f'Preparing token schedule: {count} stored lengths; event text only, no gold',flush=True)
    while True:
        rows=query.fetchmany(2048)
        if not rows:break
        tokens=decoder.token_rows([(r[1],r[2]) for r in rows])
        db.executemany('INSERT INTO token_schedule VALUES(?,?)',[(r[0],len(t)) for r,t in zip(rows,tokens)])
        db.commit();count+=len(rows)
        if time.monotonic()-last>=20:
            print(f'Token schedule: {count} prompt lengths prepared; elapsed={time.monotonic()-started:.1f}s',flush=True)
            last=time.monotonic()
    expected=db.execute('SELECT COUNT(*) FROM pairs').fetchone()[0]
    if count!=expected:raise ValueError('Token schedule incomplete')
    path=out/'token_buckets.json'
    if not path.exists():write_json(path,dict(**config,n_pairs=count,prepared_seconds=time.monotonic()-started,
                  token_length_counts={str(r[0]):r[1] for r in db.execute('SELECT token_length,COUNT(*) FROM token_schedule GROUP BY token_length')}))
    print(f'Token schedule ready: all {count} pairs',flush=True)


def pending_bucket(db,cursor,batch_size):
    first=db.execute('''SELECT s.token_length FROM token_schedule s LEFT JOIN predictions r USING(pair_id)
                       WHERE (s.token_length,s.pair_id)>=(?,?) AND r.pair_id IS NULL
                       ORDER BY s.token_length,s.pair_id LIMIT 1''',cursor).fetchone()
    if first is None:return []
    return db.execute('''SELECT p.pair_id,p.person_id,p.event_a,p.event_b,s.token_length AS length_hint,
                        a.text AS text_a,b.text AS text_b FROM token_schedule s JOIN pairs p USING(pair_id)
                        JOIN events a ON a.event_id=p.event_a JOIN events b ON b.event_id=p.event_b
                        LEFT JOIN predictions r USING(pair_id)
                        WHERE s.token_length=? AND (s.token_length,s.pair_id)>=(?,?) AND r.pair_id IS NULL
                        ORDER BY s.token_length,s.pair_id LIMIT ?''',(first[0],*cursor,batch_size)).fetchall()
