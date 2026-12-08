"""Read-only ranking audit of saved event-order predictions.

Outputs are new files under this directory. Source runs are never modified.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sqlite3
from collections import defaultdict
from pathlib import Path

from scipy.stats import kendalltau, spearmanr


ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
BASE = ROOT / "model/evaluations/lstm_qwen_train_test_20261105_01"
QFT = ROOT / "model/qwen/fine_tune/runs/sft_lora_4epochs_20261024_01"
LFT = ROOT / "model/Llama/fine_tune_4epoch/runs/run_20261030_01"
VALID = {"A_BEFORE_B", "B_BEFORE_A"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def ro(path):
    return sqlite3.connect(f"file:{Path(path).resolve().as_posix()}?mode=ro", uri=True)


def event_hash(*values):
    return int.from_bytes(hashlib.sha256(":".join(map(str, values)).encode()).digest()[:8], "big")


def score_person(events, pairs, tie_rank):
    """events: (id, year); pairs: (a,b,predicted,kind)."""
    if not pairs or len(events) < 2:
        return None, "no_pairs", 0, 0
    wins = {event_id: 0 for event_id, _ in events}
    bad = missing = 0
    for a, b, predicted, kind in pairs:
        if predicted not in VALID:
            bad += 1
            missing += kind == "missing"
            continue
        wins[a if predicted == "A_BEFORE_B" else b] += 1
    if bad:
        return None, "incomplete", bad, missing
    ordered = sorted(events, key=lambda e: (-wins[e[0]], tie_rank[e[0]]))
    predicted_ranks = {event_id: i for i, (event_id, _) in enumerate(ordered)}
    years = [year for _, year in events]
    ranks = [predicted_ranks[event_id] for event_id, _ in events]
    tau = float(kendalltau(years, ranks).statistic)
    rho = float(spearmanr(years, ranks).statistic)
    if not (math.isfinite(tau) and math.isfinite(rho)):
        return None, "undefined_correlation", 0, 0
    predicted_years = [year for _, year in ordered]
    exact = int(predicted_years == sorted(predicted_years))
    return dict(tau_b=tau, rho=rho, exact=exact, events=len(events), pairs=len(pairs)), None, 0, 0


def aggregate(person_rows, expected_pairs, observed_pairs, invalid_pairs, missing_pairs):
    usable = [r["score"] for r in person_rows if r["score"]]
    out = dict(expected_persons=len(person_rows), evaluated_persons=len(usable),
               excluded_persons=len(person_rows)-len(usable),
               excluded_incomplete_persons=sum(r["reason"] == "incomplete" for r in person_rows),
               excluded_no_pair_persons=sum(r["reason"] == "no_pairs" for r in person_rows),
               expected_pairs=expected_pairs, observed_pairs=observed_pairs,
               invalid_or_uncertain_pairs=invalid_pairs, missing_pairs=missing_pairs,
               excluded_ranking_pairs=sum(r["expected_pairs"] for r in person_rows if not r["score"]),
               evaluated_ranking_pairs=sum(r["expected_pairs"] for r in person_rows if r["score"]),
               pair_coverage=observed_pairs/expected_pairs if expected_pairs else None,
               person_coverage=len(usable)/len(person_rows) if person_rows else None,
               kendall_tau_b_mean=sum(r["tau_b"] for r in usable)/len(usable) if usable else None,
               spearman_rho_mean=sum(r["rho"] for r in usable)/len(usable) if usable else None,
               exact_match_count=sum(r["exact"] for r in usable),
               exact_match_persons=len(usable),
               exact_match=sum(r["exact"] for r in usable)/len(usable) if usable else None)
    return out


def save(name, rows, expected_pairs, observed_pairs, invalid_pairs, missing_pairs, sources, note):
    metrics = aggregate(rows, expected_pairs, observed_pairs, invalid_pairs, missing_pairs)
    metrics.update(sources=sources, note=note)
    (OUT/f"{name}.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    with (OUT/f"{name}_persons.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False)+"\n")
    print(name, metrics["evaluated_persons"], metrics["expected_persons"], metrics["kendall_tau_b_mean"], metrics["spearman_rho_mean"], flush=True)


def full_db(name, run):
    dbpath = run/"predictions.sqlite3"
    db = ro(dbpath)
    rows = []
    observed = invalid = missing = expected = 0
    for pid, person, tie_json in db.execute("SELECT person_id,name,tie_order FROM persons ORDER BY person_id"):
        ev = db.execute("SELECT event_id,year FROM events WHERE person_id=? ORDER BY event_id", (pid,)).fetchall()
        pairs = []
        for a,b,rid,pred in db.execute("SELECT p.event_a,p.event_b,r.pair_id,r.predicted FROM pairs p LEFT JOIN predictions r ON r.pair_id=p.pair_id WHERE p.person_id=?", (pid,)):
            kind = "missing" if rid is None else "invalid" if pred not in VALID else "valid"
            pairs.append((a,b,pred,kind))
            expected += 1
            observed += rid is not None
            missing += kind == "missing"
            invalid += kind == "invalid"
        tie = {eid:i for i,eid in enumerate(json.loads(tie_json))}
        score, reason, _, _ = score_person(ev,pairs,tie)
        rows.append(dict(person_id=pid, person=person, expected_pairs=len(pairs), score=score, reason=reason))
    db.close()
    save(name,rows,expected,observed,invalid,missing,
         {"predictions":str(dbpath.relative_to(ROOT)),"metrics":str((run/"metrics.json").relative_to(ROOT))},
         "All-source inference; same-year pairs excluded by source pipeline; hard pair wins and saved seeded tie order. Invalid/UNCERTAIN pairs exclude the whole person.")


def qft_split(name, split, pred_path):
    db = ro(QFT/"data/dataset.sqlite3")
    predictions = {}
    with Path(pred_path).open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            label = row["predicted"]
            if label in ("1","0"):
                label = "A_BEFORE_B" if label == "1" else "B_BEFORE_A"
            predictions[int(row["pair_id"])] = label
    rows=[]; expected=observed=invalid=missing=0
    for pid, person, tie_json in db.execute("SELECT person_id,name,tie_order FROM persons WHERE split=? ORDER BY person_id",(split,)):
        ev=db.execute("SELECT event_id,year FROM events WHERE person_id=? ORDER BY event_id",(pid,)).fetchall()
        pairs=[]
        for pair_id,a,b in db.execute("SELECT pair_id,event_a,event_b FROM pairs WHERE person_id=?",(pid,)):
            pred=predictions.get(pair_id)
            kind="missing" if pred is None else "invalid" if pred not in VALID else "valid"
            pairs.append((a,b,pred,kind)); expected+=1; observed+=pred is not None
            invalid+=kind=="invalid";missing+=kind=="missing"
        tie={source_row:i for i,source_row in enumerate(json.loads(tie_json))}
        eid_to_row=dict(db.execute("SELECT event_id,source_row FROM events WHERE person_id=?",(pid,)))
        score,reason,_,_=score_person(ev,pairs,{eid:tie[row] for eid,row in eid_to_row.items()})
        rows.append(dict(person_id=pid,person=person,expected_pairs=len(pairs),score=score,reason=reason))
    db.close()
    assert len(predictions)==observed,(name,len(predictions),observed)
    save(name,rows,expected,observed,invalid,missing,
         {"predictions":str(Path(pred_path).relative_to(ROOT)),"split_manifest":str((QFT/"data/manifest.json").relative_to(ROOT))},
         "Qwen fine-tune person-disjoint split; hard pair wins and saved seeded tie order; same-year pairs excluded by source pipeline.")


def llama_ft(name, split, epoch):
    source=LFT/"data"/f"{split}.jsonl"
    predfile=LFT/f"{split}_predictions_epoch_{epoch}.jsonl"
    people=defaultdict(lambda:{"events":{},"pairs":[]})
    expected=observed=invalid=missing=0
    with source.open(encoding="utf-8") as fs, predfile.open(encoding="utf-8") as fp:
        for source_line,pred_line in zip(fs,fp,strict=True):
            s=json.loads(source_line); p=json.loads(pred_line)
            assert (s["person"],s["source_row_a"],s["source_row_b"],s["label"]) == (p["person"],p["source_row_a"],p["source_row_b"],p["gold"])
            d=people[s["person"]]
            a,b=s["source_row_a"],s["source_row_b"]
            d["events"][a]=s["year_a"];d["events"][b]=s["year_b"]
            pred=p["predicted"];kind="invalid" if pred not in VALID else "valid"
            d["pairs"].append((a,b,pred,kind));expected+=1;observed+=1;invalid+=kind=="invalid"
    rows=[]
    for person,d in people.items():
        ev=list(d["events"].items())
        tie={eid:event_hash(42,person,eid,"tie") for eid,_ in ev}
        score,reason,_,_=score_person(ev,d["pairs"],tie)
        rows.append(dict(person=person,expected_pairs=len(d["pairs"]),score=score,reason=reason))
    save(name,rows,expected,observed,invalid,missing,
         {"predictions":str(predfile.relative_to(ROOT)),"metrics":str((LFT/f"{split}_epoch_{epoch}_metrics.json" if False else LFT/f"{'test_epoch' if split=='test' else 'epoch'}_{epoch}_metrics.json").relative_to(ROOT)),"split":str((LFT/"data/person_split.json").relative_to(ROOT))},
         "Llama fine-tune selected complete person graphs; hard pair wins and source event-hash tie order; 512/509 sampled pairs, not same coverage as full-source runs.")


def phobert_report(epoch):
    path=ROOT/"model/phobert"/f"result_epoch_{epoch}.csv"
    rows=[]
    with path.open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            true=[int(x.strip()) for x in row["Nam_dung"].split("|")]
            pred=[int(x.strip()) for x in row["Nam_du_doan"].split("|")]
            assert len(true)==len(pred)==int(row["N_events"])
            # The exported year lists are already in gold and predicted order.
            # Matched event IDs are unavailable; using gold years in predicted positions
            # is sufficient for rank correlations with tied years.
            ranks=list(range(len(pred)))
            tau=float(kendalltau(pred,ranks).statistic)
            rho=float(spearmanr(pred,ranks).statistic)
            score=dict(tau_b=tau,rho=rho,exact=int(pred==true),events=len(pred),pairs=len(pred)*(len(pred)-1)) if math.isfinite(tau) and math.isfinite(rho) else None
            rows.append(dict(person=row["Nhân vật"],expected_pairs=len(pred)*(len(pred)-1),score=score,reason=None if score else "undefined_correlation"))
    # _order() evaluates both pair directions for each person; the raw pair outputs
    # were not exported. Keep this distinct from the 20k validation pair metrics.
    pairs=sum(r["expected_pairs"] for r in rows)
    save(f"phobert_epoch_{epoch}_report100",rows,pairs,pairs,0,0,
         {"rankings":str(path.relative_to(ROOT)),"pipeline":"model/phobert/order_events.py"},
         "100 sampled validation persons. Complete directional pair graph was run by _order(), but individual pair predictions were not saved. Ranking output alone supports tau/rho/exact; it is a different cohort from 20k validation pair metrics.")


def lstm_all(epoch):
    run=ROOT/"model/LSTM/runs/all_data_4epochs_01"
    predfile=OUT/"lstm_all"/f"epoch_{epoch}_predictions.csv"
    events=defaultdict(list)
    with (run/"events.jsonl").open(encoding="utf-8") as f:
        for line in f:
            e=json.loads(line); events[e["person"]].append((int(e["source_line"]),int(e["year"])))
    db=ro(ROOT/"model/qwen/zero_shot/runs/all_data_20261022_01/predictions.sqlite3")
    ties={name:json.loads(tie) for name,tie in db.execute("SELECT name,tie_order FROM persons")}
    source_by_id={name:dict(db.execute("SELECT event_id,source_row FROM events WHERE person_id=?",(pid,)))
                  for pid,name in db.execute("SELECT person_id,name FROM persons")}
    db.close()
    pairs=defaultdict(list)
    with predfile.open(encoding="utf-8",newline="") as f:
        for row in csv.DictReader(f):
            name=row["person"];a=int(row["event_a_source_row"]);b=int(row["event_b_source_row"])
            assert row["predicted"] in VALID
            pairs[name].append((a,b,row["predicted"],"valid"))
    rows=[];expected=0
    for name,ev in events.items():
        tie={source_by_id[name][eid]:i for i,eid in enumerate(ties[name])}
        pp=pairs.get(name,[]); expected+=len(pp)
        score,reason,_,_=score_person(ev,pp,tie)
        rows.append(dict(person=name,expected_pairs=len(pp),score=score,reason=reason))
    save(f"lstm_all_epoch_{epoch}_train",rows,expected,expected,0,0,
         {"predictions":str(predfile.relative_to(ROOT)),"checkpoint":str((run/f"checkpoint_epoch_{epoch:02d}.pt").relative_to(ROOT)),"metrics":str((run/f"epoch_{epoch:02d}_metrics.json").relative_to(ROOT))},
         "All-source training data only; one orientation per unordered pair recovered by inference; same Qwen all-source seeded tie order on matching events.")


def smoke(name, prediction_path):
    data=ROOT/'model/experiments/runs/smoke_dataset'
    timelines={}
    with (data/'test_timelines.jsonl').open(encoding='utf-8') as f:
        for line in f:
            row=json.loads(line);timelines[row['person']]=[(e['event_id'],e['year']) for e in row['events']]
    pairs=defaultdict(list); pred={}
    with Path(prediction_path).open(encoding='utf-8') as f:
        for line in f:
            p=json.loads(line);pred[p['pair_id']]=p['label']
    invalid=missing=expected=observed=0
    with (data/'test_pairs.jsonl').open(encoding='utf-8') as f:
        for line in f:
            p=json.loads(line);label=pred.get(p['pair_id'])
            kind='missing' if label is None else 'invalid' if label not in VALID else 'valid'
            pairs[p['person']].append((p['a_id'],p['b_id'],label,kind))
            expected+=1;observed+=label is not None;invalid+=kind=='invalid';missing+=kind=='missing'
    rows=[]
    for name_person,ev in timelines.items():
        tie={eid:i for i,eid in enumerate(sorted(eid for eid,_ in ev))}
        pp=pairs[name_person];score,reason,_,_=score_person(ev,pp,tie)
        rows.append(dict(person=name_person,expected_pairs=len(pp),score=score,reason=reason))
    save(name,rows,expected,observed,invalid,missing,
         {'predictions':str(Path(prediction_path).relative_to(ROOT)),'dataset':str((data/'manifest.json').relative_to(ROOT))},
         'Smoke test only: 12 persons, 157 pairs. Hard pair wins, event-id tie break; invalid/UNCERTAIN excludes entire person.')


def main():
    OUT.mkdir(exist_ok=True)
    full_runs={
        "qwen_zero_all":ROOT/"model/qwen/zero_shot/runs/all_data_20261022_01",
        "qwen_few_all":ROOT/"model/qwen/few_shot/runs/all_data_3shot_20261023_01",
        "qwen_cot_all":ROOT/"model/qwen/CoT/runs/all_data_20261023_01",
        "llama_zero_all":ROOT/"model/Llama/zero_shot/runs/all_data_20261026_01",
        "llama_few_all":ROOT/"model/Llama/few_shot/runs/all_data_20261028_01",
        "llama_cot_all":ROOT/"model/Llama/CoT_zero_shot/runs/all_data_20261029_04",
    }
    for name,run in full_runs.items(): full_db(name,run)
    for variant in ("zero_shot","few_shot","cot"):
        for split in ("train","validation","test"):
            qft_split(f"qwen_{variant}_{split}",split,BASE/variant/f"{split}_predictions.csv")
    qft_split("qwen_ft_epoch_1_train","train",BASE/"qwen_fine_tune/train_predictions.csv")
    for split in ("validation","test"):
        qft_split(f"qwen_ft_epoch_1_{split}",split,QFT/"evaluation"/split/"predictions.csv")
    for split in ("train","test"):
        qft_split(f"lstm_holdout_epoch_4_{split}",split,BASE/"lstm"/f"{split}_predictions.csv")
    for split in ("validation","test"):
        for epoch in range(1,5): llama_ft(f"llama_ft_epoch_{epoch}_{split}",split,epoch)
    for epoch in range(1,5): phobert_report(epoch)


if __name__=="__main__" and len(__import__('sys').argv)>1:
    if __import__('sys').argv[1]=='lstm_all':
        for ep in range(1,5):lstm_all(ep)
        raise SystemExit
    if __import__('sys').argv[1]=='lstm_holdout':
        for ep in range(1,5):
            for split in ('train','validation','test'):
                qft_split(f'lstm_holdout_epoch_{ep}_{split}',split,OUT/'lstm_holdout'/f'epoch_{ep}_{split}_predictions.csv')
        raise SystemExit
    if __import__('sys').argv[1]=='smoke':
        smoke('smoke_lstm',ROOT/'model/experiments/runs/smoke_bilstm_predict_final/predictions.jsonl')
        smoke('smoke_phobert',ROOT/'model/phobert/runs/smoke_phobert_reference_v2/predictions.jsonl')
        smoke('smoke_qwen',ROOT/'model/qwen/runs/qwen05b_zero_shot_smoke_02/predictions.jsonl')
        raise SystemExit


if __name__=="__main__": main()
