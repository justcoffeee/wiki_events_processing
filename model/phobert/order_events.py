# -*- coding: utf-8 -*-
"""Sắp xếp sự kiện khi bị che dữ kiện thời gian (pairwise ordering).

Bài toán: cho các câu sự kiện của 1 người (KHÔNG năm), xếp đúng thứ tự thời gian.
Cách làm: classifier pairwise PhoBERT — cặp (câu A, câu B) -> P(A trước B),
rồi xếp hạng bằng điểm thắng (win-count) trên ma trận cặp.

Chống gian lận: mọi số năm trong câu đều che thành <mask> (kể cả '2000-2001',
'trang 1000'...), model buộc học ngữ nghĩa/dấu vết thời gian (chức vụ, tuổi,
'đầu tiên', 'sau đó'...). Chia train/val THEO NGƯỜI để không rò timeline.

Quy trình:
  py order_events.py prepare [--max-pairs 200000]   # từ ../../data process/data_ai.csv
  py order_events.py train [--epochs 2]             # -> ./order_model
  py order_events.py eval                            # pairwise acc + Kendall tau
  py order_events.py sort --input events.csv         # xếp câu không năm

Cần: torch (cuda), transformers, datasets, scikit-learn, scipy (đã cài đủ).
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA_FILE = HERE.parent.parent / "data process" / "data_ai.csv"
PAIRS_TRAIN = HERE / "pairs_train.csv"
PAIRS_VAL = HERE / "pairs_val.csv"
VAL_PERSONS = HERE / "val_persons.txt"
MODEL_DIR = HERE / "order_model"

BASE_MODEL = "vinai/phobert-base"
MAX_LEN = 256
# Che mọi số 3-4 chữ số: năm, khoảng năm, số trang... đều lộ thứ tự.
RE_NUM = re.compile(r"\b\d{3,4}\b")
MASK = "<mask>"  # token mask chuẩn của PhoBERT/RoBERTa


def mask_time(text):
    return RE_NUM.sub(MASK, str(text))


# =========================
# prepare
# =========================
def cmd_prepare(max_pairs=200000, per_person=40, val_ratio=0.2, seed=42):
    import numpy as np
    rng = np.random.RandomState(seed)
    df = pd.read_csv(DATA_FILE, encoding="utf-8-sig")
    df = df[["Nhân vật", "Năm", "Sự kiện"]].dropna()
    persons = sorted(df["Nhân vật"].unique())
    rng.shuffle(persons)
    n_val = max(1, int(len(persons) * val_ratio))
    val_set = set(persons[:n_val])

    def pairs_of(g):
        ev = [(int(r["Năm"]), mask_time(r["Sự kiện"])) for _, r in g.iterrows()]
        ev = [(y, s) for y, s in ev if s.strip()]
        out, seen = [], set()
        idx = [(i, j) for i in range(len(ev)) for j in range(i + 1, len(ev))
               if ev[i][0] != ev[j][0]]
        rng.shuffle(idx)
        for i, j in idx[:per_person]:
            (y1, s1), (y2, s2) = ev[i], ev[j]
            if (s1, s2) in seen or (s2, s1) in seen:
                continue
            seen.add((s1, s2))
            if rng.rand() < 0.5:
                out.append((s1, s2, 1 if y1 < y2 else 0))
            else:
                out.append((s2, s1, 1 if y2 < y1 else 0))
        return out

    tr_rows, va_rows, va_persons = [], [], []
    for p, g in df.groupby("Nhân vật", sort=False):
        prs = pairs_of(g)
        if not prs:
            continue
        (va_rows if p in val_set else tr_rows).extend(prs)
        if p in val_set:
            va_persons.append(p)
    # Cân tổng về max_pairs (giữ tỉ lệ), val tối đa 20k cặp cho eval nhanh
    tr_rows = tr_rows[:max_pairs]
    va_rows = va_rows[:20000]
    pd.DataFrame(tr_rows, columns=["text1", "text2", "label"]).to_csv(
        PAIRS_TRAIN, index=False, encoding="utf-8-sig")
    pd.DataFrame(va_rows, columns=["text1", "text2", "label"]).to_csv(
        PAIRS_VAL, index=False, encoding="utf-8-sig")
    VAL_PERSONS.write_text("\n".join(va_persons), encoding="utf-8")
    print(f"train {len(tr_rows)} cap / val {len(va_rows)} cap / val persons {len(va_persons)}")


# =========================
# train
# =========================
def cmd_train(epochs=2, batch=32, lr=2e-5, resume=None):
    import torch
    from sklearn.metrics import accuracy_score, f1_score
    from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                              TrainingArguments, Trainer)
    import datasets as _ds
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=False)

    def _tok(b):
        return tok(b["text1"], b["text2"], truncation=True,
                   padding="max_length", max_length=MAX_LEN)

    dtr = _ds.Dataset.from_pandas(pd.read_csv(PAIRS_TRAIN, encoding="utf-8-sig"))
    dva = _ds.Dataset.from_pandas(pd.read_csv(PAIRS_VAL, encoding="utf-8-sig"))
    dtr = dtr.map(_tok, batched=True)
    dva = dva.map(_tok, batched=True)
    model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=2)
    model.config.problem_type = "single_label_classification"
    args = TrainingArguments(
        output_dir=str(MODEL_DIR), num_train_epochs=epochs,
        per_device_train_batch_size=batch, per_device_eval_batch_size=batch,
        learning_rate=lr, fp16=torch.cuda.is_available(),
        eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
        metric_for_best_model="f1", logging_steps=100, save_total_limit=4, seed=42,
    )

    def _metric(p):
        y, q = p.label_ids, p.predictions.argmax(-1)
        return {"accuracy": accuracy_score(y, q), "f1": f1_score(y, q)}

    Trainer(model=model, args=args, train_dataset=dtr, eval_dataset=dva,
            compute_metrics=_metric).train(resume_from_checkpoint=resume)
    model.save_pretrained(str(MODEL_DIR))
    tok.save_pretrained(str(MODEL_DIR))
    print(f"Xong -> {MODEL_DIR}")


def _load_tok(path):
    try:
        from transformers import PhobertTokenizer
        return PhobertTokenizer.from_pretrained(path)
    except Exception:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(path, use_fast=False)


def _load(model_dir=None):
    import torch
    from transformers import AutoModelForSequenceClassification
    model_dir = str(model_dir or MODEL_DIR)
    tok = _load_tok(str(MODEL_DIR))  # tokenizer giống nhau mọi checkpoint
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev).eval()
    if dev == "cuda":
        model.half()
    return tok, model, dev


def _pair_prob(tok, model, dev, a, b, batch=64):
    import torch
    probs = []
    with torch.no_grad():
        for i in range(0, len(a), batch):
            enc = tok(a[i:i + batch], b[i:i + batch], truncation=True, padding=True,
                      max_length=MAX_LEN, return_tensors="pt")
            enc = {k: v.to(dev) for k, v in enc.items()}
            probs.extend(torch.softmax(model(**enc).logits.float(), -1)[:, 1].tolist())
    return probs


def _order(texts, tok, model, dev):
    """Xếp hạng bằng điểm thắng pairwise. Trả về index theo thứ tự thời gian."""
    import numpy as np
    n = len(texts)
    if n <= 1:
        return list(range(n))
    A, B = [], []
    for i in range(n):
        for j in range(n):
            if i != j:
                A.append(texts[i])
                B.append(texts[j])
    p = _pair_prob(tok, model, dev, A, B)
    wins = np.zeros(n)
    k = 0
    for i in range(n):
        for j in range(n):
            if i != j:
                if p[k] > 0.5:
                    wins[i] += 1
                k += 1
    return sorted(range(n), key=lambda i, _w=wins: (-_w[i], i))


# =========================
# eval
# =========================
def cmd_eval(model_dir=None):
    import numpy as np
    from scipy.stats import kendalltau
    from sklearn.metrics import accuracy_score
    va = pd.read_csv(PAIRS_VAL, encoding="utf-8-sig")
    tok, model, dev = _load(model_dir)
    p = _pair_prob(tok, model, dev, va["text1"].astype(str).tolist(),
                   va["text2"].astype(str).tolist())
    pred = [1 if x > 0.5 else 0 for x in p]
    print(f"pairwise acc: {accuracy_score(va['label'], pred):.4f} ({len(va)} cap)")
    # Kendall tau theo từng người val (cần >=3 mốc năm khác nhau)
    df = pd.read_csv(DATA_FILE, encoding="utf-8-sig")
    vset = set(x for x in VAL_PERSONS.read_text(encoding="utf-8").splitlines() if x.strip())
    taus, exact, n = [], 0, 0
    for person, g in df[df["Nhân vật"].isin(vset)].groupby("Nhân vật", sort=False):
        ev = [(int(r["Năm"]), mask_time(r["Sự kiện"])) for _, r in g.iterrows()]
        if len({y for y, _ in ev}) < 3 or len(ev) > 15:
            continue
        order = _order([s for _, s in ev], tok, model, dev)
        true_rank = {i: r for r, i in enumerate(sorted(range(len(ev)), key=lambda i: ev[i][0]))}
        pred_rank = [true_rank[i] for i in order]
        tau, _ = kendalltau(list(range(len(ev))), pred_rank)
        taus.append(tau)
        exact += (pred_rank == sorted(pred_rank))
        n += 1
    taus = [t for t in taus if t == t]  # bỏ nan
    print(f"Kendall tau TB: {np.mean(taus):.4f} ({n} nguoi) | dung hoan toan: {exact}/{n}")


# =========================
# sort (suy luận file ngoài, câu KHÔNG năm)
# =========================
def cmd_sort(inp, out=None):
    p = Path(inp)
    if p.suffix == ".json":
        items = json.loads(p.read_text(encoding="utf-8"))
        texts = [(d.get("Sự kiện", d) if isinstance(d, dict) else d) for d in items]
    else:
        df = pd.read_csv(p, encoding="utf-8-sig")
        col = "Sự kiện" if "Sự kiện" in df.columns else df.columns[0]
        texts = [mask_time(s) for s in df[col].astype(str)]
    tok, model, dev = _load()
    order = _order(texts, tok, model, dev)
    for r, i in enumerate(order, 1):
        print(f"{r}. {texts[i][:100]}")
    if out:
        pd.DataFrame([{"Thứ tự": r, "Sự kiện": texts[i]}
                      for r, i in enumerate(order, 1)]).to_csv(
            out, index=False, encoding="utf-8-sig")
        print(f"Luu {out}")


# =========================
# epoch_report: đối chiếu sắp xếp của 1 checkpoint trên mẫu người cố định
# =========================
def cmd_epoch_report(ckpt, out, n_persons=100, seed=7):
    import numpy as np
    from scipy.stats import kendalltau
    rng = np.random.RandomState(seed)
    df = pd.read_csv(DATA_FILE, encoding="utf-8-sig")
    vset = [x for x in VAL_PERSONS.read_text(encoding="utf-8").splitlines() if x.strip()]
    cands = []
    for person, g in df[df["Nhân vật"].isin(vset)].groupby("Nhân vật", sort=False):
        ev = [(int(r["Năm"]), mask_time(r["Sự kiện"])) for _, r in g.iterrows()]
        if len({y for y, _ in ev}) >= 3 and len(ev) <= 15:
            cands.append((person, ev))
    rng.shuffle(cands)
    cands = cands[:n_persons]
    tok, model, dev = _load(ckpt)
    rows = []
    for person, ev in cands:
        order = _order([s for _, s in ev], tok, model, dev)
        true_sorted = sorted(range(len(ev)), key=lambda i: ev[i][0])
        pred_years = [ev[i][0] for i in order]
        true_years = [ev[i][0] for i in true_sorted]
        true_rank = {i: r for r, i in enumerate(true_sorted)}
        tau, _ = kendalltau(list(range(len(ev))), [true_rank[i] for i in order])
        rows.append({
            "Nhân vật": person,
            "N_events": len(ev),
            "Tau": round(float(tau) if tau == tau else 0.0, 4),
            "Dung_hoan_toan": int(pred_years == true_years),
            "Nam_dung": " | ".join(map(str, true_years)),
            "Nam_du_doan": " | ".join(map(str, pred_years)),
            "Su_kien_dung": " || ".join(ev[i][1][:80] for i in true_sorted),
            "Su_kien_du_doan": " || ".join(ev[i][1][:80] for i in order),
        })
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    t = pd.DataFrame(rows)
    print(f"{out}: {len(t)} nguoi | tau TB {(t['Tau'].mean()):.4f} | "
          f"dung het {int(t['Dung_hoan_toan'].sum())}/{len(t)}")


def main():
    ap = argparse.ArgumentParser(description="Sap xep su kien khong nam (pairwise PhoBERT)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("prepare")
    pr.add_argument("--max-pairs", type=int, default=200000)
    pr.add_argument("--per-person", type=int, default=40)
    pr.add_argument("--val-ratio", type=float, default=0.2)
    pr.add_argument("--seed", type=int, default=42)
    tr = sub.add_parser("train")
    tr.add_argument("--epochs", type=int, default=2)
    tr.add_argument("--batch", type=int, default=32)
    tr.add_argument("--lr", type=float, default=2e-5)
    tr.add_argument("--resume", default=None)
    sub.add_parser("eval").add_argument("--model", default=None)
    st = sub.add_parser("sort")
    st.add_argument("--input", required=True)
    st.add_argument("--output", default=None)
    er = sub.add_parser("epoch_report")
    er.add_argument("--checkpoint", required=True)
    er.add_argument("--out", required=True)
    er.add_argument("--n-persons", type=int, default=100)
    er.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    if a.cmd == "prepare":
        cmd_prepare(a.max_pairs, a.per_person, a.val_ratio, a.seed)
    elif a.cmd == "train":
        cmd_train(a.epochs, a.batch, a.lr, a.resume)
    elif a.cmd == "eval":
        cmd_eval(a.model)
    elif a.cmd == "sort":
        cmd_sort(a.input, a.output)
    elif a.cmd == "epoch_report":
        cmd_epoch_report(a.checkpoint, a.out, a.n_persons, a.seed)


if __name__ == "__main__":
    main()
