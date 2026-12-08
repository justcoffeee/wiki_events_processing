# -*- coding: utf-8 -*-
"""Lọc sự kiện bằng PhoBERT thay cho luật viết tay (is_related/intro/has_verb).

Quy trình:
  1. sample  : rút mẫu từ result.csv -> sample_llm.csv (để gán nhãn)
  2. label   : gọi LLM API gán nhãn mẫu -> train_pool.csv (cần OPENAI_API_KEY)
  3. train   : fine-tune vinai/phobert-base -> ./phobert_event_model
  4. predict : chạy model trên result.csv -> data_ai.csv (Nhân vật,Năm,Sự kiện,Score)
  5. review  : xuất câu model lưỡng lự để duyệt tay -> gộp vào train_pool, lặp lại 3.

Cài thêm: pip install torch --index-url https://download.pytorch.org/whl/cu121 transformers scikit-learn
Các cửa rẻ (rác kỹ thuật, năm, quote/link-strip...) tái dùng từ data_filtering để
giảm khối lượng inference; model chỉ quyết định ngữ nghĩa: 'có phải event của
đúng người này tại năm này không'.

Ví dụ:
  py data_filtering_ai.py sample --n 4000
  py data_filtering_ai.py label --workers 8            (tốn vài USD với model rẻ)
  py data_filtering_ai.py train --epochs 3
  py data_filtering_ai.py predict
  py data_filtering_ai.py review --n 500
"""
import argparse
import json
import os
import re
import sys
import time

import pandas as pd

from data_filtering import (
    clean_sentence_start, strip_leading_quote_speech, strip_trailing_link_list,
    is_garbage_line, is_reference_like, is_enumeration_dump, is_year_list_dump,
    is_lang_list_dump, is_bibliography, is_valid_person_name, pick_event_year,
    is_intro_definition_sentence, is_related, has_verb,
    save_cache, MIN_EVENTS_PER_PERSON, MAX_EVENTS_PER_PERSON, INPUT_FILE,
)

# =========================
# CONFIG
# =========================
SAMPLE_FILE = "sample_llm.csv"
POOL_FILE = "train_pool.csv"
MODEL_DIR = "phobert_event_model"
OUTPUT_FILE = "data_ai.csv"
SCORED_FILE = "all_scored.csv"
REVIEW_FILE = "review.csv"

BASE_MODEL = "vinai/phobert-base"
MAX_LEN = 256
THRESHOLD = 0.5
BATCH_PREDICT = 128

LABEL_MODEL = os.environ.get("LABEL_MODEL", "gpt-4o-mini")
OPENAI_BASE = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")


def segment_vi(text):
    """Tách từ tiếng Việt (PhoBERT cần dạng này). Dùng underthesea có sẵn;
    muốn chuẩn tuyệt đối thì thay bằng RDRSegmenter (VnCoreNLP) ở đúng chỗ này."""
    try:
        from underthesea import word_tokenize
        return word_tokenize(str(text), format="text")
    except Exception:
        return str(text)


# =========================
# 1. SAMPLE
# =========================
def cmd_sample(n=4000, per_person=3, seed=42):
    df = pd.read_csv(INPUT_FILE, encoding="utf-8-sig")
    col = "Sự kiện chi tiết" if "Sự kiện chi tiết" in df.columns else "Sự kiện"
    df = df[["Nhân vật", "Năm", col]].rename(columns={col: "Sự kiện"})
    df = df.dropna(subset=["Nhân vật", "Sự kiện"])
    # Rải đều theo người (tránh mẫu toàn sao nổi tiếng), trộn seed cố định
    parts = [g.sample(min(len(g), per_person), random_state=seed)
             for _, g in df.groupby("Nhân vật", sort=False)]
    sample = pd.concat(parts).sample(frac=1.0, random_state=seed).head(n)
    sample.insert(0, "id", range(1, len(sample) + 1))
    sample["label"] = ""
    sample.to_csv(SAMPLE_FILE, index=False, encoding="utf-8-sig")
    print(f"Mau {len(sample)} cau / {sample['Nhân vật'].nunique()} nguoi -> {SAMPLE_FILE}")


# =========================
# 2. LABEL (LLM API, OpenAI-compatible)
# =========================
LABEL_PROMPT = """Bạn chấm câu văn tiểu sử Wikipedia tiếng Việt.
Nhân vật: {person} | Năm: {year}
Câu: {sentence}

Trả lời đúng 1 JSON: {{"label": 1, "reason": "..."}} (reason < 15 từ).
label=1 khi câu mô tả MỘT SỰ KIỆN của đúng nhân vật trên xảy ra vào năm trên.
label=0 khi: câu giới thiệu/thân thế; sự kiện của NGƯỜI KHÁC (cha/mẹ/vợ/con, người trùng tên);
danh sách đĩa nhạc/phim/tour/loài; trích dẫn sách/báo/doi; liên kết ngoài/template;
lời thoại; năm là năm sinh của người khác; sự kiện tương lai/kế hoạch.

Ví dụ đúng:
- "Năm 1908, ông là một trong 10 học trò giỏi nhất." (Hồ Chí Minh, 1908) -> 1
- "Ông mất ngày 3 tháng 12 năm 1981." (Charles Paul Alexander, 1981) -> 1
Ví dụ sai:
- "Chaetogastra goudotii ... (Charles Naudin đặt tên) ..." (Charles Naudin, 1842) -> 0 (liệt kê loài)
- "Cha của Hồ Chí Minh là Nguyễn Sinh Sắc, sinh năm 1863." (Hồ Chí Minh, 1863) -> 0 (sự kiện của cha)
- "A P J Abdul Kalam: The Visionary ... by K Bhushan; A P H Pub Corp, 2002." (Kalam, 2002) -> 0 (mục sách)"""


def _label_one(session, row):
    import requests as _rq
    headers = {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"}
    body = {
        "model": LABEL_MODEL,
        "temperature": 0,
        "max_tokens": 60,
        "messages": [{"role": "user", "content": LABEL_PROMPT.format(
            person=row["Nhân vật"], year=row["Năm"], sentence=str(row["Sự kiện"])[:600])}],
    }
    for attempt in range(3):
        try:
            r = session.post(f"{OPENAI_BASE}/chat/completions", headers=headers,
                             json=body, timeout=60)
            if r.status_code != 200:
                time.sleep(2 ** attempt + 1)
                continue
            txt = r.json()["choices"][0]["message"]["content"].strip()
            txt = re.sub(r"^```(?:json)?|```$", "", txt.strip())
            d = json.loads(txt[txt.find("{"):txt.rfind("}") + 1])
            return int(d.get("label", -1)), str(d.get("reason", ""))[:100]
        except Exception:
            time.sleep(2 ** attempt + 1)
    return -1, "error"


def cmd_label(workers=8, limit=None):
    import requests
    from concurrent.futures import ThreadPoolExecutor, as_completed
    if "OPENAI_API_KEY" not in os.environ:
        sys.exit("Thieu OPENAI_API_KEY (set env truoc khi chay).")
    df = pd.read_csv(SAMPLE_FILE, encoding="utf-8-sig")
    if "label" not in df.columns:
        df["label"] = ""
    todo = df[df["label"].isna() | (df["label"] == "")]
    if limit:
        todo = todo.head(limit)
    print(f"Can label {len(todo)}/{len(df)} cau bang {LABEL_MODEL} ...")
    session = requests.Session()
    done = {"label": {}, "reason": {}}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_label_one, session, row): idx for idx, row in todo.iterrows()}
        for i, fut in enumerate(as_completed(futs)):
            idx = futs[fut]
            try:
                lab, why = fut.result()
            except Exception:
                lab, why = -1, "error"
            if lab in (0, 1):
                done["label"][idx] = lab
                done["reason"][idx] = why
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(todo)} (ok {len(done['label'])})")
    for idx, lab in done["label"].items():
        df.at[idx, "label"] = lab
        df.at[idx, "reason"] = done["reason"][idx]
    df.to_csv(POOL_FILE, index=False, encoding="utf-8-sig")
    ok = int((df["label"] == 1).sum())
    no = int((df["label"] == 0).sum())
    print(f"Luu {POOL_FILE}: +{ok} / -{no} / loi {len(df) - ok - no}")


# =========================
# 3. TRAIN
# =========================
def cmd_train(epochs=3, batch=32, lr=2e-5, pool=POOL_FILE, out=MODEL_DIR):
    import torch
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, f1_score
    from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                              TrainingArguments, Trainer)
    df = pd.read_csv(pool, encoding="utf-8-sig")
    df = df[df["label"].isin([0, 1])].copy()
    df["label"] = df["label"].astype(int)  # Trainer thấy float sẽ nhầm sang multi-label (lỗi BCE)
    if len(df) < 100:
        sys.exit(f"Chi co {len(df)} cau co nhan — label them (muc tieu vai nghin).")
    print(f"Train {len(df)} cau (+{(df['label'] == 1).mean():.0%} positive)")
    df["text_a"] = df.apply(lambda r: segment_vi(f"{r['Nhân vật']} ({r['Năm']})"), axis=1)
    df["text_b"] = df["Sự kiện"].astype(str).apply(segment_vi)
    tr, va = train_test_split(df, test_size=0.1, random_state=42, stratify=df["label"])
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=False)

    def _tok(batch):
        return tok(batch["text_a"], batch["text_b"], truncation=True,
                   padding="max_length", max_length=MAX_LEN)

    import datasets as _ds
    dtr = _ds.Dataset.from_pandas(tr[["text_a", "text_b", "label"]].rename(columns={"label": "labels"}))
    dva = _ds.Dataset.from_pandas(va[["text_a", "text_b", "label"]].rename(columns={"label": "labels"}))
    dtr, dva = dtr.map(_tok, batched=True), dva.map(_tok, batched=True)
    model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=2)
    model.config.problem_type = "single_label_classification"
    args = TrainingArguments(
        output_dir=out, num_train_epochs=epochs, per_device_train_batch_size=batch,
        per_device_eval_batch_size=batch, learning_rate=lr, fp16=torch.cuda.is_available(),
        eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
        metric_for_best_model="f1", logging_steps=50, save_total_limit=2, seed=42,
    )

    def _metric(p):
        y, q = p.label_ids, p.predictions.argmax(-1)
        return {"accuracy": accuracy_score(y, q), "f1": f1_score(y, q)}

    Trainer(model=model, args=args, train_dataset=dtr, eval_dataset=dva,
            compute_metrics=_metric).train()
    model.save_pretrained(out)
    tok.save_pretrained(out)
    with open(os.path.join(out, "train_info.json"), "w", encoding="utf-8") as f:
        json.dump({"n": len(df), "pos_rate": float((df["label"] == 1).mean()),
                   "base": BASE_MODEL, "max_len": MAX_LEN}, f, ensure_ascii=False, indent=2)
    print(f"Xong -> {out}")


# =========================
# 4. PREDICT
# =========================
def _candidates():
    """Tiền lọc rẻ từ data_filtering (giữ nguyên Năm/câu sạch), model chỉ chấm ngữ nghĩa."""
    df = pd.read_csv(INPUT_FILE, encoding="utf-8-sig")
    col = "Sự kiện chi tiết" if "Sự kiện chi tiết" in df.columns else "Sự kiện"
    valid = {n for n in df["Nhân vật"].dropna().unique() if is_valid_person_name(n)}
    try:
        save_cache()
    except Exception:
        pass
    rows = []
    for _, row in df[df["Nhân vật"].isin(valid)].iterrows():
        content = str(row[col])
        for s in [content]:
            s = strip_leading_quote_speech(s)
            s = strip_trailing_link_list(s)
            c = clean_sentence_start(s)
            if len(c) < 15 or is_garbage_line(c) or is_reference_like(c):
                continue
            if is_enumeration_dump(c) or is_year_list_dump(c) or is_lang_list_dump(c):
                continue
            if is_bibliography(c):
                continue
            year = pick_event_year(c)
            if year is None:
                continue
            rows.append({"Nhân vật": str(row["Nhân vật"]), "Năm": year, "Sự kiện": c})
    return rows


def cmd_predict(threshold=THRESHOLD, model_dir=MODEL_DIR, save_all=None):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    rows = _candidates()
    print(f"Ung vien qua tien loc: {len(rows)}")
    if not rows:
        return
    tok = AutoTokenizer.from_pretrained(model_dir, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev).eval().half() if dev == "cuda" else model.to(dev).eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(rows), BATCH_PREDICT):
            chunk = rows[i:i + BATCH_PREDICT]
            enc = tok([segment_vi(f"{r['Nhân vật']} ({r['Năm']})") for r in chunk],
                      [segment_vi(r["Sự kiện"]) for r in chunk],
                      truncation=True, padding=True, max_length=MAX_LEN, return_tensors="pt")
            enc = {k: v.to(dev) for k, v in enc.items()}
            logits = model(**enc).logits.float()
            probs.extend(torch.softmax(logits, -1)[:, 1].tolist())
            if (i // BATCH_PREDICT + 1) % 20 == 0:
                print(f"  {min(i + BATCH_PREDICT, len(rows))}/{len(rows)}")
    scored = pd.DataFrame(rows)
    scored["Score"] = probs
    if save_all or SCORED_FILE:
        scored.to_csv(save_all or SCORED_FILE, index=False, encoding="utf-8-sig")
    keep = scored[scored["Score"] >= threshold].copy()
    keep = keep.sort_values(["Nhân vật", "Năm"], kind="stable")
    keep = (keep.groupby("Nhân vật").filter(lambda x: len(x) >= MIN_EVENTS_PER_PERSON)
                .groupby("Nhân vật").head(MAX_EVENTS_PER_PERSON))
    keep[["Nhân vật", "Năm", "Sự kiện", "Score"]].to_csv(
        OUTPUT_FILE, index=False, encoding="utf-8-sig")
    print(f"Giu {len(keep)}/{len(scored)} (thr={threshold}) -> {OUTPUT_FILE}")


# =========================
# 5. REVIEW (active learning)
# =========================
def cmd_review(n=500, scored=SCORED_FILE):
    df = pd.read_csv(scored, encoding="utf-8-sig")
    pool = pd.read_csv(POOL_FILE, encoding="utf-8-sig") if os.path.exists(POOL_FILE) else None
    if pool is not None:
        done = set(zip(pool["Nhân vật"].astype(str), pool["Năm"].astype(str),
                       pool["Sự kiện"].astype(str)))
        df = df[~df.apply(lambda r: (str(r["Nhân vật"]), str(r["Năm"]), str(r["Sự kiện"])) in done, axis=1)]
    df["unc"] = (df["Score"] - 0.5).abs()
    out = df.sort_values("unc").head(n).drop(columns=["unc"])
    out.insert(0, "id", range(1, len(out) + 1))
    out["label"] = ""
    out.to_csv(REVIEW_FILE, index=False, encoding="utf-8-sig")
    print(f"{len(out)} cau luong lu -> {REVIEW_FILE} (label xong gop vao {POOL_FILE} roi train lai)")


# =========================
# 0. SUGGEST (gán nhãn mồi bằng luật hiện tại để người duyệt/sửa cho nhanh)
# =========================
def _rule_judge(person, sentence):
    s = strip_leading_quote_speech(str(sentence))
    s = strip_trailing_link_list(s)
    c = clean_sentence_start(s)
    if len(c) < 15:
        return 0, "ngan"
    if is_garbage_line(c):
        return 0, "garbage"
    if is_reference_like(c):
        return 0, "reference"
    if is_enumeration_dump(c):
        return 0, "enum-latin"
    if is_year_list_dump(c):
        return 0, "enum-year"
    if is_lang_list_dump(c):
        return 0, "lang-list"
    if is_bibliography(c):
        return 0, "biblio"
    if pick_event_year(c) is None:
        return 0, "no-year"
    if is_intro_definition_sentence(c, person):
        return 0, "intro"
    if not is_related(c, person):
        return 0, "unrelated"
    if not has_verb(c):
        return 0, "no-verb"
    return 1, "rule-keep"


def cmd_suggest(src=SAMPLE_FILE, out=None):
    df = pd.read_csv(src, encoding="utf-8-sig")
    if "label" not in df.columns:
        df["label"] = ""
    if "label_suggest" not in df.columns:
        df["label_suggest"] = pd.Series([pd.NA] * len(df), dtype="object")
    if "gate" not in df.columns:
        df["gate"] = pd.Series([pd.NA] * len(df), dtype="object")
    todo = df[df["label"].isna() | (df["label"] == "")]
    print(f"Gan moi {len(todo)}/{len(df)} cau (giữ nguyên {len(df) - len(todo)} câu bạn đã gán)...")
    for i, (idx, row) in enumerate(todo.iterrows()):
        lab, gate = _rule_judge(str(row["Nhân vật"]), str(row["Sự kiện"]))
        df.at[idx, "label_suggest"] = lab
        df.at[idx, "gate"] = gate
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(todo)}")
    df.to_csv(out or src, index=False, encoding="utf-8-sig")
    print(f"Xong. Mo file, copy cot label_suggest -> label ở cau nao thay luat dung, sửa cau luat sai.")


def main():
    ap = argparse.ArgumentParser(description="Loc su kien bang PhoBERT")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample"); s.add_argument("--n", type=int, default=4000)
    s.add_argument("--per-person", type=int, default=3); s.add_argument("--seed", type=int, default=42)
    lb = sub.add_parser("label"); lb.add_argument("--workers", type=int, default=8)
    lb.add_argument("--limit", type=int, default=None)
    tr = sub.add_parser("train"); tr.add_argument("--epochs", type=int, default=3)
    tr.add_argument("--batch", type=int, default=32); tr.add_argument("--lr", type=float, default=2e-5)
    tr.add_argument("--pool", default=POOL_FILE); tr.add_argument("--out", default=MODEL_DIR)
    pr = sub.add_parser("predict"); pr.add_argument("--threshold", type=float, default=THRESHOLD)
    pr.add_argument("--model", default=MODEL_DIR); pr.add_argument("--save-all", default=SCORED_FILE)
    rv = sub.add_parser("review"); rv.add_argument("--n", type=int, default=500)
    rv.add_argument("--scored", default=SCORED_FILE)
    sg = sub.add_parser("suggest"); sg.add_argument("--input", default=SAMPLE_FILE)
    sg.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "sample":
        cmd_sample(a.n, a.per_person, a.seed)
    elif a.cmd == "label":
        cmd_label(a.workers, a.limit)
    elif a.cmd == "train":
        cmd_train(a.epochs, a.batch, a.lr, a.pool, a.out)
    elif a.cmd == "predict":
        cmd_predict(a.threshold, a.model, a.save_all)
    elif a.cmd == "review":
        cmd_review(a.n, a.scored)
    elif a.cmd == "suggest":
        cmd_suggest(a.input, a.out)


if __name__ == "__main__":
    main()
