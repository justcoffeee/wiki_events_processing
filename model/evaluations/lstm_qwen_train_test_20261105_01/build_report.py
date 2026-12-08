"""Build the train/test summary from saved metrics and append one section to result.md."""
import csv
import hashlib
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
FT=ROOT/'model/qwen/fine_tune/runs/sft_lora_4epochs_20261024_01'
START='<!-- LSTM_QWEN_TRAIN_TEST_20261105_START -->'
END='<!-- LSTM_QWEN_TRAIN_TEST_20261105_END -->'

def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def rel(path):return str(Path(path).relative_to(ROOT)).replace('\\','/')
def link(path,label=None):return f'[{label or Path(path).name}]({rel(path).replace(" ","%20")})'
def number(value):return '—' if value is None else f'{value:.5f}'

def main():
    manifest=read(FT/'data/manifest.json')
    source=ROOT/'data process/data_ai.csv'
    with source.open('rb') as f:source_hash=hashlib.file_digest(f,'sha256').hexdigest()
    assert source_hash==manifest['source_sha256']
    rows=[]
    variants=[('LSTM',OUT/'lstm','trained'),('Qwen zero-shot',OUT/'zero_shot','prompt'),
              ('Qwen few-shot 3-shot',OUT/'few_shot','prompt'),('Qwen CoT zero-shot',OUT/'cot','prompt'),
              ('Qwen fine-tune LoRA',OUT/'qwen_fine_tune','fine_tune')]
    for name,folder,kind in variants:
        if kind=='prompt':
            partition_log=dict(variant=name,source_predictions=read(folder/'provenance.json')['source_predictions'],
                               split_reference=str(OUT/'split_reference/person_splits.jsonl'),
                               outputs={s:str(folder/f'{s}_metrics.json') for s in ('train','validation','test')},
                               status='completed',errors=0)
            (folder/'partition_log.json').write_text(json.dumps(partition_log,ensure_ascii=False,indent=2),encoding='utf-8')
        for split in ('train','test'):
            path=folder/f'{split}_metrics.json'
            if kind=='fine_tune' and split=='test':path=FT/'evaluation/test/metrics.json'
            m=read(path) if path.exists() else None
            if kind=='trained':checkpoint=OUT/'lstm/checkpoint_epoch_04.pt'
            elif kind=='fine_tune':checkpoint=FT/'checkpoints/epoch_1/adapter'
            else:
                variant={'Qwen zero-shot':'zero_shot','Qwen few-shot 3-shot':'few_shot','Qwen CoT zero-shot':'cot'}[name]
                checkpoint={'zero_shot':ROOT/'model/qwen/zero_shot/runs/all_data_20261022_01/model_provenance.json',
                            'few_shot':ROOT/'model/qwen/few_shot/runs/all_data_3shot_20261023_01/model_provenance.json',
                            'cot':ROOT/'model/qwen/CoT/runs/all_data_20261023_01/model_provenance.json'}[variant]
            pred=(folder/f'{split}_predictions.csv') if kind!='fine_tune' or split=='train' else FT/'evaluation/test/predictions.csv'
            log_path=OUT/'lstm/training.log' if kind=='trained' else (OUT/'qwen_fine_tune/progress.json' if kind=='fine_tune' else folder/'partition_log.json')
            rows.append(dict(model=name,model_id='Qwen/Qwen2.5-0.5B-Instruct' if kind!='trained' else 'PairBiLSTM',
                             split=split,n_pairs=m.get('n_pairs',m.get('processed')) if m else None,
                             excluded_same_year_pairs=manifest['splits'][split]['same_year_pairs_excluded'],
                             accuracy=m['pairwise_accuracy'] if m else None,macro_f1=m['macro_f1'] if m else None,
                             kendall_tau_b=m.get('kendall_tau_b_mean') if m else None,
                             exact_match=m.get('exact_match') if m else None,
                             ranking_persons=m.get('ranking_evaluated_persons',m.get('evaluated_persons')) if m else None,
                             uncertain=m.get('uncertain') if m else None,
                             parse_invalid=m.get('parse_invalid',m.get('invalid_predictions')) if m else None,
                             checkpoint=str(checkpoint),metrics=str(path) if m else '',
                             predictions=str(pred) if pred.exists() else '',log=str(log_path),status='complete' if m else 'running'))
    with (OUT/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=[START,'## LSTM và Qwen: train/test','',
           f'Nguồn: {link(source)} (`Nhân vật`, `Năm`, `Sự kiện`, `Score`; SHA-256 `{source_hash}`). '
           f'Split theo nhân vật, seed 42, 70/15/15 từ {link(FT/"data/person_splits.jsonl")}; '
           f'cấu hình và số cặp: {link(FT/"data/manifest.json")}. '
           'Các tập không có nhân vật chung. Chỉ văn bản sự kiện đã che số và dấu thời gian vào model; năm chỉ tạo nhãn và metric. '
           'Dòng thiếu dữ liệu, trùng văn bản đã che và xung đột năm được loại theo manifest; cặp cùng năm bị loại.','',
           '| Model / biến thể | Model ID | Split | Cặp | Accuracy | Macro-F1 | Tau-b | Exact-match | UNCERTAIN / parse lỗi | Checkpoint | Metric / dự đoán / log |',
           '|---|---|---|---:|---:|---:|---:|---:|---:|---|---|']
    for r in rows:
        path=Path(r['metrics']) if r['metrics'] else None
        metric_link=link(path,'metric') if path else 'đang chạy'
        pred_link=link(Path(r['predictions']),'dự đoán') if r['predictions'] else '—'
        lines.append(f'| {r["model"]} | `{r["model_id"]}` | {r["split"]} | {r["n_pairs"] if r["n_pairs"] is not None else "—"} | '
                     f'{number(r["accuracy"])} | {number(r["macro_f1"])} | {number(r["kendall_tau_b"])} | '
                     f'{number(r["exact_match"])} | '
                     f'{r["uncertain"] if r["uncertain"] is not None else "—"} / {r["parse_invalid"] if r["parse_invalid"] is not None else "—"} | '
                     f'{link(Path(r["checkpoint"]),"checkpoint/source")} | {metric_link}, {pred_link}, {link(Path(r["log"]),"log")} |')
    lines.extend(['',f'Bảng máy đọc (có đường dẫn log cho từng hàng): {link(OUT/"summary.csv")}. Bản sao split: {link(OUT/"split_reference/manifest.json")}, '
                  f'{link(OUT/"split_reference/person_splits.jsonl")}. Các cặp được đánh giá cho mỗi split là 553.823 train và 116.074 test; '
                  'cặp cùng năm bị loại lần lượt 52.315 và 10.587. Ba biến thể prompt dùng lại dự đoán toàn dữ liệu đã lưu, '
                  'đối chiếu cặp bằng hai dòng nguồn rồi lọc theo split Qwen fine-tune; 9.587 cặp nguồn không qua chính sách làm sạch của split này. '
                  'Chúng không được huấn luyện trên train. Với nhãn `UNCERTAIN` hoặc lỗi parse, accuracy tính là sai; macro-F1 tính là false negative của lớp thật. '
                  'Tau-b/exact-match của chúng chỉ tính trên nhân vật có tất cả cặp dự đoán hợp lệ; xem số nhân vật trong metric.','',
                  f'LSTM cũ tại {link(ROOT/"model/LSTM/runs/all_data_4epochs_01/config.json")} học trên toàn dữ liệu và không có test holdout hợp lệ. '
                  f'LSTM mới được huấn luyện 4 epoch chỉ trên train, xây từ vựng từ train và chọn checkpoint theo validation loss. '
                  f'Cấu hình: {link(OUT/"lstm/config.json")}; log: {link(OUT/"lstm/training.log")}; '
                  f'checkpoint: {link(OUT/"lstm/checkpoint_epoch_04.pt")}.','',
                  '| LSTM epoch | Train loss | Train acc | Train macro-F1 | Validation loss | Validation acc | Validation macro-F1 |',
                  '|---:|---:|---:|---:|---:|---:|---:|'] )
    for e in read(OUT/'lstm/history.json'):
        t=e['train'];v=e['validation']
        lines.append(f'| {e["epoch"]} | {number(t["loss"])} | {number(t["pairwise_accuracy"])} | {number(t["macro_f1"])} | '
                     f'{number(v["loss"])} | {number(v["pairwise_accuracy"])} | {number(v["macro_f1"])} |')
    lines.extend(['',f'Qwen fine-tune dùng checkpoint {link(FT/"checkpoints/epoch_1/adapter/adapter_model.safetensors")} '
                  f'được chọn bằng validation completion loss. Lịch sử 4 epoch: {link(FT/"history.json")}; '
                  f'validation của checkpoint được chọn: {link(FT/"evaluation/validation/metrics.json")}; '
                  f'test holdout đã lưu: {link(FT/"evaluation/test/metrics.json")}. '
                  'Train completion loss có trong history; validation accuracy/macro-F1 của epoch 2–4 chưa được đo. '
                  'Không dùng điểm test để chọn checkpoint.','',
                  '| Qwen fine-tune epoch | Train completion loss | Validation completion loss |',
                  '|---:|---:|---:|'])
    for e in read(FT/'history.json'):
        lines.append(f'| {e["epoch"]} | {number(e["train_completion_loss"])} | {number(e["validation_completion_loss"])} |')
    if (OUT/'qwen_fine_tune/completion.json').exists():
        lines.extend(['',f'Train inference Qwen fine-tune hoàn tất: {link(OUT/"qwen_fine_tune/train_metrics.json")}; '
                      f'dự đoán: {link(OUT/"qwen_fine_tune/train_predictions.csv")}; '
                      f'provenance: {link(OUT/"qwen_fine_tune/provenance.json")}.'])
    else:
        lines.extend(['','Train inference Qwen fine-tune đang chạy; chưa có accuracy/macro-F1 train. '
                      f'Tiến độ: {link(OUT/"qwen_fine_tune/progress.json")}; '
                      f'checkpoint dự đoán lưu tiếp: {link(OUT/"qwen_fine_tune/train_predictions.sqlite3")}.'])
    lines.extend(['','Điểm train mô tả dữ liệu đã dùng để học, không phải khả năng tổng quát hóa. '
                  'Test LSTM và Qwen fine-tune là holdout theo nhân vật. Kết quả của ba biến thể prompt là phân tích lại '
                  'dự đoán toàn dữ liệu theo cùng danh sách test; đây không phải một lần suy luận độc lập mới.',END,''])
    report=ROOT/'result.md';old=report.read_text(encoding='utf-8') if report.exists() else '# Kết quả\n'
    if START in old:
        if END not in old:raise ValueError('Incomplete existing section marker')
        old=old[:old.index(START)].rstrip()+'\n\n'+old[old.index(END)+len(END):].lstrip()
    content=old.rstrip()+'\n\n'+'\n'.join(lines)
    temp=report.with_suffix('.md.tmp');temp.write_text(content,encoding='utf-8');os.replace(temp,report)
    print(f'Wrote {OUT/"summary.csv"} and {report}; fine_tune_train_complete={(OUT/"qwen_fine_tune/completion.json").exists()}')

if __name__=='__main__':main()
