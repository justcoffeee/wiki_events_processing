"""Publish a new report only after completion and an independent passing audit."""
import argparse
import csv
import datetime as dt
import json
from pathlib import Path
from storage import read_json


def publish(run, audit_path, reference):
    here=Path(__file__).resolve().parent
    run=run.resolve()
    if not run.is_relative_to(here/'runs'): raise ValueError('Run outside few_shot/runs')
    audit=read_json(audit_path)
    completion=read_json(run/'completion.json')
    metrics=read_json(run/'metrics.json')
    config=read_json(run/'config.json')
    info=read_json(run/'data_info.json')
    examples=read_json(run/'examples.json')
    provenance=read_json(run/'model_provenance.json')
    assert completion['all_pairs_processed'] and audit['passed'] and metrics['complete']
    assert audit['n_pairs']==info['n_pairs']==completion['n_pairs']==metrics['processed']
    scope_comparison=audit.get('reference_comparison')
    assert scope_comparison and scope_comparison['identical_events_and_oriented_pairs']
    assert Path(scope_comparison['reference_run']).resolve()==reference.resolve()
    baseline=read_json(reference/'metrics.json')
    assert baseline['complete'] and baseline['processed']==metrics['processed']
    metric_keys=['processed','n_clear_predictions','uncertain','invalid','errors','coverage_clear',
                 'pairwise_accuracy_clear','macro_f1_clear','pairwise_accuracy_all','macro_f1_all',
                 'kendall_tau_b_mean','kendall_tau_comparable_mean','exact_match_count','exact_match']
    rows=[]
    for folder,values in ((reference,baseline),(run,metrics)):
        cfg=read_json(folder/'config.json')
        rows.append(dict(model_id=cfg['model_id'],method=cfg['method'],shots=cfg['few_shot_examples'],
                         seed=cfg['seed'],dtype=cfg['dtype'],max_input_tokens=cfg['max_input_tokens'],
                         decode=cfg['decode'],scope=cfg['metric_scope'],**{key:values[key] for key in metric_keys}))
    for name, selected in (('comparison.csv',rows),('summary.csv',rows[1:])):
        with (run/name).open('x',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(selected[0])); writer.writeheader(); writer.writerows(selected)
    zone=dt.timezone(dt.timedelta(hours=7))
    start=dt.datetime.fromisoformat(config['created_utc'])
    end=dt.datetime.fromisoformat(completion['completed_utc'])
    elapsed=(end-start).total_seconds()/60
    percent=lambda value:f'{value*100:.4f}%'
    counts=info['cleaning_counts']
    lines=[
        '# Qwen few-shot trên toàn bộ dữ liệu', '',
        f"Hoàn tất {metrics['processed']:,} cặp của {metrics['n_evaluated_persons']:,} nhân vật có cặp hợp lệ.",
        f"Bắt đầu {start.astimezone(zone):%d/%m/%Y %H:%M:%S}, kết thúc {end.astimezone(zone):%d/%m/%Y %H:%M:%S} (Asia/Saigon), khoảng {elapsed:.1f} phút.",
        'Đây là inference trên toàn bộ dữ liệu nguồn, không phải test holdout độc lập.', '',
        f"Model: `{config['model_id']}`, revision `{config['revision']}`, dtype `{config['dtype']}`, seed {config['seed']}.",
        f"Nạp từ snapshot local: `{config['model_path']}`; không tải weights mới.",
        f"SHA256 weights: `{provenance['weights_sha256']}`.", '',
        '## Few-shot và kiểm soát dữ liệu', '',
        f"Số shot: **{examples['shots']}**. Ví dụ giả lập riêng, cố định trước inference; không lấy dòng từ CSV đánh giá.",
        f"Phân bố nhãn: `{json.dumps(examples['label_counts'])}`. Với 3-shot, 2/1 là mức chênh nhỏ nhất; số lẻ không thể cân bằng tuyệt đối.",
        'Mỗi prompt gồm system, các lượt user/assistant ví dụ, rồi user JSON A/B cần dự đoán. Không có CoT, giải thích hay fine-tune.',
        'Chỉ đưa hai nội dung sự kiện đã che; không thêm năm, tên nhân vật, ID hoặc gold vào prompt. Tên riêng vốn có trong câu vẫn giữ.',
        'Kiểm tra toàn bộ CSV xác nhận từng câu mẫu không trùng nội dung đánh giá sau masking/casefold. Không chọn ví dụ hay thay prompt theo kết quả đánh giá.',
        'Che mọi chữ số Unicode và thế kỷ La Mã sau “thế kỷ/kỉ”; giữ manh mối ngữ nghĩa và từ chỉ thời gian viết bằng chữ, giống zero-shot.',
        'Năm chỉ xác định eligibility; nhãn đúng được tạo sau khi model đã dự đoán. Mọi cặp không hướng chỉ được tính một lần, hướng A/B theo hash seed độc lập năm.',
        'Constrained greedy decoding với ba nhãn cố định; first-token khác nhau nên suffix duy nhất được hoàn tất theo trie. Logits lưu là logits token đầu, không phải xác suất toàn nhãn.', '',
        '| Thống kê | Số lượng |', '|---|---:|',
        f"| Dòng nguồn | {counts['source_rows']:,} |",
        f"| Nhân vật nguồn | {info['n_persons']:,} |",
        f"| Dòng thiếu/không hợp lệ | {counts.get('invalid_rows',0):,} |",
        f"| Dòng trùng bị loại | {counts.get('duplicate_person_year_masked_text_rows',0):,} |",
        f"| Sự kiện giữ lại | {info['n_events']:,} |",
        f"| Cặp cùng năm bị loại | {counts.get('same_year_pairs_excluded',0):,} |",
        f"| Cặp khác năm nhưng nội dung đã che giống nhau bị loại | {counts.get('identical_masked_text_cross_year_pairs_excluded',0):,} |",
        f"| Người không có cặp hợp lệ | {counts.get('persons_without_eligible_pairs',0):,} |",
        f"| Cặp hợp lệ đã xử lý | {info['n_pairs']:,} |", '',
        '## Kết quả và đối chiếu zero-shot', '',
        'Audit xác nhận hash toàn bộ sự kiện đã che và cặp có hướng A/B giống nhau giữa hai run; cùng model, seed, masking, decoding và metric.',
        'Accuracy/F1 “rõ” loại UNCERTAIN và báo coverage riêng. Accuracy toàn bộ tính abstention sai; F1 toàn bộ tính abstention là false negative, không sửa nhãn gốc.', '',
        '| Chỉ số | Zero-shot | Few-shot |', '|---|---:|---:|'
    ]
    for title,key,fmt in [
        ('Cặp đã xử lý','processed',lambda x:f'{x:,}'),
        ('Cặp A/B rõ','n_clear_predictions',lambda x:f'{x:,}'),
        ('Coverage A/B rõ','coverage_clear',percent),
        ('Accuracy trên A/B rõ','pairwise_accuracy_clear',percent),
        ('Macro-F1 trên A/B rõ','macro_f1_clear',lambda x:f'{x:.6f}'),
        ('Accuracy toàn bộ cặp','pairwise_accuracy_all',percent),
        ('Macro-F1 toàn bộ cặp','macro_f1_all',lambda x:f'{x:.6f}'),
        ('Kendall tau-b trung bình','kendall_tau_b_mean',lambda x:f'{x:.6f}'),
        ('Kendall tau cặp khác năm','kendall_tau_comparable_mean',lambda x:f'{x:.6f}'),
        ('Exact-match danh sách','exact_match',percent),
        ('Số danh sách hoàn toàn đúng','exact_match_count',lambda x:f'{x:,}'),
        ('UNCERTAIN','uncertain',lambda x:f'{x:,}'),
        ('Parse invalid','invalid',str),('Lỗi inference','errors',str)]:
        lines.append(f'| {title} | {fmt(baseline[key])} | {fmt(metrics[key])} |')
    lines.extend(['',
        'Không thể so accuracy có điều kiện riêng lẻ mà bỏ qua khác biệt coverage; xem cả accuracy toàn bộ và metric thứ tự.',
        'Kết quả chỉ áp dụng cho model, grammar và tập ví dụ cố định này; không suy rộng sang mọi Qwen/few-shot.', '',
        f"Confusion matrix chỉ A/B rõ, hàng/cột theo `{metrics['class_order']}`: `{metrics['confusion_matrix_clear']}`.",
        'Ghép thứ tự bằng tổng thắng cặp; uncertain cho mỗi bên 0,5 điểm; hòa điểm theo thứ tự seed độc lập năm. Tau-b giữ gold ties; exact-match cho phép mọi hoán vị cùng năm.',
        'Mọi người đủ cặp vẫn được tính dù có uncertain. Người không có cặp được lưu reason riêng trong persons.jsonl.', '',
        '## Chạy và kiểm chứng', '',
        'Hai kiểm thử cố định/cân bằng/schema và từ chối ví dụ trùng dữ liệu đánh giá đã đạt. Prefix cache còn được đối chiếu với full forward trên model thật trước inference.',
        'Không đổi prompt/ví dụ theo metric. Thay đổi batch chỉ nhằm quản lý tài nguyên, được lưu trong progress.jsonl; config.json giữ cấu hình khởi tạo.', '',
        '```powershell',
        'python -B -X utf8 -m unittest discover -s model/Qwen/few_shot -p test_few_shot.py -v',
        "python -B -X utf8 model/Qwen/few_shot/run.py --data 'data process/data_ai.csv' --shots 3 --seed 42 --batch-size 128 --cuda-cache-clear-every 16 --cuda-cache-budget-gib 4 --out model/Qwen/few_shot/runs/all_data_3shot_20261023_01",
        '```', '',
        'Lệnh trên là lệnh đã chạy; khi chạy mới phải đổi --out sang thư mục chưa tồn tại. Chỉ resume run chưa hoàn tất, không cần resume kết quả đã xong.',
        f"Audit độc lập: `{audit_path.name}`, checked {audit['protected_files_checked']} file hiện hữu, không có file bảo vệ bị đổi hoặc file mới ngoài few_shot/.",
        'Audit kiểm tra integrity/foreign keys, số cặp unique, gold theo năm, masking, CSV checksum và tính lại accuracy/F1/tau/exact-match.',
        f"SHA256 nguồn không đổi: `{info['source_sha256']}`.", '',
        '## Đầu ra', '',
        '- `predictions.csv`, `predictions.sqlite3`: đủ cặp, ID/source row, predicted/gold/raw label, parse status, error, first-token logits và timestamp.',
        '- `metrics.json`, `persons.jsonl`, `completion.json`: metric, thứ tự và bằng chứng hoàn tất.',
        '- `summary.csv`, `comparison.csv`: bảng few-shot riêng và đối chiếu zero-shot.',
        '- `examples.json`, `prompt.json`, `config.json`, `data_info.json`, `model_provenance.json`.',
        '- `progress.json`, `progress.jsonl`, `attempts/`, source snapshot/hash và runtime_control.json.',
        '- Code mới: `run.py`, `inference.py`, `storage.py`, `examples.py`, `synthetic_examples.json`, `test_few_shot.py`, `verify_completed.py`, `report.py`, `README.md`, `.gitignore`.',
        'Các module storage/decoder zero-shot và pipeline PhoBERT/LSTM hiện hữu chỉ được đọc, không sửa.'
    ])
    with (run/'REPORT.md').open('x',encoding='utf-8') as f: f.write('\n'.join(lines)+'\n')
    print(run/'REPORT.md')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--audit',type=Path,required=True)
    parser.add_argument('--reference-run',type=Path,required=True)
    args=parser.parse_args()
    publish(args.run,args.audit,args.reference_run)
