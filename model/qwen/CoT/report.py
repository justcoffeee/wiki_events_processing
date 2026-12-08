"""Export a new CoT report only after all pairs and independent audit pass."""
import argparse
import csv
import datetime as dt
import json
from pathlib import Path
from storage import read_json


def publish(run,audit_path):
    here=Path(__file__).resolve().parent;run=run.resolve()
    if not run.is_relative_to(here/'runs'):raise ValueError('Run outside CoT/runs')
    audit=read_json(audit_path);done=read_json(run/'completion.json');m=read_json(run/'metrics.json')
    cfg=read_json(run/'config.json');info=read_json(run/'data_info.json')
    assert audit['passed'] and done['all_pairs_processed'] and m['complete']
    assert audit['n_pairs']==m['processed']==info['n_pairs']==done['n_pairs']
    assert audit['reference_comparison']['identical_events_and_oriented_pairs']
    fields=['processed','n_clear_predictions','coverage_clear','uncertain','invalid','errors','context_overflows',
            'truncated_outputs','valid_json','pairwise_accuracy_clear','macro_f1_clear','pairwise_accuracy_valid_json',
            'macro_f1_valid_json','pairwise_accuracy_all','macro_f1_all','n_evaluated_persons',
            'kendall_tau_b_mean','kendall_tau_comparable_mean','exact_match_count','exact_match']
    folders=[here.parent/'zero_shot/runs/all_data_20261022_01',
             here.parent/'few_shot/runs/all_data_3shot_20261023_01',run]
    rows=[];datasets=[]
    for folder in folders:
        values=read_json(folder/'metrics.json');config=read_json(folder/'config.json')
        assert values['complete'] and values['processed']==m['processed']
        datasets.append((config['method'],values,folder))
        rows.append(dict(model_id=config['model_id'],method=config['method'],shots=config['few_shot_examples'],
                         seed=config['seed'],dtype=config['dtype'],max_input_tokens=config['max_input_tokens'],
                         max_new_tokens=config.get('max_new_tokens'),decode=config['decode'],
                         scope=config['metric_scope'],**{key:values.get(key) for key in fields}))
    for name,selected in [('comparison.csv',rows),('summary.csv',rows[-1:])]:
        with (run/name).open('x',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(selected[0]));writer.writeheader();writer.writerows(selected)
    people=[]
    for method,values,folder in datasets:
        people.append({p['person_id']:p for p in (json.loads(line) for line in (folder/'persons.jsonl').read_text(encoding='utf-8').splitlines()) if p['evaluated']})
    common=set.intersection(*(set(mapping) for mapping in people))
    common_rows=[]
    for (method,_,_),mapping in zip(datasets,people):
        selected=[mapping[pid] for pid in sorted(common)]
        common_rows.append(dict(method=method,n_common_persons=len(selected),
               kendall_tau_b_mean=sum(p['kendall_tau_b'] for p in selected)/len(selected) if selected else None,
               exact_match=sum(p['exact_match'] for p in selected)/len(selected) if selected else None))
    with (run/'ranking_common_subset.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(common_rows[0]));writer.writeheader();writer.writerows(common_rows)
    zone=dt.timezone(dt.timedelta(hours=7));start=dt.datetime.fromisoformat(cfg['created_utc']);end=dt.datetime.fromisoformat(done['completed_utc'])
    show=lambda x:'null (không đủ mẫu)' if x is None else f'{x:.6f}'
    pct=lambda x:'null (không đủ mẫu)' if x is None else f'{x*100:.4f}%'
    lines=['# Qwen CoT zero-shot trên toàn bộ dữ liệu','',
        f"Hoàn tất **{m['processed']:,} cặp**. Bắt đầu {start.astimezone(zone):%d/%m/%Y %H:%M:%S}, kết thúc {end.astimezone(zone):%d/%m/%Y %H:%M:%S} (Asia/Saigon); {(end-start).total_seconds()/3600:.2f} giờ theo thời gian thực.",
        '**Inference trên toàn dữ liệu nguồn, không phải test holdout độc lập.** Không fine-tune, không epoch, không ví dụ few-shot.','',
        f"Model `{cfg['model_id']}`, revision `{cfg['revision']}`, seed {cfg['seed']}, dtype {cfg['dtype']}.",
        'Nạp weights từ snapshot local đã có; không tải model mới. Hardware/library trong attempts/*/environment.json.',
        'Prompt yêu cầu xem dấu hiệu trước/sau, bắt đầu/kết thúc vai trò, trình tự sự kiện ngay trong văn bản; không bổ sung kiến thức ngoài.',
        'Yêu cầu một căn cứ tóm tắt ngắn, không yêu cầu/lưu suy luận dài. Chỉ nhãn cuối chấm điểm, không suy nhãn từ giải thích.',
        'Runner không thêm cột năm, tên nhân vật, ID hoặc gold vào prompt. Giữ tên riêng/ngữ nghĩa vốn có trong câu.',
        'Che mọi chữ số Unicode và thế kỷ La Mã như các run Qwen toàn dữ liệu trước; mạnh hơn regex 3–4 chữ số PhoBERT gốc.',
        'Năm chỉ kiểm tra eligibility, rồi tạo gold sau khi decoder trả dự đoán. Raw generation không tiếp cận năm/gold.','',
        '## Dữ liệu','',
        f"Cột nguồn: `{info['columns']}`; Score không dùng. Dòng nguồn {info['cleaning_counts']['source_rows']:,}; giữ {info['n_events']:,} sự kiện, {info['n_persons']:,} nhân vật.",
        f"Cleaning đầy đủ: `{json.dumps(info['cleaning_counts'],ensure_ascii=False)}`. Nếu thiếu trường invalid_rows thì số dòng không hợp lệ là 0.",
        f"{info['n_persons_with_pairs']:,} người có cặp hợp lệ, {info['n_pairs']:,} cặp không hướng khác năm, hướng A/B theo seed độc lập năm; không cap/cắt input.",
        'Loại trùng nhân vật/năm/nội dung đã che, cặp cùng năm, cặp khác năm nhưng nội dung đã che giống nhau. Người không có cặp được ghi riêng.',
        f"SHA256 nguồn trước/sau: `{info['source_sha256']}`. Audit xác nhận mọi sự kiện và cặp A/B khớp zero-shot.",'',
        '## JSON, lỗi và mẫu số','',
        'Free greedy JSON generation với KV cache, không grammar hoặc ép token nhãn. max_new_tokens=96; repetition_penalty=1.1 kế thừa snapshot. do_sample=False, num_beams=1; temperature/top_p/top_k bị bỏ qua.',
        'Tham số thực tế trong generation_parameters.json. Đây là khác biệt decoding ngoài thay đổi prompt so với greedy chọn nhãn của các run trước; không quy mọi thay đổi metric riêng cho CoT.',
        'Parser nhận toàn bộ JSON đúng hai trường explanation/label, label thuộc ba nhãn và explanation là chuỗi không trống. Từ chối fences/text thừa/duplicate keys/missing fields; không sửa JSON.',
        'Một JSON chỉ có label vẫn bị lỗi schema đã chốt, không được dùng làm nhãn. Raw luôn giữ để phân biệt lỗi này với JSON sai cú pháp. Không chấm nội dung giải thích như nhãn.',
        'Nhãn trống là không có dự đoán khi parse/inference lỗi, không phải UNCERTAIN. UNCERTAIN chỉ đếm khi JSON hợp lệ trả đúng nhãn này.',
        'Chỉ dẫn một câu ngắn không bảo đảm model tuân thủ ở mọi đầu ra; không tự cắt hay viết lại giải thích. Hit generation cap có thể để lại JSON dở, hoặc JSON đã hoàn chỉnh chưa phát EOS; parse và truncation lưu riêng.','',
        '| Chỉ số | Giá trị |','|---|---:|',
        f"| Cặp A/B rõ | {m['n_clear_predictions']:,} |",f"| JSON đúng schema | {m['valid_json']:,} |",
        f"| Coverage A/B rõ | {pct(m['coverage_clear'])} |",
        f"| Accuracy trên A/B rõ | {pct(m['pairwise_accuracy_clear'])} |",
        f"| Macro-F1 trên A/B rõ | {show(m['macro_f1_clear'])} |",
        f"| Accuracy JSON hợp lệ, UNCERTAIN tính abstention | {pct(m['pairwise_accuracy_valid_json'])} |",
        f"| Macro-F1 JSON hợp lệ | {show(m['macro_f1_valid_json'])} |",
        f"| Accuracy toàn bộ yêu cầu | {pct(m['pairwise_accuracy_all'])} |",f"| Macro-F1 toàn bộ yêu cầu | {show(m['macro_f1_all'])} |",
        f"| UNCERTAIN hợp lệ | {m['uncertain']:,} |",f"| Lỗi parse/schema | {m['invalid']:,} |",
        f"| Lỗi inference | {m['errors']:,} |",f"| Vượt context | {m['context_overflows']:,} |",
        f"| Hit output token cap | {m['truncated_outputs']:,} |",
        f"| Người đủ điều kiện xếp hạng | {m['n_evaluated_persons']:,}/{info['n_persons_with_pairs']:,} |",
        f"| Kendall tau-b trung bình | {show(m['kendall_tau_b_mean'])} |",f"| Tau cặp khác năm | {show(m['kendall_tau_comparable_mean'])} |",
        f"| Exact-match danh sách | {pct(m['exact_match'])} ({m['exact_match_count']:,} người) |",'',
        'Accuracy/F1 rõ loại abstention và lỗi; luôn đọc cùng coverage. Hai metric phụ tính thiếu dự đoán/abstention theo mẫu số công bố, không gán nhãn thay thế vào bản ghi.',
        'Macro-F1 lấy trên hai lớp thứ tự A/B. Không có gold UNCERTAIN vì đã loại cặp cùng năm; UNCERTAIN hợp lệ được đếm riêng và tính false negative trong F1 phụ.',
        'Chỉ người có mọi cặp JSON hợp lệ mới tính thứ tự; UNCERTAIN hợp lệ 0,5 điểm mỗi bên; tổng thắng cặp, hòa điểm seed độc lập năm. Tau-b giữ gold ties, exact-match cho phép mọi hoán vị cùng năm.',
        'Không so trực tiếp tau/exact toàn từng run khi tập người đủ điều kiện khác nhau. ranking_common_subset.csv đối chiếu trên giao cùng tập người đủ điều kiện của cả ba run, kèm mẫu số; nếu giao rỗng để null.',
        f"Confusion matrix A/B rõ, hàng/cột theo `{m['class_order']}`: `{m['confusion_matrix_clear']}`.",
        f"Nhóm lỗi parse trong audit: `{audit['parse_reasons']}`.",'',
        f"Chẩn đoán đầu ra, không thay nhãn/metric: `{audit.get('generation_quality_diagnostics',{})}`. Đếm câu theo dấu chấm là heuristic, đếm độ dài theo đơn vị cách nhau bởi khoảng trắng; không phải đánh giá đúng/sai nội dung.",
        'Nếu model xuất label trước explanation thì đó là vi phạm thứ tự trường được yêu cầu; không tuyên bố model đã suy luận nhân quả trước nhãn. Chỉ dẫn không dùng kiến thức ngoài không bảo đảm model tuân thủ; raw output được giữ để kiểm tra. Không tự sửa lời giải hay suy đoán thay model.',
        '## Kiểm chứng và đầu ra','',
        f"Audit `{audit_path.name}` đã đạt: {audit['protected_files_checked']} file hiện hữu giữ nguyên hash, không có file mới ngoài CoT/; JSON/label/CSV/DB/metric/thứ tự và input đối chiếu độc lập.",
        'Bốn unit test đã đạt, bao gồm nhãn trống khi lỗi, resume, coverage xếp hạng và toàn bộ cặp đúng một lần khi gom token. CUDA Graph probe khớp output nhưng chậm hơn, chỉ dùng để đo, không áp dụng cho dữ liệu đánh giá.',
        'Tạm dừng sau 10.496 cặp để đo GPU riêng rồi resume cùng run; không ghi đè kết quả. Đã thử batch512 rồi trở về256 vì không cải thiện. Mọi thay đổi chỉ là tài nguyên, không chọn prompt theo kết quả.',
        'Sau 29.440 cặp đã commit, tạm dừng để thêm lịch exact-token buckets rồi resume cùng run. token_schedule chỉ lưu pair_id/độ dài prompt, không dùng năm/gold và không sửa bảng events/pairs; mỗi batch cùng độ dài token. token_buckets*.json ghi fingerprint/phân bố lịch mới; data_info.json giữ lịch khởi tạo lịch sử. Tất cả cặp đều giữ lại.',
        'Sau lịch token đã thử batch 512, dùng 384 rồi về 256 khi VRAM tổng quan sát khoảng 7,2/8 GiB. Batch thực tế trong progress.jsonl/runtime_control.json, không ghi đè config khởi tạo. Prompt và mọi tham số generation/parser không đổi.',
        'Ở cuối run đã tạm giảm batch 256 xuống 128 do batch chậm, sau đó trở lại 256 theo yêu cầu người dùng; resource_adjustment_*.json lưu thời điểm và cấu hình trước/sau. Đây chỉ là thay đổi tài nguyên, không chạy lại hoặc chọn lại dự đoán đã lưu.',
        '',
        '- predictions.csv / predictions.sqlite3: đủ cặp với ID/source rows, predicted/gold, explanation, raw output, parse/error và token/time.',
        '- metrics.json / persons.jsonl / completion.json: metric, thứ tự/coverage và xác nhận hoàn tất.',
        '- summary.csv / comparison.csv / ranking_common_subset.csv: bảng xuất tổng hợp và so sánh có mẫu số.',
        '- config.json / prompt.json / generation_parameters.json / data_info.json / model_provenance.json / attempts/ / progress.jsonl.',
        '- Code mới chỉ trong CoT/: run.py, inference.py, storage.py, batching.py, test_cot.py, benchmark.py, graph_probe.py, uniform_probe.py, verify_completed.py, report.py, README.md, .gitignore, audit và các thư mục run/probe.',
        'Lệnh tạo mới/resume/verify trong README riêng; không chạy lại --out đã hoàn tất, không sửa pipeline/data/checkpoint hiện hữu.'
    ]
    with (run/'REPORT.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
    print(run/'REPORT.md')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',type=Path,required=True);ap.add_argument('--audit',type=Path,required=True)
    args=ap.parse_args();publish(args.run,args.audit)
