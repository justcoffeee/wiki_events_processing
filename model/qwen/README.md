# Qwen zero-shot chạy thử — 22/10/2026

Toàn bộ run và cache Qwen đã chuyển sang `model/qwen/runs/`. Mã LLM dùng chung vẫn
ở `model/experiments/llm.py`. Config/provenance/metrics giữ nguyên byte và lưu đường
dẫn lịch sử; bảng ánh xạ vị trí mới ở `model/layout_migration_20261022.json`.

Đã chạy suy luận thực tế trên GPU, không fine-tune và không sửa mã nguồn.
Không sửa dữ liệu, checkpoint, cấu hình hoặc kết quả cũ; tất cả đầu ra là file mới.

## Model và cấu hình

- Model: [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct).
- Commit tải thực tế: `7ae557604adf67be50417f59c2c2f167def9a775`.
- GPU RTX 4060 Laptop 8 GiB, weights bfloat16, không lượng tử hóa.
- Zero-shot, seed 42, greedy decoding (`do_sample=False`), max input + output 2048 token,
  tối đa 64 token sinh mới. Không có few-shot demonstrations hoặc dữ liệu fine-tune.
- Prompt và parser giữ nguyên từ pipeline đã triển khai. Không thay đổi cấu hình sau khi
  xem kết quả test. Đây là lần kiểm tra kỹ thuật, không chọn cấu hình bằng test.
- Dataset `runs/smoke_dataset/`, đúng 157 cặp/12 nhân vật của hai baseline đã chạy trước;
  cùng nội dung đã che số, nhãn và thuật toán ghép thứ tự. Không chạy test chính 61.376 cặp.
- SHA-256 manifest: `9e527fcb7bd938757b9f375c555452a8906d228eae44a32f05c4811caa306f12`.

## Kết quả thực tế

| Chỉ số | Giá trị |
|---|---:|
| Số cặp / nhân vật | 157 / 12 |
| Dự đoán đúng | 48 |
| Pairwise accuracy, gồm cả lỗi/abstention | 0,305732 |
| Macro-F1 | 0,280702 |
| Kendall tau trung bình | 0,105556 |
| Exact-match | 0/12 |
| Lỗi parse JSON/nhãn | 70 |
| UNCERTAIN hợp lệ | 1 |
| Tổng lỗi hoặc không kết luận | 71 |
| Lỗi inference / overflow / missing | 0 / 0 / 0 |

86 đầu ra JSON hợp lệ có nhãn xác định đều là `A_BEFORE_B`; không có dự đoán
`B_BEFORE_A`. Nhãn thật có 85 cặp A-trước-B và 72 cặp B-trước-A. Như vậy bản 0.5B
với prompt/cấu hình này vừa khó tuân thủ JSON vừa có thiên lệch vị trí rõ rệt.
Một số đầu ra sai JSON sao chép thêm nội dung sự kiện và kết thúc giữa chừng.
Không suy rộng kết quả này thành kết luận về mọi kích thước Qwen hoặc mọi prompt.

Tất cả 71 cặp lỗi/không kết luận được tính vào mẫu số accuracy và false negative trong
macro-F1. Khi ghép thứ tự, mỗi sự kiện trong cặp abstention nhận 0,5 điểm theo quy tắc
chung của evaluator; cả 12 nhân vật đều có ít nhất một cặp không kết luận được.

| Cấu hình chạy thử | Accuracy | Macro-F1 | Tau | Exact-match |
|---|---:|---:|---:|---:|
| BiLSTM, một epoch | 0,5860 | 0,5724 | 0,1444 | 0/12 |
| PhoBERT cũ, chỉ tham chiếu | 0,7452 | 0,7414 | 0,5278 | 1/12 |
| Qwen2.5-0.5B, zero-shot | 0,3057 | 0,2807 | 0,1056 | 0/12 |

PhoBERT cũ có thể đã học nhân vật trong test mới nên không phải đối chứng tổng quát hóa
không rò rỉ. Bảng này chỉ xác nhận ba runner chạy được trên cùng bộ thử nhỏ.
Nếu thử model/prompt tiếp theo, lựa chọn bằng validation trước khi đánh giá test.

## Artifact mới

- `runs/qwen05b_zero_shot_smoke_01/`: lần đầu thất bại trước inference do sandbox không
  phân giải được huggingface.co; có `failure_status.json`, không có kết quả dự đoán.
- `runs/qwen05b_zero_shot_smoke_02/`: lần chạy hoàn tất sau khi quyền mạng được cấp;
  gồm config, 157 predictions, cache weights/tokenizer, ước tính tài nguyên và provenance.
- `runs/qwen05b_zero_shot_smoke_metrics_01/`: `metrics.json` và `persons.jsonl`.
- `../experiments/runs/smoke_comparison_with_qwen_01/`: bảng `results.csv`/`results.json` có ba model.
- `../experiments/runs/audit_qwen_20261022/audit.json`: 90/90 file gốc không đổi, không có file mới ngoài
  `model/experiments/`. Các run, báo cáo và mã từ lượt triển khai trước cũng không sửa.

`resolved_model.json` của Transformers trả commit null. File bổ sung `provenance.json`
ghi commit đọc từ HF cache ref và SHA-256 weights thực tế; không ghi đè metadata đã có.
Weights đã tải nằm trong thư mục run mới, không cần tải lại khi dùng snapshot local.

## Tái lập không cần tải lại

Từ thư mục gốc repo, dùng **tên output mới**:

```powershell
$E = 'model/experiments/run.py'
$D = 'model/experiments/runs/smoke_dataset'
$Q = 'model/qwen/runs/qwen05b_zero_shot_smoke_02/cache/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775'
python -B -X utf8 $E prompt --dataset $D --family qwen --model-id $Q --method zero-shot --seed 42 --split test --max-length 2048 --max-new-tokens 64 --dtype bfloat16 --out model/qwen/runs/qwen05b_reproduce_01
python -B -X utf8 $E evaluate --dataset $D --predictions model/qwen/runs/qwen05b_reproduce_01/predictions.jsonl --split test --out model/qwen/runs/qwen05b_reproduce_metrics_01
```

Để tải trên máy khác, thay `$Q` bằng HF model ID và thêm
`--allow-download --revision 7ae557604adf67be50417f59c2c2f167def9a775`.
Không cần PEFT/bitsandbytes cho lần chạy inference bfloat16 này.
