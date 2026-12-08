# Báo cáo triển khai — 22/10/2026

Ghi chú sau khi sắp xếp thư mục theo yêu cầu: PhoBERT chuyển sang `model/phobert/`,
Qwen sang `model/qwen/`; các đường dẫn dưới đây đã cập nhật. Xác nhận giữ nguyên file
trong báo cáo mô tả giai đoạn triển khai trước khi chuyển. Bảng ánh xạ và hash sau
chuyển nằm trong `model/layout_migration_20261022.json`.

Toàn bộ phần bổ sung nằm trong `model/experiments/`. Không sửa README gốc, pipeline
PhoBERT gốc, script xử lý dữ liệu, dữ liệu, checkpoint hoặc kết quả trước đó.
Kiểm tra SHA-256 sau triển khai xác nhận **90/90 file hiện hữu giữ nguyên**, không
có file mới ngoài thư mục thí nghiệm. Xem `runs/audit_20261022/audit.json`.
Các trạng thái Git có sẵn (5 script gốc bị đánh dấu xóa; hai thư mục chưa được theo dõi)
được ghi trong `inventory_before.json`; không khôi phục hay thay đổi chúng.

## File mới

| File | Chức năng |
|---|---|
| `run.py` | CLI prepare/doctor/train/predict/prompt/finetune/evaluate/aggregate |
| `common.py` | Che số, schema, parser JSON, seed, hash, cache và bảo vệ output |
| `prepare.py` | Làm sạch, split nhân vật, cặp và timeline, manifest/checksum |
| `bilstm.py` | BiLSTM pairwise, vocabulary train-only, checkpoint tốt nhất bằng validation |
| `phobert.py` | Adapter gọi code gốc với đường dẫn mới; phân biệt legacy reference |
| `llm.py` | Qwen/Llama zero/few/CoT; completion-only full/LoRA/QLoRA |
| `evaluate.py` | Chấm điểm chung và tổng hợp CSV/JSON |
| `audit.py` | Kiểm tra file cũ so với inventory |
| `test_experiments.py` | Kiểm thử chống rò rỉ, tái lập, parser, metric và API tokenizer |
| `requirements.txt` | Phụ thuộc cho môi trường thí nghiệm riêng |
| `.gitignore` | Loại runs/checkpoints/cache khỏi Git |
| `README.md` | Sơ đồ, chính sách dữ liệu, cấu hình và lệnh từng giai đoạn |
| `inventory_before.json` | Danh mục/hash/trạng thái Git trước khi bổ sung |
| `IMPLEMENTATION_REPORT.md` | Báo cáo này |

Các artifact mới nằm dưới `runs/`: dữ liệu chuẩn bị, môi trường, checkpoints thử,
predictions, metrics, bảng tổng hợp và audit. Các lần chạy thử trước được giữ nguyên;
artifact cuối để đọc được chỉ rõ bên dưới.

## Quy trình có sẵn đã kiểm tra (chỉ đọc)

- `data_downloading.py` lấy URL Wikipedia; `data_processing.py` chuẩn hóa danh sách URL;
  `data_extracting.py` lấy nội dung; `data_filtering.py` lọc thành `data.csv`.
- `data_merging.py` gộp các đợt lọc nếu cần; không bắt buộc cho một lượt pipeline đơn.
- `data_filtering_ai.py`: sample → label qua API → train classifier sự kiện PhoBERT →
  predict `data_ai.csv` → review. Checkpoint `data process/phobert_event_model/`
  là bộ lọc sự kiện, không dùng nhầm làm model pairwise ordering.
- `model/phobert/order_events.py`: prepare → train PhoBERT pairwise → eval/sort;
  split train/val cũ tại `pairs_train.csv`, `pairs_val.csv`, `val_persons.txt`.
  `order_model/` gồm model cuối và bốn checkpoint, kèm optimizer/trainer states.
- `model/phobert/report_epochs.py` đọc trainer_state và ghi báo cáo bốn epoch, đồ thị/kết quả;
  không chạy lại vì có đường dẫn đầu ra cố định.
- Các CSV nguồn/trung gian, cache Wikidata, báo cáo PDF, ảnh, kết quả epoch và toàn bộ
  checkpoint/tokenizer đã có được liệt kê từng file trong inventory, kèm kích thước/hash.

## Môi trường đã kiểm tra

- Windows, Python 3.14.8; GPU NVIDIA GeForce RTX 4060 Laptop 8 GiB.
- Lúc kiểm tra: VRAM trống khoảng 6,94 GiB, ổ C còn khoảng 166 GiB.
- torch `2.15.0.dev20260907+cu126`, transformers `5.19.0`, datasets `5.1.0`,
  accelerate `1.15.0`; có numpy/pandas/scikit-learn/scipy.
- **Thiếu peft và bitsandbytes**. Chưa cài thêm bất kỳ thư viện nào.
- Chưa chọn/cung cấp snapshot hoặc model ID Qwen/Llama; chưa tải weights các model này.
  Chưa chạy prompting thực tế hoặc full/LoRA/QLoRA. Chỉ có kiểm thử hợp đồng dữ liệu,
  completion masking, chat template với tokenizer thực cài sẵn và chốt an toàn trước train.
- Năm kiểm thử hợp đồng đã qua; 9 file Python mới kiểm tra cú pháp thành công.
- Chưa huấn luyện PhoBERT mới trên split mới. Adapter inference đã chạy được với checkpoint cũ;
  adapter train đã triển khai nhưng chưa được kiểm chứng bằng một đợt train thực tế.

## Dữ liệu chính đã chuẩn bị

Nguồn: 160.644 dòng, bốn cột `Nhân vật`, `Năm`, `Sự kiện`, `Score`; chỉ dùng ba cột đầu.
Dataset toàn văn đã che số: `runs/dataset_v1/`, seed 42, tối đa 12 sự kiện/người.

| Split | Nhân vật | Sự kiện | Cặp |
|---|---:|---:|---:|
| Train | 10.790 | 78.943 | 285.646 |
| Validation | 2.312 | 16.812 | 60.725 |
| Test | 2.312 | 16.979 | 61.376 |

Manifest ghi 45.610 dòng cùng năm bị loại, 1.161 dòng có câu trùng giữa nhân vật,
28 dòng trùng/xung đột nội dung trong nhân vật, 1.098 sự kiện vượt giới hạn timeline,
13 nhân vật không đủ hai năm sau làm sạch. Không phát hiện dòng thiếu/invalid trong
bước kiểm tra này (Counter không ghi khóa có giá trị 0).
Không có thực nghiệm model nào được chấm trên test chính này trong phiên triển khai.

`--max-event-chars` là lựa chọn để chuẩn bị **một dataset mới** dùng cùng tiền tố cho
tất cả mô hình nếu muốn tránh giới hạn 256 token của PhoBERT. Dataset v1 đã lưu không
bị sửa. Khi train gặp overflow thì dừng; khi predict thì tính lỗi trên mẫu số chung.
Không tự cắt token riêng cho từng mô hình trong mã cuối.

## Kết quả chạy thử kỹ thuật

Dataset riêng: `runs/smoke_dataset/`, 80 nhân vật, tối đa 6 sự kiện/người,
train/validation/test = 56/12/12 nhân vật và 684/147/157 cặp.
Đây **không phải bảng benchmark chính thức** và không dùng để chọn cấu hình theo test.

| Cấu hình | Accuracy | Macro-F1 | Kendall tau | Exact-match | Lỗi/thiếu |
|---|---:|---:|---:|---:|---:|
| BiLSTM, một epoch | 0,5860 | 0,5724 | 0,1444 | 0/12 | 0/157 |
| PhoBERT checkpoint cũ, chỉ tham chiếu | 0,7452 | 0,7414 | 0,5278 | 1/12 | 0/157 |

BiLSTM dùng seed=42, embedding=32, hidden=32, dropout=0,2, lr=0,001, batch=16,
max-length=512; vocabulary từ train. Validation accuracy=0,4898 ở epoch duy nhất.
Một lần thử trước dùng max-length=128 có 9 cặp train quá dài; lần chạy cuối tăng giới hạn
dựa trên độ dài **train**, kiểm tra overflow trước train và không cắt câu. Các kết quả
cũ vẫn được giữ nguyên nhưng không dùng trong bảng này.

PhoBERT dùng `model/phobert/order_model` và chỉ đánh dấu `reference_only=true`: checkpoint có
thể đã học những nhân vật test mới. **Không kết luận PhoBERT tốt hơn từ bảng này.**
Không có parse error, context overflow hoặc missing prediction trong hai lần suy luận cuối.

Artifact cuối:

- BiLSTM train: `runs/smoke_bilstm_train_v2/`.
- BiLSTM predictions: `runs/smoke_bilstm_predict_final/`.
- BiLSTM metrics: `runs/smoke_bilstm_metrics_final/metrics.json`.
- PhoBERT predictions: `../phobert/runs/smoke_phobert_reference_v2/`.
- PhoBERT metrics: `../phobert/runs/smoke_phobert_metrics_v2/metrics.json`.
- Bảng CSV/JSON: `runs/smoke_comparison/results.csv` và `results.json`.
- Môi trường: `runs/environment_20261022/environment.json`.

## Tái lập lần thử cuối (tên output mới)

```powershell
$E = 'model/experiments/run.py'
$S = 'model/experiments/runs/smoke_dataset'
python -B -X utf8 $E bilstm-train --dataset $S --epochs 1 --embedding-dim 32 --hidden-size 32 --max-length 512 --out model/experiments/runs/reproduce_bilstm_train
python -B -X utf8 $E bilstm-predict --dataset $S --checkpoint model/experiments/runs/reproduce_bilstm_train --out model/experiments/runs/reproduce_bilstm_predict
python -B -X utf8 $E evaluate --dataset $S --predictions model/experiments/runs/reproduce_bilstm_predict/predictions.jsonl --out model/experiments/runs/reproduce_bilstm_metrics
```

Để so sánh chính thức, chọn model ID/snapshot Qwen/Llama phù hợp GPU và quyền truy cập,
chuẩn bị môi trường PEFT/bitsandbytes nếu cần, dùng cùng dataset cho mọi runner và huấn
luyện lại PhoBERT qua adapter. Các lệnh đầy đủ cho từng giai đoạn nằm trong README riêng.
Không có kết quả giả định cho các mô hình chưa chạy.
