# Mô hình sắp xếp sự kiện

```text
model/
├── phobert/                 # Pipeline, checkpoint, dữ liệu pairwise và báo cáo PhoBERT cũ
│   ├── order_events.py
│   ├── order_model/
│   ├── report_epochs.py
│   └── runs/                # Các lần thử PhoBERT qua adapter
├── qwen/
│   ├── README.md            # Báo cáo Qwen 0.5B zero-shot và lệnh tái lập
│   └── runs/                # Cache weights/tokenizer, dự đoán và metrics Qwen
└── experiments/
    ├── run.py               # CLI dùng chung cho tất cả mô hình
    ├── bilstm.py / llm.py   # Runner BiLSTM và Qwen/Llama
    ├── phobert.py           # Adapter gọi phobert/order_events.py
    └── runs/                # Split dùng chung, BiLSTM, bảng so sánh và audit
```

- [PhoBERT](phobert/README.md)
- [Qwen: kết quả chạy thử và tái lập bằng model local](qwen/README.md)
- [Quy trình thực nghiệm: chuẩn bị, huấn luyện, suy luận và đánh giá](experiments/README.md)

Chạy từ gốc repo:

```powershell
python -B -X utf8 model/experiments/run.py phobert-predict --dataset model/experiments/runs/smoke_dataset --checkpoint model/phobert/order_model --reference-only --out model/phobert/runs/reference_new
python -B -X utf8 model/experiments/run.py evaluate --dataset model/experiments/runs/smoke_dataset --predictions model/qwen/runs/qwen05b_zero_shot_smoke_02/predictions.jsonl --out model/qwen/runs/metrics_new
```

Mỗi `--out` phải là thư mục chưa tồn tại dưới `model/phobert/runs/`,
`model/qwen/runs/` hoặc `model/experiments/runs/`. Không ghi đè kết quả cũ.
Dữ liệu gốc vẫn ở `data process/`; bộ lọc sự kiện PhoBERT thuộc pipeline xử lý dữ liệu
trong thư mục đó được giữ nguyên.

Đợt sắp xếp thư mục ngày 22/10/2026 chỉ thay đường dẫn cần thiết trong script/tài liệu.
Checkpoint, dữ liệu split, predictions, metrics và cấu hình lịch sử giữ nguyên byte.
Đường dẫn lưu trong config/provenance/metrics cũ phản ánh vị trí lúc chạy;
`layout_migration_20261022.json` ánh xạ vị trí cũ sang mới và lưu hash trước/sau.
Các báo cáo audit trước đợt sắp xếp cũng được giữ nguyên như bằng chứng lịch sử.
