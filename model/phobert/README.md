# Model sắp xếp sự kiện (pairwise PhoBERT)

Data chính: `../../data process/data_ai.csv` (160k dòng Nhân vật/Năm/Sự kiện).

Thư mục này chứa pipeline PhoBERT sẵn có, `order_model/`, các cặp train/val,
báo cáo và kết quả cũ; các lần thử qua adapter ở `runs/`. Từ gốc repo, adapter dùng
`--checkpoint model/phobert/order_model` và `--out model/phobert/runs/TEN_MOI`.
Xem [hướng dẫn thí nghiệm chung](../experiments/README.md).

Các lệnh gốc dưới đây chạy từ `model/phobert/`; `prepare`, `train` và
`report_epochs.py` có thể ghi lại đầu ra cố định. Khi thử nghiệm mới, dùng adapter với
thư mục run mới để giữ kết quả đã có.

```bash
py order_events.py prepare [--max-pairs 200000]  # cặp (câu A, câu B) -> A trước B?
py order_events.py train [--epochs 2]           # -> ./order_model (GPU)
py order_events.py eval                         # pairwise acc + Kendall tau
py order_events.py sort --input events.csv [--output ordered.csv]
```

- Mọi số năm trong câu bị che thành `<mask>` nên model không gian lận được.
- Chia train/val theo NGƯỜI (không rò timeline), mỗi người 5-15 sự kiện.
- `sort` nhận CSV cột `Sự kiện` (hoặc JSON list) gồm câu KHÔNG năm, in thứ tự dự đoán.
