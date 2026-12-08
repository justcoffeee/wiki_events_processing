# Llama zero-shot trên toàn bộ dữ liệu

Mã, model tải mới và kết quả của lần này nằm trong
`model/Llama/zero_shot/runs/all_data_20261026_01/`. Dữ liệu nguồn chỉ đọc:
`data process/data_ai.csv`, các cột `Nhân vật`, `Năm`, `Sự kiện`; cột `Score` bỏ qua.
Pipeline PhoBERT chỉ đọc ở `model/phobert/order_events.py` (đã được chuyển khỏi
`model/order_events.py` ở lần sắp xếp thư mục trước).

Model: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`, revision
`fe8a4ea1ffedaf415f4da2f062534de366a451e6`, Llama architecture/chat,
Apache 2.0, công khai trên Hugging Face. Đây là TinyLlama, **không phải checkpoint
Meta Llama 3.2**. Meta Llama 3.2 1B Instruct yêu cầu chấp nhận điều khoản/truy cập
và môi trường chưa có Hugging Face token. TinyLlama 1.1B tập trung tiếng Anh;
chất lượng trên sự kiện tiếng Việt là một giới hạn cần ghi nhớ. Trọng số 2,2 GB
vừa GPU RTX 4060 Laptop 8 GB, tải vào thư mục run riêng. Dùng BF16, CUDA, batch
mặc định 64, seed 42, max 2048 input tokens theo config của model. Không fine-tune,
ví dụ mẫu, CoT, giải thích hoặc epoch.

Giữ nguyên logic làm sạch và đánh giá của zero-shot Qwen trong bản sao `storage.py`
chỉ thuộc thư mục Llama này: che mọi chữ số Unicode, năm/ngày/tuổi/số thập phân và
thế kỷ La Mã thành `<mask>`; giữ tín hiệu ngữ nghĩa. Đây là mask mạnh hơn regex
3–4 chữ số của PhoBERT cũ. Bỏ dòng thiếu người/năm nguyên/nội dung, trùng cùng
người-năm-text đã che; bỏ cặp cùng năm và cặp có cùng text đã che khác năm. Mỗi
cặp khác năm của một người chỉ tạo một lần, A/B được đảo bằng hash seed độc lập
năm. Tên người, ID, năm và gold không vào prompt; năm chỉ dùng kiểm tra tính hợp
lệ trước suy luận rồi tạo gold sau dự đoán. Không giới hạn số người/cặp.

Prompt chỉ chứa system instruction và JSON hai sự kiện `A`, `B` đã che. Model
được ràng buộc giải mã đúng một trong `A_BEFORE_B`, `B_BEFORE_A`, `UNCERTAIN`.
Tokenizer của revision này cho ba nhãn token đầu khác nhau, nên argmax ba token
đầu là greedy exact trong grammar ba nhãn; hậu tố nhãn là continuation duy nhất.
Không sinh lời giải thích. `smoke.py` đối chiếu logits với/không cache prefix trên
câu giả lập trước khi chạy dữ liệu thật.

Chạy từ gốc repo:

```powershell
python -B -X utf8 model/Llama/zero_shot/download_model.py
python -B -X utf8 model/Llama/zero_shot/audit.py before
python -B -X utf8 model/Llama/zero_shot/smoke.py
python -B -X utf8 model/Llama/zero_shot/run.py --data 'data process/data_ai.csv' --seed 42 --batch-size 64 --out model/Llama/zero_shot/runs/all_data_20261026_01

# Chỉ sau khi tiến trình cũ đã dừng:
python -B -X utf8 model/Llama/zero_shot/run.py --resume model/Llama/zero_shot/runs/all_data_20261026_01

# Sau khi có completion.json:
python -B -X utf8 model/Llama/zero_shot/audit.py after
```

Tiến độ ở `progress.json`, log đầy đủ ở `progress.jsonl`, các attempt trong
`attempts/`. Mỗi batch commit vào SQLite; resume bỏ qua pair đã có. Nếu CUDA OOM,
runner tự chia batch và thử lại. Cặp vượt 2048 input tokens được ghi UNCERTAIN
với trạng thái `not_generated/context_overflow`, không giả làm nhãn dự đoán.
`runtime_control.json` cho phép đổi batch size và việc dọn CUDA cache khi đang
chạy, không thay prompt hay dữ liệu. Không dùng model từ Internet trong inference
sau khi đã tải snapshot. Chỉ `completion.json` xác nhận đủ mọi cặp và đã xuất
CSV/metrics; audit sau chạy xác nhận các file hiện hữu ngoài thư mục Llama không đổi.

Xem tiến độ trực tiếp, chỉ đọc (tự cập nhật khi có JSON mới):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File model/Llama/zero_shot/watch_progress.ps1
```

File `progress.json` chứa phần trăm, tốc độ, ETA, UNCERTAIN và lỗi; `progress.jsonl`
giữ tất cả mốc 30 giây. Lệnh monitor tự dừng khi run hoàn tất hoặc lỗi, không tạo
runner thứ hai.

`predictions.csv` chứa ID cặp, source-row IDs, nhãn, gold và parse_status.
`metrics.json` chứa accuracy, macro-F1 (cả điều kiện nhãn rõ và mọi cặp),
Kendall tau-b, exact-match, số nhân vật/cặp/lỗi/UNCERTAIN. Đây là zero-shot
inference trên **toàn bộ dữ liệu nguồn**, không phải test holdout độc lập.
