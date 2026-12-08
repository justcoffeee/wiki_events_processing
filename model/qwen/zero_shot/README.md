# Qwen zero-shot trên toàn bộ dữ liệu

Mã và mọi đầu ra mới nằm trong `model/Qwen/zero_shot/`. Trên Windows, `Qwen` và `qwen`
là cùng thư mục hiện có; không đổi tên hay sửa các run Qwen trước đó.
Pipeline PhoBERT đã chuyển sang `model/phobert/order_events.py`, không còn file ở
`model/order_events.py`. Runner này đọc dữ liệu gốc, không gọi các lệnh prepare/train cũ.

## Phạm vi

Đọc toàn bộ `data process/data_ai.csv`, kiểm tra `Nhân vật`, `Năm`, `Sự kiện`; bỏ qua
`Score`. Không giới hạn số người, sự kiện hay cặp, không fine-tune, không demonstrations,
không CoT. Đây là inference trên toàn bộ dữ liệu nguồn, **không phải test holdout độc lập**.

- Che toàn bộ chữ số Unicode, số thập phân/ngày/tháng/tuổi và thế kỷ La Mã thành `<mask>`;
  cùng quy tắc mạnh hơn regex 3–4 chữ số trong PhoBERT gốc, nhất quán với baseline LSTM mới.
  Giữ gợi ý ngữ nghĩa còn lại trong câu (không xóa “đầu tiên”, “sau đó” hay mọi số viết bằng chữ).
- Loại dòng thiếu dữ liệu/năm không nguyên/nội dung rỗng, trùng cùng người/năm/text đã che.
- Giữ các sự kiện khác nội dung có cùng năm, nhưng không tạo cặp thứ tự cho chúng.
- Sinh mọi cặp khác năm trong một người, mỗi cặp không hướng đúng **một lần**; không
  nhân đôi A/B như khi train BiLSTM. Đảo A/B bằng hash seed/record ID độc lập nhãn.
- Bỏ cặp hai câu giống hệt sau che dù khác năm; không có thông tin phân biệt để suy luận.
- Năm cần để kiểm tra cặp có khác năm. Không tạo gold label trong bước chuẩn bị;
  chỉ so sánh năm tạo gold **sau khi nhận dự đoán**. Decoder chỉ nhận hai chuỗi đã che.
  Tên người, năm, event ID, record ID và nhãn đúng không vào prompt.
- Tất cả nhân vật đều được thống kê. Người không có cặp hợp lệ được ghi lý do, không
  cộng vào mẫu số metric danh sách một cách tùy tiện.

## Model và nhãn cố định

Mặc định dùng cache local `Qwen/Qwen2.5-0.5B-Instruct`, commit
`7ae557604adf67be50417f59c2c2f167def9a775`, bfloat16, GPU CUDA. Không tải lại model,
không PEFT/bitsandbytes, không optimizer. Hash weights, phiên bản và tài nguyên được lưu.

Prompt zero-shot lưu trong `prompt.json`; output chỉ một trong:
`A_BEFORE_B`, `B_BEFORE_A`, `UNCERTAIN`. Không output JSON và không giải thích.

Giải mã greedy được **ràng buộc bởi grammar ba nhãn**. Với tokenizer này ba nhãn có
first token khác nhau (A=32, B=33, UNC=12633). Chọn argmax logits trong ba token đầu;
phần hậu tố của nhãn đã chọn là continuation duy nhất hợp lệ, được hoàn tất cố định.
Đây là shortcut chính xác của greedy finite-label trie, không phải lấy nhãn từ gold
hoặc gọi classifier đã fine-tune. Không thực thi lại các bước decoder có token đã bị
grammar ép duy nhất. Không diễn giải các first-token logits như xác suất cả chuỗi nhãn.
Kết quả này khác chế độ sinh JSON tự do của lần chạy smoke trước.

Cache KV system prefix dùng chung giúp tránh prefill lặp lại. Kiểm tra bằng câu giả
không nhãn so với full forward trước mỗi attempt; kiểm thử CPU với Qwen tiny ngẫu nhiên
đối chiếu cache/padding. Không dùng kết quả test để chọn prompt/tham số.

## Chunk, tiến độ, tiếp tục

```powershell
python -B -X utf8 -m unittest discover -s model/Qwen/zero_shot -p test_zero_shot.py -v
python -B -X utf8 model/Qwen/zero_shot/run.py --data 'data process/data_ai.csv' --seed 42 --batch-size 128 --out model/Qwen/zero_shot/runs/all_data_20261022_01
# Nếu bị gián đoạn, nối tiếp chính run này, không ghi lại các dự đoán đã commit:
python -B -X utf8 model/Qwen/zero_shot/run.py --resume model/Qwen/zero_shot/runs/all_data_20261022_01
```

Run mới phải chưa tồn tại. `--resume` chỉ nối thêm các cặp chưa có trong SQLite;
source hash và prompt được kiểm tra. Mỗi pair_id là primary key, cặp không hướng
cũng unique; không đếm lặp. Mỗi batch được commit giao dịch. SQLite khóa exclusive
ngăn hai runner ghi cùng run. Không xóa/ghi đè dự đoán hay config lịch sử.

Xếp lịch theo tổng độ dài ký tự đã che để giảm padding, giữ toàn bộ cặp. Batch mặc
định 128; khi CUDA OOM thì chia batch trong bộ nhớ và thử lại. Nếu ngay một cặp vẫn
OOM, dừng và lưu lỗi/command resume. Không cắt input; vượt context thì ghi UNCERTAIN
với `context_overflow`, parse_status=not_generated. Không giả định đó là câu trả lời model.

Trên Windows/WDDM, batch có độ dài thay đổi có thể làm bộ nhớ cache CUDA bị phân
mảnh và giảm tốc. Runner giải phóng các block cache không hoạt động mỗi 8 batch
(`--cuda-cache-clear-every 8`); không xóa weights hoặc KV prefix còn dùng. Có thể
đổi batch size khi resume, ví dụ `--batch-size 256`, và giá trị thực tế được ghi
trong `attempts/*/runtime.json`. Mỗi attempt lưu riêng snapshot/hash code đang chạy.
`progress.json` cũng ghi CUDA allocated/reserved/peak GiB.

Có thể đổi tài nguyên ngay khi runner đang chạy bằng `runtime_control.json` trong
thư mục run, ví dụ `{"batch_size":256,"cuda_cache_clear_every":128,"cuda_cache_budget_gib":4.0}`.
Runner đọc lại mỗi batch, ghi thay đổi vào log, không khởi động lại hoặc dự đoán lại
các cặp đã commit. File này chỉ chấp nhận ba tham số tài nguyên trên. Ngưỡng cache
là ngưỡng dọn các block không hoạt động, không phải giới hạn cứng tổng VRAM của tiến
trình. Khi resume có thể dùng `--cuda-cache-clear-every 128 --cuda-cache-budget-gib 4`;
file runtime control nếu có sẽ được áp dụng tiếp. Timing từng công đoạn được lưu
trong `progress.json` để phân biệt thời gian khởi động và tốc độ inference.

`benchmark.py --batches 128 256 512` chỉ dùng câu giả lập để đo tốc độ/VRAM; không đọc
nhãn hay dữ liệu đánh giá. Kết quả benchmark nằm dưới `benchmarks/` với timestamp.

`progress.json` là cache tiến độ cập nhật; `progress.jsonl` là log nối thêm. Khi resume,
SQLite mới là nguồn số cặp đã xong. `attempts/` lưu môi trường, lệnh chạy và lỗi từng
lượt. Chỉ có `completion.json` mới xác nhận xong đủ mọi cặp.
Các file CSV/JSONL tổng kết được xuất ra file tạm riêng rồi mới công bố tên cuối;
metric được ghi sau khi kiểm tra đủ số dòng CSV. Không coi một file export dở là hoàn tất.

## Đầu ra và metric

- `predictions.sqlite3`: toàn bộ sự kiện/cặp/dự đoán; nhãn đúng tính sau inference.
- `predictions.csv`: xuất khi xong, mỗi cặp một dòng, event/source record IDs, predicted,
  gold, raw canonical label, parse status, error, first-token logits và timestamp.
- `data_info.json`, `config.json`, `prompt.json`, `model_provenance.json`, source snapshot/hash.
- `metrics.json`, `persons.jsonl`: metric và thứ tự dự đoán của mỗi người.
- `progress.json`, `progress.jsonl`, `attempts/`, `completion.json`.

Accuracy/macro-F1 chính tính trên dự đoán A/B rõ ràng, báo mẫu số và coverage; UNCERTAIN,
lỗi và parse invalid được đếm riêng. Báo thêm accuracy trên toàn bộ cặp và macro-F1
coi abstention là false negative, tránh hiểu nhầm do bỏ các mẫu khó.

Ghép thứ tự bằng hard pair wins, uncertain cho mỗi sự kiện 0,5 điểm. Hòa điểm dùng
thứ tự ID đã xáo có seed, độc lập năm. Kendall tau-b tính với năm thật có ties; do
gold ties nhưng output là hoán vị đầy đủ, tau-b có thể <1 ngay cả khi các nhóm năm đã
đúng. Báo thêm `(concordant-discordant)/(cặp khác năm)` để thấy mức đúng trên thứ tự
có thể phân biệt. Exact-match chấp nhận mọi thứ tự bên trong cùng một năm. Không loại
người có UNCERTAIN khỏi mẫu số nếu các cặp của người đó đã xử lý đủ.

## Run toàn dữ liệu đã hoàn tất

`runs/all_data_20261022_01/REPORT.md` ghi phương pháp, lệnh, tài nguyên và kết quả
đầy đủ của 796.766 cặp. Xem `metrics.json`, `summary.csv`, `predictions.csv` và
`completion.json` trong cùng run. Audit sau chạy xác nhận 232 file hiện hữu được
bảo vệ không đổi; báo cáo `audit_after_20261023_003236_000509.json`.

Lệnh kiểm tra chỉ đọc kết quả (xuất audit mới):

```powershell
python -B -X utf8 model/Qwen/zero_shot/verify_completed.py --run model/Qwen/zero_shot/runs/all_data_20261022_01 --before model/Qwen/zero_shot/audit_before_20261022_220206.json
```
