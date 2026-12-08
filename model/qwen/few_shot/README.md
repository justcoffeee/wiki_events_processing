# Qwen few-shot toàn dữ liệu

Inference, không fine-tune và không CoT. Model mặc định là snapshot local
`Qwen/Qwen2.5-0.5B-Instruct` dùng trong zero-shot; RTX 4060 Laptop 8 GiB.
Model ID/path/revision, batch size, seed, context và số shot đều có CLI.

`model/order_events.py` đã chuyển thành `model/phobert/order_events.py` trong đợt
tổ chức thư mục trước. Pipeline đó chỉ được đọc. Adapter few-shot tái sử dụng
storage, masking, tạo cặp, constrained decoder và metric của `../zero_shot/`
qua import chỉ đọc; chỉ thay shared prefix bằng các lượt user/assistant mẫu.
Giữ cùng tập cặp, hướng A/B seed 42 và schema dự đoán như zero-shot để đối chiếu.
Mọi output mới đều nằm dưới thư mục này.

## Ví dụ riêng và chống rò rỉ

`synthetic_examples.json` là tập ví dụ giả lập viết riêng, cố định trước inference,
không trích từ CSV nguồn, train/validation/test hoặc dự đoán trước đây. Nội dung
chỉ gồm hai câu và nhãn đúng; không có năm, tên nhân vật riêng hay ID trong prompt.
Mặc định `--shots 3` lấy ba ví dụ đầu, nhãn A/B là 2/1. Số lẻ không thể cân bằng
tuyệt đối; đây là mức chênh nhỏ nhất. `--shots 4` cho tỷ lệ 2/2 nếu chạy thí nghiệm
riêng. Không thay ví dụ dựa trên kết quả đánh giá. Mỗi prompt dùng cùng ví dụ,
theo cùng thứ tự. Tập mặc định hỗ trợ 2..6 shot; có thể cung cấp JSON riêng bằng
`--examples-file` với trường `origin` và `examples` cùng schema.

Trước inference, kiểm tra từng câu mẫu đã che số và không trùng bất kỳ câu đánh
giá nào sau masking/casefold; nếu trùng thì dừng, không âm thầm chọn ví dụ khác.
`examples.json` của run lưu nội dung chính xác, hash nguồn, phân bố nhãn và kiểm
tra không trùng. Từ chỉ thời gian bằng chữ và ngữ nghĩa sự kiện vẫn được giữ,
giống run zero-shot; không tuyên bố loại bỏ mọi manh mối ngữ nghĩa về thứ tự.

## Dữ liệu và metric

Đọc toàn bộ `data process/data_ai.csv`, yêu cầu cột `Nhân vật`, `Năm`, `Sự kiện`;
`Score` không dùng. Loại dòng thiếu/không hợp lệ và trùng nhân vật/năm/nội dung đã
che. Với mỗi người, lấy tất cả cặp không hướng khác năm đúng một lần; loại cặp
khác năm mà nội dung đã che giống nhau. Che mọi chữ số Unicode và thế kỷ La Mã
sau “thế kỷ/kỉ”; mạnh hơn regex 3–4 chữ số gốc, nhất quán với zero-shot toàn dữ liệu.
Năm chỉ xác định eligibility; gold được tạo sau khi decoder đã trả dự đoán.
Không có cap hoặc truncation. Vượt context ghi UNCERTAIN/error, không giả là nhãn model.

Đầu ra model là một trong ba nhãn `A_BEFORE_B`, `B_BEFORE_A`, `UNCERTAIN`, giải mã
greedy với grammar ba nhãn. Token đầu phân biệt ba nhãn nên hậu tố được hoàn tất
cố định theo trie. Logits lưu là logits token đầu, không phải xác suất toàn chuỗi.
Prompt chứa system, các cặp user/assistant mẫu rồi câu hỏi user cuối; không giải thích.
Shared prefix gồm system và tất cả ví dụ được cache. Mỗi attempt kiểm tra cached
vs full forward trên câu giả trước khi dùng; không dùng nhãn đánh giá để chọn prompt.

Metric chính tính accuracy/macro-F1 trên dự đoán A/B rõ và báo coverage. Báo riêng
uncertain/invalid/error, cùng accuracy toàn bộ cặp và F1 tính abstention là FN.
Ghép thứ tự theo tổng thắng cặp, uncertain mỗi bên 0,5 điểm, hòa điểm bằng thứ tự
seed độc lập năm; báo tau-b, tau cặp khác năm và exact-match cho phép hoán vị trong
nhóm cùng năm. Mọi người có đủ cặp vẫn được tính dù có uncertain. Người không có
cặp hợp lệ được ghi riêng. Đây là **few-shot trên toàn dữ liệu nguồn, không phải
test holdout độc lập**; tập demonstration tách biệt khỏi toàn bộ CSV đánh giá.

## Chạy và tiếp tục

```powershell
python -B -X utf8 -m unittest discover -s model/Qwen/few_shot -p test_few_shot.py -v
python -B -X utf8 model/Qwen/few_shot/run.py --data 'data process/data_ai.csv' --shots 3 --seed 42 --batch-size 128 --cuda-cache-clear-every 16 --cuda-cache-budget-gib 4 --out model/Qwen/few_shot/runs/all_data_3shot_20261023_01
python -B -X utf8 model/Qwen/few_shot/run.py --resume model/Qwen/few_shot/runs/all_data_3shot_20261023_01 --batch-size 128 --cuda-cache-clear-every 16 --cuda-cache-budget-gib 4
python -B -X utf8 model/Qwen/few_shot/verify_completed.py --run model/Qwen/few_shot/runs/all_data_3shot_20261023_01 --before model/Qwen/few_shot/audit_before.json
```

Mỗi `--out` mới phải chưa tồn tại. `--resume` dùng ví dụ/config đã lưu, kiểm tra
source hash/prompt, chỉ thêm cặp chưa commit. SQLite exclusive lock ngăn hai runner
ghi cùng run. Batch có OOM được chia nhỏ; OOM ngay một cặp sẽ dừng và giữ kết quả.
`runtime_control.json` trong run có thể đổi riêng tài nguyên giữa các batch, ví dụ
`{"batch_size":128,"cuda_cache_clear_every":16,"cuda_cache_budget_gib":4.0}`.
Ngưỡng cache không phải giới hạn cứng tổng VRAM. Không thay prompt/model khi resume.

`progress.json` cập nhật tiến độ; `progress.jsonl` append lịch sử. `attempts/`
lưu môi trường, runtime, source adapter và snapshot/hash code dùng chung.
`config.json`, `prompt.json`, `examples.json`, `data_info.json`, provenance được lưu.
Dự đoán commit mỗi batch vào `predictions.sqlite3`; kết thúc xuất `predictions.csv`,
`persons.jsonl`, `metrics.json`, rồi mới ghi `completion.json`. CSV chứa pair/event/
source-record IDs, predicted/gold/raw label, parse status, error và timestamp.
Chỉ `completion.json` cùng số cặp đầy đủ xác nhận thành công. Audit đối chiếu metric,
CSV/DB, hash dữ liệu và toàn bộ file hiện hữu ngoài `few_shot/`.

## Run đã hoàn tất

`runs/all_data_3shot_20261023_01/` đã xử lý đủ 796.766 cặp của 15.418 nhân vật có
cặp hợp lệ. Xem `REPORT.md`, `metrics.json`, `summary.csv`, `comparison.csv`,
`predictions.csv` và `completion.json` trong run. Accuracy trên dự đoán A/B rõ
47,7770%, macro-F1 0,342770, coverage 47,4317%; UNCERTAIN 418.846 cặp, không có
lỗi parse/inference/context. Accuracy toàn bộ cặp là 22,6615% khi uncertain tính sai.
Không thay prompt hoặc số shot theo những kết quả này.

Audit `audit_after_20261023_031029_026291.json` xác nhận 300 file hiện hữu không đổi,
không có file mới ngoài few_shot/, và hash mọi sự kiện/cặp A/B khớp zero-shot.

```powershell
python -B -X utf8 model/Qwen/few_shot/verify_completed.py --run model/Qwen/few_shot/runs/all_data_3shot_20261023_01 --before model/Qwen/few_shot/audit_before.json --reference-run model/Qwen/zero_shot/runs/all_data_20261022_01
python -B -X utf8 model/Qwen/few_shot/report.py --run model/Qwen/few_shot/runs/all_data_3shot_20261023_01 --audit model/Qwen/few_shot/audit_after_20261023_031029_026291.json --reference-run model/Qwen/zero_shot/runs/all_data_20261022_01
```

Lệnh report là lệnh đã chạy; các file đã tồn tại được bảo vệ bằng chế độ tạo mới,
không chạy lại để ghi đè. Lệnh verify chỉ đọc và xuất audit mới khi chạy lại.
