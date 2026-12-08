# Llama zero-shot: run đang hoạt động

Repo `C:/Code/wiki_events_processing`; chỉ ghi thêm trong
`model/Llama/zero_shot/`. Git status ban đầu: 5 script root đánh dấu D,
`data process/` và `model/` untracked; đều là trạng thái có trước, không sửa lại.
`audit_before.json` đã hash 1295 file ngoài phạm vi này. Khi xong chạy
`verify_completed.py` và `audit.py after`, không ghi đè audit/trước.

User yêu cầu mọi nhân vật/cặp hợp lệ. Dữ liệu `data process/data_ai.csv` có
160644 record, cột Nhân vật/Năm/Sự kiện/Score, SHA256
`36e007722b843c7269c4f0c05b34b11aefd12fec97e81815072cc178e923c25e`.
Phiên bản copy read-only-adapter của Qwen zero-shot `storage.py` sinh chính xác
796766 cặp, 15427 nhân vật, 15418 người có cặp; loại 22 record trùng,
74585 cặp cùng năm, 8 cặp khác năm nhưng text sau che giống nhau. Không thiếu
dữ liệu khác. Không split/cap, do đó metric trên toàn bộ nguồn, không phải holdout.

Meta Llama 3.2 1B Instruct có gated access; HF token không có. Model công khai
được chọn: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`, revision
`fe8a4ea1ffedaf415f4da2f062534de366a451e6`, 2.2 GB weights, Llama
architecture, BF16 trên RTX4060Laptop8GB. Đã tải vào run riêng
`runs/all_data_20261026_01/model` sau khi sandbox DNS bị từ chối và được
escalation chấp thuận. Model tập trung tiếng Anh, hạn chế trên tiếng Việt.

`smoke.py` trên câu giả lập đã PASS: three labels first-token distinct, cache
prefix và full forward cùng nhãn, max logit diff 0.0332. Không dùng dữ liệu
đánh giá để chọn prompt. `run.py` chỉ inference. Prompt tiếng Việt chỉ có A/B
masked texts, không few-shot/CoT/person/year/IDs. Grammar ràng buộc ba nhãn,
max 2048 input tokens theo model config. Context overflow ghi UNCERTAIN/error.

Runner active unified exec session **72242**. Lệnh gốc:

```powershell
python -B -X utf8 model/Llama/zero_shot/run.py --data 'data process/data_ai.csv' --seed 42 --batch-size 64 --out model/Llama/zero_shot/runs/all_data_20261026_01
```

`progress.json`/`progress.jsonl` và SQLite là trạng thái thực tế. Mốc 22:10:37
UTC 25/10 (05:10:37 Asia/Saigon 26/10): 10752/796766, no uncertain/parse/error,
GPU 84°C. Đã thử batch128 từ 22:09:48 UTC và thấy throughput tăng không đáng kể,
nhiệt cao hơn; runtime_control.json đã trở lại batch64/cache8/budget2.5GiB.
Thay đổi resource được log chính xác, không đổi model/prompt/dữ liệu. Tiến trình
đọc control mỗi batch. Không mở runner thứ hai trong lúc session72242 còn sống.

Heartbeat `k-t-qu-llama-zero-shot-to-n-d-li-u` 30 phút kiểm tra, giữ im lặng khi
run bình thường, chỉ thông báo khi hoàn tất/lỗi/cần can thiệp; nếu runner biến mất
thì chỉ resume sau khi xác nhận không có process khác. Tự tắt sau báo kết quả.

Sau khi có `completion.json`, chạy:

```powershell
python -B -X utf8 model/Llama/zero_shot/verify_completed.py --run model/Llama/zero_shot/runs/all_data_20261026_01 --before model/Llama/zero_shot/runs/all_data_20261026_01/audit_before.json
python -B -X utf8 model/Llama/zero_shot/audit.py after
```

Chỉ báo metric khi đầy đủ 796766 cặp và kiểm chứng qua. Nếu dừng sớm, báo số
đã commit, lỗi/failure.json và lệnh resume; không gọi là thí nghiệm hoàn tất.
