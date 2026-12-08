# BiLSTM — toàn bộ dữ liệu, đúng 4 epoch

Đây là baseline riêng theo yêu cầu huấn luyện toàn bộ dữ liệu; không dùng split hay
checkpoint trong `experiments/`, `phobert/` hoặc `qwen/`. Mọi file mới ở `model/LSTM/`.
Không có validation/test và **không có ước lượng tổng quát hóa** từ lần chạy này.

## Dữ liệu và cặp

Nguồn mặc định `data process/data_ai.csv`: kiểm tra ba cột bắt buộc `Nhân vật`, `Năm`,
`Sự kiện`; bỏ qua `Score`. Quét toàn bộ file, không giới hạn nhân vật, sự kiện hay cặp.

- Bỏ dòng thiếu tên/nội dung/năm nguyên; bỏ trùng `(nhân vật, năm, nội dung đã che)`.
- Che mọi chữ số Unicode, ngày/tháng/tuổi/số thập phân và thế kỷ La Mã sau “thế kỷ/kỉ”
  bằng `<mask>`. Không bỏ những gợi ý ngữ nghĩa như “đầu tiên”, “sau đó” hoặc số viết bằng chữ.
- Giữ mọi sự kiện hợp lệ, gồm các sự kiện khác nội dung nhưng cùng năm. Không gán thứ tự
  cho cặp cùng năm. Không lấy cặp có hai câu giống hệt sau khi che, dù năm khác nhau.
- Sinh **mọi cặp khác năm của cùng người**, không lấy mẫu. Mỗi cặp có cả `(A,B,y)` và
  `(B,A,1-y)`: hai lớp cân bằng chính xác, cả trong từng optimizer batch.
- `1=A_BEFORE_B`, `0=B_BEFORE_A`. Năm chỉ ở bước tạo nhãn và metadata kiểm toán;
  model chỉ nhận token câu và chỉ số chọn vector câu. Không đưa năm/tên người/ID thành feature.
- Người không có cặp có thứ tự được thống kê; sự kiện vẫn lưu trong metadata/vocabulary.
  Mọi sự kiện có thể tham gia cặp đều được dùng, không chọn một sự kiện mỗi năm.

`data_info.json` ghi số dòng bị loại, số người/sự kiện/cặp, cân bằng nhãn, tỷ lệ UNK,
độ dài token tối đa, hash nguồn và các artifact. `events.jsonl` chứa văn bản đã che,
năm phục vụ kiểm toán và số dòng nguồn. `prepared.npz` chứa cặp chỉ số/nhãn và token IDs.

## Kiến trúc và huấn luyện

Tokenizer regex Unicode `<mask>|\w+|[^\w\s]`, chữ thường, vocabulary học từ toàn bộ
sự kiện hợp lệ, mặc định tối đa 40.000 token. PAD=0, UNK=1, MASK=2. Không cắt token.
Embedding học từ đầu, 96 chiều → BiLSTM một lớp, hidden=64 mỗi hướng → vector câu 128
chiều. MLP phân loại cặp nhận `[a,b,abs(a-b),a*b]` (512 chiều) → Linear(64), ReLU,
dropout 0,2 → Linear(2). Không có embedding tiền huấn luyện hay đầu vào năm.

AdamW, lr=0,001, weight decay=0,0001, clip gradient=1, seed=42. Chạy **chính xác 4 epoch**;
CLI từ chối giá trị epoch khác. Không early stopping hay chọn checkpoint theo test.
Mỗi epoch đi qua tất cả cặp đã chuẩn bị đúng một lần.

Để giảm tính toán lặp, gom 64 nhân vật mỗi optimizer batch; encode mỗi sự kiện một lần
rồi dùng vector đó cho toàn bộ cặp của nhóm. Tất cả cặp vẫn tham gia loss/gradient,
không thay bằng lấy mẫu. Batch size theo số người, số cặp thực tế mỗi batch thay đổi.
Batch cuối nhỏ hơn vẫn được học đầy đủ. Bộ nhớ không cần chứa toàn bộ cặp dưới dạng câu lặp.

Đặt seed Python/NumPy/PyTorch/CUDA, bật deterministic algorithms và tắt TF32/benchmark.
Môi trường CUDA/cuDNN/PyTorch được lưu. Tái lập bit-for-bit không được cam kết giữa
các phiên bản thư viện/GPU khác nhau; có kiểm thử resume chính xác trên CPU.

## Chỉ số

- `optimization_loss`, `online_train_accuracy`, `online_train_macro_f1`: tích lũy trên
  từng batch trong lúc cập nhật trọng số; loss có dropout.
- `train_loss`, `train_accuracy`, `train_macro_f1`: sau mỗi epoch, đặt eval mode/dropout off,
  chấm lại **toàn bộ cặp huấn luyện** với trọng số ở cuối epoch.
- Confusion matrix có hàng là nhãn thật, cột là nhãn dự đoán, thứ tự lớp `[0,1]`.
- Mọi chỉ số đều `metric_scope=train_only`; không diễn giải như kết quả trên người chưa thấy.

## Chạy từ gốc repo

```powershell
python -B -X utf8 -m unittest discover -s model/LSTM -p test_lstm.py -v
python -B -X utf8 model/LSTM/train.py --data 'data process/data_ai.csv' --epochs 4 --seed 42 --device cuda --embedding-dim 96 --hidden-size 64 --classifier-dim 64 --persons-per-batch 64 --out model/LSTM/runs/all_data_4epochs_01
```

Không chỉ định `--out` thì tạo tên theo timestamp. Mọi `--out` phải nằm dưới
`model/LSTM/runs/` và chưa tồn tại. Không ghi đè run cũ, kể cả run bị lỗi.

Đầu ra: `model.pt` (epoch 4), `checkpoint_epoch_01.pt`…`04.pt` (có optimizer/RNG),
`vocab.json`, `tokenizer.json`, `config.json`, `model_info.json`, `data_info.json`,
`environment.json`, `events.jsonl`, `prepared.npz`, `persons.json`, `training.log`,
`metrics.csv`, `epoch_XX_metrics.json`, `history.json`, source snapshot/hash và trạng thái.
Chỉ `completion.json` xác nhận đã xong đủ 4 epoch. `failure.json` là lỗi cụ thể khi chưa xong.

Nếu bị ngắt sau epoch 1/2/3, tiếp tục bằng checkpoint của epoch đã xong, với cùng tham số
và **thư mục mới** (vẫn tổng cộng đúng 4 epoch, không chạy thêm 4 epoch):

```powershell
python -B -X utf8 model/LSTM/train.py --data 'data process/data_ai.csv' --epochs 4 --seed 42 --device cuda --embedding-dim 96 --hidden-size 64 --classifier-dim 64 --persons-per-batch 64 --resume model/LSTM/runs/all_data_4epochs_01/checkpoint_epoch_02.pt --out model/LSTM/runs/all_data_4epochs_resumed_01
```

Kiểm tra nạp model và phân loại một cặp (câu tự động được che số):

```powershell
python -B -X utf8 model/LSTM/predict.py --run model/LSTM/runs/all_data_4epochs_01 --a 'Ông bắt đầu đi học năm 1980.' --b 'Ông tốt nghiệp năm 1985.'
```

Mô hình dùng toàn bộ dữ liệu để train; suy luận các câu trong dữ liệu nguồn không tạo
ra một test set độc lập. Xem báo cáo lần chạy thực tế để biết đường dẫn và kết quả.
