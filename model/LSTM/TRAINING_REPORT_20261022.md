# BiLSTM: đã hoàn tất 4 epoch trên toàn bộ dữ liệu hợp lệ

Ngày chạy: 22/10/2026. Run: `model/LSTM/runs/all_data_4epochs_01/`.
`completion.json` xác nhận `completed_epochs=4`, `source_unchanged=true`.
Không có lỗi, không cần resume trong lần chạy thực tế này.

**Tất cả chỉ số dưới đây đều trên tập huấn luyện. Không có validation/test và không
diễn giải các số này như đánh giá tổng quát hóa.** Không so sánh trực tiếp với kết quả
smoke test có split ở các mô hình trước.

## Dữ liệu đã dùng

- Đọc đủ 160.644 dòng của `data process/data_ai.csv`, 15.427 nhân vật.
- Các cột thực tế: `Nhân vật`, `Năm`, `Sự kiện`, `Score`; bỏ qua Score.
- Không có dòng thiếu/không hợp lệ theo quy tắc kiểm tra; loại 22 dòng trùng cùng
  nhân vật/năm/nội dung đã che, còn **160.622 sự kiện hợp lệ**.
- Sinh mọi cặp trong cùng nhân vật, không giới hạn số người/sự kiện/cặp, không cắt token.
  Loại 74.585 cặp không hướng có cùng năm và 8 cặp khác năm có cùng nội dung sau che.
- Còn **796.766 cặp không hướng**, mỗi cặp đưa vào cả hai hướng A/B, thành
  **1.593.532 cặp huấn luyện**: 796.766 nhãn 0 và 796.766 nhãn 1.
- 15.418 nhân vật / 160.567 sự kiện tham gia các cặp có thứ tự. Chín nhân vật, tổng
  cộng 55 sự kiện còn lại không có cặp có thể gán thứ tự; vẫn giữ trong metadata/vocabulary.
  Không tạo nhãn tùy tiện cho những trường hợp không có thứ tự xác định.
- Che tất cả chữ số Unicode, số thập phân/ngày/tháng/tuổi và thế kỷ La Mã sau cụm
  “thế kỷ/kỉ” thành `<mask>`. `Năm` chỉ dùng tạo nhãn/metadata, không vào model.
- SHA-256 dữ liệu gốc trước và sau:
  `36e007722b843c7269c4f0c05b34b11aefd12fec97e81815072cc178e923c25e`.
- Kiểm tra lại toàn bộ arrays xác nhận cùng nhân vật, khác năm, nhãn đúng với năm,
  các cặp đảo có nhãn đối nghịch và không còn chữ số thập phân trong nội dung đầu vào.

## Kiến trúc và thiết lập thực tế

Tokenizer regex Unicode, chữ thường, vocabulary 40.000 token học từ dữ liệu train,
PAD/UNK/MASK riêng; embedding học từ đầu 96 chiều. BiLSTM một lớp, hidden 64 mỗi
hướng, vector câu 128 chiều. MLP nhận `[a,b,abs(a-b),a*b]`, Linear(512→64), ReLU,
dropout 0,2, Linear(64→2). Tổng **3.955.906 tham số**.

Seed=42; float32; AdamW lr=0,001, weight decay=0,0001; clip gradient=1.
Gom 64 nhân vật mỗi optimizer batch; encode từng câu một lần rồi dùng cho mọi cặp
trong nhóm, không lấy mẫu cặp. Mỗi epoch có 241 optimizer steps và đủ 1.593.532 cặp.
Chọn model cuối epoch 4, không early stopping hoặc chọn theo chỉ số test.

GPU: RTX 4060 Laptop 8 GiB; Python 3.14.8; torch `2.15.0.dev20260907+cu126`, NumPy
`2.5.3`. Không tải model, không cài thêm thư viện. Bật deterministic algorithms,
tắt TF32/cuDNN benchmark; lưu phiên bản CUDA/cuDNN và source snapshot trong run.

## Chỉ số từng epoch — TRAIN ONLY

| Epoch | Optimization loss | Train loss cuối epoch | Train accuracy | Train macro-F1 |
|---|---:|---:|---:|---:|
| 1 | 0,616332 | 0,571348 | 69,2779% | 0,692779 |
| 2 | 0,565041 | 0,544870 | 71,9977% | 0,719977 |
| 3 | 0,539834 | 0,513352 | 73,7916% | 0,737915 |
| 4 | 0,517549 | 0,492862 | 75,6181% | 0,756179 |

Optimization loss tích lũy trong lúc cập nhật trọng số, dropout bật.
Train loss/accuracy/F1 được chấm lại trên toàn bộ cặp train với trọng số cuối mỗi
epoch, dropout tắt. CSV còn có online accuracy/F1, thời gian và số optimizer steps.
Tổng thời gian bốn epoch gồm chấm lại train khoảng **65,9 giây**, không gồm chuẩn bị
dữ liệu và lưu tất cả artifact.

Confusion matrix cuối (hàng thật/cột dự đoán, thứ tự lớp 0 rồi 1):

```text
[[600239, 196527],
 [192006, 604760]]
```

## File đã tạo

Code/tài liệu riêng trong `model/LSTM/`:
`train.py`, `data.py`, `network.py`, `predict.py`, `test_lstm.py`, `README.md`,
`.gitignore`, báo cáo này và hai manifest kiểm tra bảo toàn trước/sau.

Trong `runs/all_data_4epochs_01/`:

- `model.pt`: state dict cuối epoch 4; SHA-256
  `4e0c850b78e8fd653dcc53459cd2b0ec8c21411159ee35ea8e4eb10898979629`.
- `checkpoint_epoch_01.pt`…`checkpoint_epoch_04.pt`: model, optimizer, RNG, history và config.
- `vocab.json`, `tokenizer.json`, `config.json`, `model_info.json`, `environment.json`.
- `data_info.json`, `events.jsonl`, `prepared.npz`, `persons.json`.
- `training.log`, `metrics.csv`, `history.json`, `epoch_01_metrics.json`…`epoch_04_metrics.json`.
- `source/`, `source_hashes.json`, `started.json`, `completion.json`, `reload_check.json`.

Đã nạp lại `model.pt` bằng runner inference và phân loại một cặp câu đã tự động che số;
đây chỉ là kiểm tra nạp/suy luận, không phải đánh giá test.

## Lệnh đã dùng

Từ gốc repo:

```powershell
python -B -X utf8 -m unittest discover -s model/LSTM -p test_lstm.py -v
python -B -X utf8 model/LSTM/train.py --data 'data process/data_ai.csv' --epochs 4 --seed 42 --device cuda --embedding-dim 96 --hidden-size 64 --classifier-dim 64 --persons-per-batch 64 --out model/LSTM/runs/all_data_4epochs_01
python -B -X utf8 model/LSTM/predict.py --run model/LSTM/runs/all_data_4epochs_01 --a 'Ông bắt đầu đi học năm 1980.' --b 'Ông tốt nghiệp năm 1985.'
```

Run trên đã tồn tại; khi tái lập cần đổi `--out` thành tên mới hoặc bỏ tham số để
tự đặt timestamp. Hai kiểm thử đã qua, gồm cân bằng/đảo nhãn, che số, gradient và
huấn luyện đủ 4 epoch trên fixture, sau đó resume epoch 2 trên CPU cho weights cuối
giống hệt lần chạy liền mạch. Fixture không được dùng cho kết quả dữ liệu thực ở trên.

## Bảo toàn repo

`audit_before_20261022_173232.json` và `audit_after_20261022_174039.json` xác nhận
**193/193 file có trước bên ngoài `model/LSTM/` giữ nguyên hash**, không mất file,
không có file mới ngoài thư mục LSTM. Không sửa dữ liệu gốc, pipeline xử lý dữ liệu,
PhoBERT, Qwen, bộ thí nghiệm chung hoặc kết quả cũ. Trạng thái Git xóa file có sẵn
ở thư mục gốc cũng không bị thay đổi trong nhiệm vụ này.
