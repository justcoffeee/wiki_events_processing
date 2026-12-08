# Thực nghiệm sắp xếp sự kiện (bổ sung độc lập)

Chạy từ thư mục gốc repo. Không sửa hoặc gọi `prepare`, `eval`, `report_epochs.py` gốc:
các lệnh đó có đường dẫn đầu ra cố định. Mã `model/phobert/order_events.py` được adapter
nạp chỉ đọc và tái sử dụng `cmd_train`, `_load_tok`, `_pair_prob`. Sau khi chuyển thư mục,
chỉ đường dẫn nguồn dữ liệu được cập nhật; logic PhoBERT giữ nguyên.

```mermaid
flowchart LR
  A[CSV gốc chỉ đọc] --> B[Kiểm tra, che số, xử lý trùng]
  B --> C[Split train / validation / test theo nhân vật]
  C --> D[Cặp đầy đủ trên timeline đã giới hạn]
  D --> E[BiLSTM / PhoBERT / Qwen / Llama]
  E --> F[JSONL dự đoán chung]
  F --> G[Accuracy, macro-F1, tau, exact-match]
  G --> H[JSON chi tiết / CSV tổng hợp]
```

## Bảo vệ dữ liệu và đầu ra

PhoBERT đã chuyển sang `model/phobert/`, Qwen sang `model/qwen/`. Split, BiLSTM và bảng
so sánh ở `model/experiments/`. Config/kết quả lịch sử giữ nguyên byte; bảng ánh xạ
vị trí mới nằm trong `model/layout_migration_20261022.json`.

- `inventory_before.json`: danh sách 90 file hiện hữu, kích thước, SHA-256 và trạng thái Git trước khi sửa.
  Repo ban đầu có 5 script bị đánh dấu xóa ở gốc, `data process/` và `model/` chưa được theo dõi.
  Các trạng thái này được giữ nguyên. Danh mục gồm CSV, scripts, báo cáo PDF, checkpoints,
  optimizer states, kết quả, ảnh và tokenizer; không chạy các quy trình xử lý dữ liệu cũ.
- Mọi `--out` bắt buộc là **thư mục chưa tồn tại** bên trong `model/experiments/runs/`,
  `model/phobert/runs/` hoặc `model/qwen/runs/`.
  Lệnh từ chối ghi đè, kể cả chạy lại sau lỗi. Dùng tên mới cho mỗi lần thử.
  Trainer chỉ được phép ghi checkpoint bên trong thư mục mới của chính lần chạy đó.
- Cache Hugging Face của lần chạy ở `--out/cache/`; nguồn dữ liệu và checkpoint cũ chỉ đọc.
  Không ghi token vào config. Nếu model gated cần xác thực, dùng `HF_TOKEN` của môi trường.
- `runs/` được gitignore để tránh commit dữ liệu/model lớn; giữ/lưu trữ riêng thư mục này
  nếu cần tái lập trên máy khác. Không có quy trình tự xóa các runs.

## Hợp đồng dữ liệu và tính công bằng

Nguồn mặc định: `data process/data_ai.csv`, ba cột bắt buộc `Nhân vật`, `Năm`, `Sự kiện`.
`Score` được bỏ qua. `Năm` chỉ dùng tạo nhãn/đánh giá, không được đưa vào encoder hay prompt.
Nhãn `1=A_BEFORE_B`, `0=B_BEFORE_A`, tương thích PhoBERT gốc.

1. Bỏ thiếu tên/nội dung/năm, năm không nguyên, nội dung rỗng sau che. Hỗ trợ năm âm.
2. Che **mọi chữ số Unicode**, cả ngày/tháng, tuổi, số thập phân, khoảng năm và thế kỷ La Mã
   sau cụm “thế kỷ/kỉ”, bằng `<mask>` trên **tất cả** tập và mô hình. Đây là chính sách
   mạnh hơn regex 3–4 chữ số của pipeline cũ. Không cố xóa mọi gợi ý ngữ nghĩa (“sau đó”,
   “đầu tiên”) hoặc số viết bằng chữ; đó là thông tin nội dung còn lại của bài toán.
3. Bỏ mọi câu đã che giống nhau (không phân biệt hoa thường) xuất hiện ở nhiều nhân vật.
   Trong một nhân vật, giữ lần xuất hiện đầu tiên của câu trùng, kể cả khi năm xung đột;
   ghi số dòng bị loại trong manifest. Không chuyển các bản sao sang split khác.
4. Với năm trùng, chọn ngẫu nhiên có seed **một** sự kiện mỗi năm. Bỏ nhân vật còn <2 năm.
   Tối đa 12 sự kiện/người (cấu hình `--max-events`); lấy mẫu và xáo thứ tự có seed.
   Các chỉ số danh sách chỉ áp dụng trên các timeline đã lấy mẫu này.
5. Xáo nhân vật đủ điều kiện bằng seed=42, chia 70/15/15 (làm tròn, tối thiểu một
   người ở validation/test). Lưu danh sách nhân vật và checksum của mọi artifact.
   Manifest lưu hash dữ liệu gốc, quy tắc làm sạch, tham số và số lượng.
6. Sinh toàn bộ cặp không thứ tự trong timeline, ngẫu nhiên hướng A/B. Train/validation/test
   đều dùng schema giống nhau. `pair_id`, tên người, ID sự kiện và nhãn **không** vào LLM.
   Không chia cặp ngẫu nhiên giữa các tập. Few-shot cân bằng nhãn chỉ lấy từ train;
   lưu ID ví dụ, không lấy ví dụ từ validation/test.
7. BiLSTM chọn epoch bằng accuracy validation; PhoBERT gốc bằng F1 validation;
   LLM fine-tune bằng loss completion trên validation. Không huấn luyện/chọn tham số từ test.
   Chốt model/prompt trên validation, sau đó mới chạy test. Nhiều seed phải dùng lại
   cùng thư mục dataset để so sánh; seed tạo dataset độc lập với seed huấn luyện.

Tất cả runner nhận cùng chuỗi đã che trong JSONL. BiLSTM dùng tokenizer tách từ/dấu câu,
PhoBERT tokenizer gốc và LLM chat template riêng. Không cắt token âm thầm: BiLSTM/PhoBERT
kiểm tra overflow khi train và dừng nếu vượt giới hạn; khi predict mọi runner ghi
`UNCERTAIN` + `context_overflow` cho cặp quá dài. PhoBERT có giới hạn 256 token của
kiến trúc gốc. Có thể chuẩn bị **dataset mới dùng chung** với `--max-event-chars 160`
để lấy cùng tiền tố nội dung cho mọi mô hình trước khi tokenize (manifest lưu số câu
bị rút ngắn và giới hạn). Không sửa dataset đã tạo; khi thay giới hạn cần chạy lại
mọi mô hình trên dataset mới. Nếu dùng toàn văn, chấp nhận và báo số overflow trên
cùng mẫu số test. Few-shot cần context dài hơn. Với BiLSTM có thể tăng max-length.

**Checkpoint PhoBERT cũ:** có thể đã học nhân vật trong test mới; validation cũ cũng từng
được dùng chọn checkpoint. Vì vậy bắt buộc `--reference-only` khi suy luận checkpoint
không có provenance của split mới. Kết quả được đánh dấu trong JSON/CSV, không phải
ước lượng tổng quát hóa công bằng. Muốn so sánh chính thức, huấn luyện PhoBERT bằng
adapter trên split mới, khởi tạo từ PhoBERT base, không khởi tạo từ classifier đã học
test. Pipeline gốc vẫn nguyên vẹn; adapter chỉ gán đường dẫn trong module ở bộ nhớ.
PhoBERT trainer gốc cố định seed=42 nên adapter từ chối seed khác.

## Môi trường

Kiểm tra trước khi tải/huấn luyện:

```powershell
python -B -X utf8 model/experiments/run.py doctor --out model/experiments/runs/doctor_new
python -B -X utf8 -m unittest discover -s model/experiments -p test_experiments.py -v
```

`requirements.txt` là danh sách phụ thuộc để tạo **môi trường riêng** khi cần. Không có
lệnh tự cài thư viện hoặc tự tải model. Python 3.14 có thể hạn chế wheel một số backend;
kiểm tra khả năng tương thích thực tế của PEFT/bitsandbytes trước khi cài.
LoRA/QLoRA dùng [PEFT](https://huggingface.co/docs/peft/main/en/developer_guides/quantization),
fine-tune dùng [Transformers Trainer](https://huggingface.co/docs/transformers/main/en/main_classes/trainer).
Phiên bản thực tế được lưu cùng mỗi run; model remote lưu commit đã resolve.

Fine-tune yêu cầu CUDA, `--execute-training`, thư viện đầy đủ và kiểm tra dung lượng.
Trước khi tải weights, runner ước tính bộ nhớ từ config: full khoảng 20 byte/tham số
cộng dự phòng; LoRA khoảng 2 byte/tham số, QLoRA khoảng 0,7 byte/tham số cộng dự phòng.
Nếu vượt VRAM trống thì dừng. Đây chỉ là ước lượng, activation/optimizer vẫn có thể OOM.
Không có cam kết một model 7B sẽ vừa GPU 8 GB. Dùng model nhỏ hoặc GPU lớn hơn.
`--allow-download` là opt-in riêng; mặc định chỉ đọc local model (cache mới rỗng).
Tốt nhất cung cấp đường dẫn snapshot local và `--revision` commit cố định cho remote.
Hỗ trợ dense causal LM instruct có `model_type` llama/qwen2/qwen3 và chat template;
không bật `trust_remote_code`. Không mặc định hỗ trợ mọi model mang tên Qwen/Llama.

## Các lệnh chạy

Các ví dụ sau dành cho PowerShell, từ gốc repo. Điền ID phù hợp quyền truy cập/tài nguyên;
không có model Qwen/Llama nào được hard-code trong logic. Đổi tên output mỗi lần chạy.

```powershell
$E = 'model/experiments/run.py'
$D = 'model/experiments/runs/dataset_v1'
# dataset_v1 đã tạo trong phiên triển khai; nếu chuẩn bị lại, dùng tên mới và đổi $D.
python -B -X utf8 $E prepare --data 'data process/data_ai.csv' --seed 42 --val-ratio 0.15 --test-ratio 0.15 --max-events 12 --max-event-chars 160 --out model/experiments/runs/dataset_v2
# Dùng dataset mới vừa tạo cho TẤT CẢ mô hình nếu chọn giới hạn nội dung:
$D = 'model/experiments/runs/dataset_v2'

python -B -X utf8 $E bilstm-train --dataset $D --epochs 5 --batch-size 64 --lr 0.001 --embedding-dim 128 --hidden-size 128 --max-length 512 --out model/experiments/runs/bilstm_train_01
python -B -X utf8 $E bilstm-predict --dataset $D --checkpoint model/experiments/runs/bilstm_train_01 --split validation --out model/experiments/runs/bilstm_val_01
# Chốt cấu hình bằng validation trước khi chạy test:
python -B -X utf8 $E bilstm-predict --dataset $D --checkpoint model/experiments/runs/bilstm_train_01 --split test --out model/experiments/runs/bilstm_test_01

# PhoBERT công bằng, thực thi hàm train gốc qua adapter, lưu toàn bộ trong run mới.
python -B -X utf8 $E phobert-train --dataset $D --model-id vinai/phobert-base --allow-download --epochs 2 --batch-size 16 --seed 42 --out model/phobert/runs/phobert_train_01
python -B -X utf8 $E phobert-predict --dataset $D --checkpoint model/phobert/runs/phobert_train_01/checkpoint --split test --out model/phobert/runs/phobert_test_01
# Checkpoint cũ: chỉ tham chiếu, không khẳng định không rò rỉ.
python -B -X utf8 $E phobert-predict --dataset $D --checkpoint model/phobert/order_model --reference-only --out model/phobert/runs/phobert_legacy_01
```

Prompting cho cả hai họ model và ba chế độ (đặt biến môi trường trước):

```powershell
$env:QWEN_MODEL_ID = 'DUONG_DAN_MODEL_QWEN_INSTRUCT_LOCAL'
$env:LLAMA_MODEL_ID = 'DUONG_DAN_MODEL_LLAMA_INSTRUCT_LOCAL'
foreach ($family in @('qwen', 'llama')) {
  $id = if ($family -eq 'qwen') { $env:QWEN_MODEL_ID } else { $env:LLAMA_MODEL_ID }
  $runRoot = if ($family -eq 'qwen') { 'model/qwen/runs' } else { 'model/experiments/runs' }
  foreach ($method in @('zero-shot', 'few-shot', 'cot')) {
    python -B -X utf8 $E prompt --dataset $D --family $family --model-id $id --method $method --shots 4 --split validation --max-length 4096 --out "${runRoot}/${family}_${method}_val_01"
  }
}
# Sau khi chốt cấu hình, lặp các lệnh đã chọn với --split test và tên --out mới.
```

Nếu dùng HF ID remote, thêm `--allow-download --revision COMMIT_SHA`. `--dtype`
chọn float32/float16/bfloat16; `--quantization 4bit --quant-type nf4 --double-quant`
cho inference lượng tử hóa. Không dùng validation/test làm demonstrations.
CoT ở đây là yêu cầu suy luận từng bước **trong nội bộ**, chỉ xuất JSON nhãn cuối;
không lưu hay chấm reasoning trace. Với Qwen hỗ trợ thinking, template tắt output thinking
để giữ hợp đồng JSON. Đây không phải thí nghiệm chấm chất lượng lời giải thích.
Parser chỉ chấp nhận một JSON object (có thể nằm trong code fence), không dò nhãn
trong giải thích. JSON sai, label sai, lỗi sinh hoặc context quá dài được ghi rõ từng cặp.

Full / LoRA / QLoRA cho cả hai họ (chỉ chạy khi đã chuẩn bị môi trường/model):

```powershell
foreach ($family in @('qwen', 'llama')) {
  $id = if ($family -eq 'qwen') { $env:QWEN_MODEL_ID } else { $env:LLAMA_MODEL_ID }
  $runRoot = if ($family -eq 'qwen') { 'model/qwen/runs' } else { 'model/experiments/runs' }
  foreach ($method in @('full', 'lora', 'qlora')) {
    python -B -X utf8 $E finetune --dataset $D --family $family --model-id $id --method $method --execute-training --epochs 3 --batch-size 1 --gradient-accumulation 16 --lr 0.00002 --max-length 1024 --rank 16 --alpha 32 --lora-dropout 0.05 --target-modules all-linear --quant-type nf4 --double-quant --out "${runRoot}/${family}_${method}_train_01"
  }
}
# LoRA/QLoRA: nạp model nền và adapter tốt nhất đã chọn bằng validation.
python -B -X utf8 $E prompt --dataset $D --family qwen --model-id $env:QWEN_MODEL_ID --adapter model/qwen/runs/qwen_qlora_train_01/checkpoint --quantization 4bit --method zero-shot --split test --out model/qwen/runs/qwen_qlora_test_01
# Full: checkpoint là model hoàn chỉnh.
python -B -X utf8 $E prompt --dataset $D --family llama --model-id model/experiments/runs/llama_full_train_01/checkpoint --method zero-shot --split test --out model/experiments/runs/llama_full_test_01
```

QLoRA tự bật 4-bit khi train. LoRA/full không dùng `--quantization 4bit` khi train.
SFT chỉ tính loss trên completion JSON và EOS; prompt/padding labels = -100.
Không cắt mất supervision; nếu context train quá dài thì dừng và yêu cầu tăng max-length.
Các tham số generation, quantization, adapter và train đều được lưu trong config.

Đánh giá / tổng hợp:

```powershell
python -B -X utf8 $E evaluate --dataset $D --predictions model/experiments/runs/bilstm_test_01/predictions.jsonl --split test --out model/experiments/runs/bilstm_metrics_01
python -B -X utf8 $E evaluate --dataset $D --predictions model/phobert/runs/phobert_test_01/predictions.jsonl --split test --out model/phobert/runs/phobert_metrics_01
python -B -X utf8 $E aggregate --metrics model/experiments/runs/bilstm_metrics_01/metrics.json model/phobert/runs/phobert_metrics_01/metrics.json --out model/experiments/runs/comparison_01
python -B -X utf8 model/experiments/audit.py --out model/experiments/runs/audit_new
```

Mọi runner xuất `predictions.jsonl`, `config.json`; mô hình train thêm checkpoint/history.
BiLSTM lưu vocabulary chỉ học từ train. PhoBERT train giữ history trong trainer_state.json
của pipeline gốc. Evaluate kiểm tra hash dataset và split, từ chối ID cặp lạ/trùng;
aggregate từ chối ghép dataset/split khác nhau. Tham số chính được giữ trong JSON tổng hợp.

## Định nghĩa chỉ số

- Accuracy: số dự đoán đúng / **tất cả** cặp, kể cả lỗi và abstention.
- Macro-F1: trung bình F1 hai nhãn có thứ tự; `UNCERTAIN`/lỗi là false negative của nhãn thật,
  không phải lớp thứ ba để làm tăng F1. Missing predictions cũng tính sai.
- Ranking chung: cộng một điểm thắng cho câu được dự đoán xảy ra trước. Abstention/lỗi
  cho mỗi câu 0,5 điểm. Sắp giảm điểm, hòa thì theo ID sự kiện đã xáo có seed; không dùng năm.
  Cùng thuật toán cho mọi model; không dùng soft probabilities riêng cho encoder.
- Kendall tau: trung bình theo người, trên thứ tự dự đoán và năm thật khác nhau,
  `(concordant - discordant) / tổng cặp` (tương đương tau-a/tau-b khi không có ties).
- Exact-match: tỷ lệ người có toàn bộ thứ tự suy ra đúng. Người có abstention vẫn giữ
  trong mẫu số và xếp theo quy tắc hòa ở trên; xem cùng `persons_with_failed_pairs`
  để không hiểu một thứ tự tình cờ đúng là mọi cặp đã dự đoán được.
- Lưu tổng cặp/người, missing, uncertain/lỗi, parse errors, inference errors, số người có lỗi
  và `persons.jsonl` với thứ tự, tau, exact và số cặp lỗi từng người. Không bỏ người khó.

## Đã chạy trong phiên triển khai

Xem `IMPLEMENTATION_REPORT.md` cho kết quả thực tế, giới hạn và đường dẫn artifact.
Các thử nghiệm smoke dùng dataset riêng, không phải kết quả benchmark trên test chính.
