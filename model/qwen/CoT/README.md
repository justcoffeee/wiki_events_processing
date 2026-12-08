# Qwen CoT zero-shot: JSON có căn cứ ngắn và nhãn cuối

Inference, không fine-tune, không epoch, không few-shot. Model mặc định là snapshot
local `Qwen/Qwen2.5-0.5B-Instruct`, revision `7ae557604adf67be50417f59c2c2f167def9a775`.
RTX 4060 Laptop 8 GiB; bf16, greedy, SDPA. Không tự tải weights mới.

`model/order_events.py` đã chuyển thành `model/phobert/order_events.py` ở đợt tổ
chức thư mục trước. Thí nghiệm này chỉ đọc pipeline, dữ liệu và cache hiện hữu.
Tái sử dụng preparation/masking/tạo cặp từ `../zero_shot/storage.py` bằng adapter
chỉ đọc. Mọi code và kết quả mới chỉ ở `model/Qwen/CoT/`.

## Prompt và parser

Prompt gồm system và đúng một user JSON A/B, không có lượt assistant hoặc ví dụ mẫu.
Yêu cầu xem xét dấu hiệu được nêu trong văn bản: trước/sau, bắt đầu/kết thúc vai trò,
trình tự sự kiện; không dùng kiến thức bên ngoài, thiếu căn cứ thì UNCERTAIN.
Prompt yêu cầu model sinh `explanation` trước, một câu ngắn tối đa mười lăm từ,
rồi `label` cuối; đầu ra thực tế có thể không tuân thủ chỉ dẫn này.
Đây là yêu cầu căn cứ tóm tắt, không lưu hay yêu cầu suy luận dài từng bước.
Không có grammar, ép token nhãn hay forced JSON repair; khác decoding chỉ chọn nhãn
ở zero-shot/few-shot trước. Chỉ label cuối được chấm, explanation không tham gia metric.

Parser chỉ nhận toàn bộ đối tượng JSON có đúng hai khóa explanation/label, nhãn
chính xác trong A_BEFORE_B/B_BEFORE_A/UNCERTAIN, explanation là chuỗi không trống.
Từ chối Markdown fences, text thừa, duplicate keys, JSON không chuẩn, nhãn không hợp
lệ, thiếu giải thích. Không trích JSON từ câu dài, sửa JSON hoặc suy nhãn từ lời giải.
Độ ngắn/một câu là chỉ dẫn cho model; parser không coi độ dài giải thích là nhãn.

Lỗi parse: predicted trống, parse_status=invalid, parse_error ghi lý do, giữ raw_output.
Lỗi không sinh được/context: predicted trống, parse_status=not_generated và error.
Do dùng lại schema NOT NULL của storage cũ, chuỗi trống thể hiện **không có nhãn**;
không bao giờ đổi lỗi thành UNCERTAIN hoặc A/B. UNCERTAIN chỉ đếm khi JSON hợp lệ
và model trả đúng nhãn đó. Raw output, explanation, token counts, truncation đều lưu.

## Dữ liệu và đánh giá

Đọc toàn bộ `data process/data_ai.csv`, cột Nhân vật/Năm/Sự kiện; Score không dùng.
Không thêm tên nhân vật, năm, ID hoặc nhãn vào prompt; giữ tên vốn có trong câu.
Che mọi chữ số Unicode và thế kỷ La Mã sau “thế kỷ/kỉ”, nhất quán với hai run Qwen
toàn dữ liệu trước (mạnh hơn regex 3–4 chữ số của PhoBERT gốc). Giữ manh mối ngữ
nghĩa/từ thời gian viết bằng chữ; không tuyên bố đã loại hết mọi thông tin thời gian.
Năm chỉ kiểm tra eligibility trước inference; nhãn đúng được tạo sau khi decoder trả.

Loại dòng thiếu/không hợp lệ, trùng nhân vật/năm/nội dung đã che, cặp cùng năm và
cặp khác năm nhưng nội dung đã che giống nhau. Mỗi cặp không hướng cùng nhân vật
được tính đúng một lần; hướng A/B hash seed 42 độc lập năm. Không cap và không
truncation đầu vào. Vượt context ghi lỗi, không giả là dự đoán của model.

Accuracy/macro-F1 chính trên A/B rõ, báo coverage. Báo thêm trên JSON hợp lệ gồm
UNCERTAIN và trên toàn bộ yêu cầu; với hai metric phụ, abstention/missing làm giảm
điểm theo mẫu số đã công bố, không tạo nhãn thay thế. Parse và inference errors tách riêng.
F1 macro lấy trên hai lớp thứ tự A/B; không có gold UNCERTAIN vì các cặp cùng năm
đã bị loại. UNCERTAIN hợp lệ được báo riêng và tính false negative ở F1 phụ.

Chỉ xếp hạng người có mọi cặp trả JSON hợp lệ. UNCERTAIN hợp lệ cho mỗi bên 0,5
điểm; tổng thắng cặp, hòa điểm theo seed độc lập năm. Người có lỗi parse/inference
được ghi reason riêng và không tính tau/exact-match; báo số người/coverage tương ứng.
Tau-b giữ gold ties; exact-match chấp nhận mọi thứ tự trong cùng năm. Nếu không có
người đủ điều kiện, metric thứ tự là null. Không so trực tiếp tau/exact giữa các
run mà bỏ qua khác biệt tập người đủ điều kiện. Đây là inference trên toàn dữ
liệu nguồn, **không phải test holdout độc lập**.

## Chạy

```powershell
python -B -X utf8 -m unittest discover -s model/Qwen/CoT -p test_cot.py -v
python -B -X utf8 model/Qwen/CoT/benchmark.py --batches 64 128 256 --max-new-tokens 96
python -B -X utf8 model/Qwen/CoT/run.py --data 'data process/data_ai.csv' --seed 42 --batch-size 256 --max-new-tokens 96 --cuda-cache-clear-every 16 --cuda-cache-budget-gib 4 --out model/Qwen/CoT/runs/all_data_NEW_UNIQUE_NAME
python -B -X utf8 model/Qwen/CoT/run.py --resume model/Qwen/CoT/runs/all_data_NEW_UNIQUE_NAME --batch-size 256 --cuda-cache-clear-every 16 --cuda-cache-budget-gib 4
```

Model ID/path/revision, dtype, seed, max input/output tokens, batch và tài nguyên
đều có CLI. Run mới phải dùng --out chưa tồn tại; resume chỉ thêm cặp chưa commit,
kiểm tra source/prompt và giữ cấu hình generation cũ. OOM tự chia batch; OOM một
cặp thì dừng để resume, không ghi nhãn giả. Model.generate dùng KV cache riêng
cho batch, không tái sử dụng system prefix giữa các batch. Benchmark chỉ dùng câu giả.

`runtime_control.json` trong run chỉ đổi tài nguyên, ví dụ
`{"batch_size":128,"cuda_cache_clear_every":16,"cuda_cache_budget_gib":4.0}`.
Ngưỡng cache không phải giới hạn cứng tổng VRAM. Không đổi prompt, generation cap
hoặc sampling theo kết quả đánh giá. Giới hạn output có thể gây JSON bị cắt; lưu
truncated_outputs và raw để thấy rõ ảnh hưởng, không tự sửa.

Đầu ra: config/prompt/data_info/model_provenance, source snapshot/hash, attempts,
progress.json và progress.jsonl, predictions.sqlite3; sau khi đủ cặp mới xuất
predictions.csv (ID, source rows, predicted/gold, explanation, raw, parse/error,
token counts/truncation/time), persons.jsonl, metrics.json và completion.json.
Chỉ completion.json với đủ số cặp mới xác nhận hoàn tất.

## Run đã hoàn tất và kiểm chứng

`runs/all_data_20261023_01/` hoàn tất 796.766/796.766 cặp của 15.418 nhân vật có
cặp hợp lệ, từ 12:14:46 đến 21:51:06 ngày 23/10/2026 (Asia/Saigon), khoảng 9 giờ
36 phút theo thời gian thực, gồm các khoảng tạm dừng và resume. Không chạy lại
hoặc resume run đã hoàn tất này; dùng tên mới chưa tồn tại cho thí nghiệm mới.

Kết quả đã kiểm chứng: 25.206 nhãn A/B rõ (coverage 3,1635%), accuracy 48,7543%,
macro-F1 0,373271 trên các nhãn rõ; 140.761 UNCERTAIN hợp lệ, 630.799 lỗi
JSON/schema, 0 lỗi inference và 0 vượt context. Không nhân vật nào có mọi cặp
JSON hợp lệ, vì vậy tau/exact-match là null, không phải 0. Accuracy phụ trên
toàn bộ yêu cầu là 1,5424%, macro-F1 0,029244; không gán nhãn cho bản ghi lỗi.

Đọc [báo cáo](runs/all_data_20261023_01/REPORT.md),
[metric](runs/all_data_20261023_01/metrics.json),
[dự đoán](runs/all_data_20261023_01/predictions.csv) và
[bảng so sánh](runs/all_data_20261023_01/comparison.csv).
Audit [audit_after_20261023_215247_713426.json](audit_after_20261023_215247_713426.json)
đã đạt: 349 file hiện hữu giữ nguyên hash, không có file mới ngoài CoT/;
đầu vào và cặp khớp run zero-shot. Đây là toàn dữ liệu nguồn, không phải holdout.
Model nhỏ tuân thủ JSON/căn cứ ngắn kém; không diễn giải accuracy rõ nếu bỏ qua
coverage. Chẩn đoán độ dài/thứ tự trường và nhóm lỗi nằm trong báo cáo/audit.

Lệnh xuất báo cáo sau audit thành công (chỉ chạy khi các file báo cáo chưa tồn tại):

```powershell
python -B -X utf8 model/Qwen/CoT/report.py --run model/Qwen/CoT/runs/all_data_20261023_01 --audit model/Qwen/CoT/audit_after_20261023_215247_713426.json
```

Run `runs/all_data_20261023_01/` dùng batch khởi tạo 256. Đã thử hot control 512
rồi trở về 256 vì không cải thiện tốc độ rõ rệt. Tạm dừng sau 10.496 cặp để đo
CUDA Graph trên câu giả, sau đó resume cùng run; không ghi lại cặp đã commit.
Các probe CUDA Graph khớp nguyên văn đầu ra trên 256 câu giả nhưng chậm hơn
generate(), nên **không được dùng cho dự đoán đánh giá**. `graph_probe.py` và
snapshot/result trong benchmarks/ chỉ là probe tài nguyên, không thay pipeline.

`generation_parameters.json` ghi tham số thực tế: do_sample=False, num_beams=1,
max_new_tokens=96, pad=151643, EOS=[151645,151643]; repetition_penalty=1.1 kế thừa
từ generation_config.json của snapshot Qwen. Temperature/top_p/top_k bị bỏ qua
khi không sampling. Không ép repetition penalty về 1.0 sau khi đã có dự đoán.
Decoding này khác greedy chỉ chọn nhãn ở các run trước; không quy mọi khác biệt
metric thành tác động riêng của CoT.

Sau khi run hoàn tất, kiểm tra chỉ đọc và xuất audit mới:

```powershell
python -B -X utf8 model/Qwen/CoT/verify_completed.py --run model/Qwen/CoT/runs/all_data_20261023_01 --before model/Qwen/CoT/audit_before.json --reference-run model/Qwen/zero_shot/runs/all_data_20261022_01
```

Audit kiểm tra SQLite integrity/foreign keys, JSON raw/nhãn trống, mẫu số metric,
thứ tự/coverage theo người, CSV checksum, cùng input/cặp A/B với zero-shot và
hash 349 file hiện hữu được bảo vệ. Không coi schema JSON hợp lệ về mặt cú pháp
là đủ nếu thiếu explanation hoặc label đúng schema đã chốt; raw luôn được lưu
để xem rõ lỗi thiếu trường. Quy tắc này được cố định trước khi chạy dữ liệu thật.

Sau 29.440 cặp, runner tạm dừng để thêm lịch batch theo **độ dài token chính xác**
(`--token-buckets`), rồi resume cùng run. Không sửa bảng events/pairs hoặc kết quả
đã lưu. `token_schedule` là bảng chỉ mục mới trong DB của run, gồm pair_id/độ dài
prompt; không dùng năm/gold. Batches chỉ gồm prompt có cùng số token để giảm padding.
Tokenization dùng đúng chat template/system/user của inference; fingerprint ràng
buộc prompt và tokenizer. Tất cả cặp vẫn giữ lại, kể cả cặp sẽ báo lỗi context.
`token_buckets_config.json` và `token_buckets.json` lưu lịch thực tế, số lượng và
phân bố độ dài; data_info.json ban đầu giữ mô tả lịch khởi tạo lịch sử.
Resume tự giữ lịch token đã tạo, có thể tiếp tục xây lịch nếu bị ngắt giữa chừng.

```powershell
python -B -X utf8 model/Qwen/CoT/run.py --resume model/Qwen/CoT/runs/all_data_20261023_01 --batch-size 256 --token-buckets --cuda-cache-clear-every 16 --cuda-cache-budget-gib 4
```

`uniform_probe.py` chỉ đo câu giả có/không padding. Kiểm thử thứ tư xác nhận lịch
token bao phủ mọi cặp đúng một lần, không sửa bảng cặp và resume không ghi lại cặp
đã commit. CUDA Graph vẫn không dùng; suy luận tiếp tục qua model.generate().

Sau khi bật lịch token, đã thử lại batch 512, dùng 384 một thời gian rồi trở về 256
khi VRAM tổng quan sát khoảng 7,2/8 GiB. Đây chỉ là resource controls; model/prompt/
sampling/penalty/token cap/parser không đổi. `config.json` giữ batch khởi tạo lịch
sử, `progress.jsonl` và runtime_control.json ghi tham số thực tế.

Ở cuối run đã tạm giảm batch xuống 128 rồi trở lại 256 theo yêu cầu người dùng;
`resource_adjustment_*.json` ghi lịch sử. Không chạy lại dự đoán đã commit.
