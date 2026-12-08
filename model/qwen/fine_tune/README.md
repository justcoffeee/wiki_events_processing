# Qwen supervised fine-tuning

Các run độc lập, không ghi đè pipeline hoặc kết quả đã có.

- [LoRA 4 epoch, split theo nhân vật 70/15/15, seed 42](runs/sft_lora_4epochs_20261024_01/README.md)

Model nền `Qwen/Qwen2.5-0.5B-Instruct` từ cache local. Mã/config/data/split/log và
adapter thuộc riêng từng run. Đọc README của run để chạy tiếp hoặc tái lập vào
thư mục mới; chỉ completion.json cuối cùng xác nhận train + test + audit xong.
