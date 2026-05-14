import pandas as pd

# =========================
# CẤU HÌNH
# =========================
INPUT_FILE = "wiki_people_urls.txt"
OUTPUT_FILE = "wiki_people_urls.csv"

MIN_VAL = 1

# =========================
# ĐỌC FILE TXT
# =========================
with open(INPUT_FILE, "r", encoding="utf-8") as f:
    all_urls = f.readlines()

# =========================
# LÀM SẠCH URL
# =========================
cleaned_urls = []

for url in all_urls:
    url = url.strip()

    # bỏ dòng rỗng
    if not url:
        continue

    # xóa ký tự < >
    url = url.replace("<", "").replace(">", "")

    cleaned_urls.append(url)

# =========================
# TẠO DATAFRAME
# =========================
df_urls = pd.DataFrame(cleaned_urls, columns=["Link Wikipedia"])

# thêm STT
df_urls.insert(0, "STT", range(MIN_VAL, len(df_urls) + MIN_VAL))

# =========================
# XUẤT CSV
# =========================
df_urls.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print(f"Đã xử lý {len(df_urls)} URL")
print(f"File kết quả: {OUTPUT_FILE}")