import pandas as pd

from urllib.parse import urlparse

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
seen = set()

for url in all_urls:
    url = url.strip()

    # bỏ dòng rỗng
    if not url:
        continue

    # xóa ký tự < >
    url = url.replace("<", "").replace(">", "").strip()
    if not url:
        continue

    # chỉ giữ URL wikipedia hợp lệ
    try:
        parsed = urlparse(url)
    except Exception:
        continue
    if "wikipedia.org" not in parsed.netloc or "/wiki/" not in parsed.path:
        continue

    # dedup giữ thứ tự
    if url in seen:
        continue
    seen.add(url)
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