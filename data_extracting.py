import pandas as pd
import requests
import urllib.parse
import re
import time

# Tuân thủ quy định giá trị nhỏ nhất
MIN_VAL = 1

# 1. Đọc dữ liệu từ file CSV
try:
    df_urls = pd.read_csv("wiki_people_urls.csv")
    danh_sach_url = df_urls['Link Wikipedia'].tolist()
except Exception:
    print("Không tìm thấy file danh_sach_url_wikipedia.csv")
    danh_sach_url = []

# Trích xuất tiêu đề bài viết (Có thể điều chỉnh slice [:15] thành độ dài mong muốn)
titles = [urllib.parse.unquote(url.split("/wiki/")[-1]) for url in danh_sach_url]

# Cấu hình API Wikipedia
WIKI_API_URL = "https://vi.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "SentenceExtractorBot/3.0 (https://kaggle.com) python-requests"}

all_results = []

# Khởi tạo Session để tối ưu kết nối mạng
session = requests.Session()
session.headers.update(HEADERS)
total_people = len(titles)
count = 0
print(f"Đang xử lý {total_people} nhân vật...")
# 2. Xử lý từng nhân vật
for index, title in enumerate(titles, start=MIN_VAL):
    count+=1
    # in tiến độ realtime
    print(f"Đang xử lý: {index}/{total_people} nhân vật")
    params = {
        "action": "query",
        "prop": "extracts",
        "titles": title,
        "explaintext": MIN_VAL,
        "format": "json"
    }
    
    try:
        res = session.get(WIKI_API_URL, params=params, timeout=15)
        
        # Bắt lỗi HTTP nếu bị chặn
        if res.status_code != 200:
            print(f"Bị chặn ở {title} (Mã lỗi HTTP: {res.status_code}). Đang chờ phục hồi...")
            time.sleep(MIN_VAL * 5) # Nghỉ dài hơn nếu bị chặn
            continue
            
        pages = res.json().get("query", {}).get("pages", {})
        
        for page_id, page_info in pages.items():
            extract = page_info.get("extract", "")
            if not extract:
                continue
                
            clean_extract = re.sub(r'==+.*?==+', '', extract)
            sentences = re.split(r'(?<=[.!?])\s+', clean_extract)
            
            person_events = []
            seen_sentences = set()
            
            for sentence in sentences:
                sentence = sentence.strip().replace('\n', ' ')
                
                if len(sentence) < 20 or sentence in seen_sentences:
                    continue
                    
                year_match = re.search(r'\b(1[0-9]{3}|20[0-2][0-9])\b', sentence)
                
                if year_match:
                    year = int(year_match.group(1))
                    person_events.append((year, sentence))
                    seen_sentences.add(sentence)
            
            if len(person_events) >= MIN_VAL:
                person_events.sort(key=lambda x: x[0])
                
                for year, sentence in person_events:
                    all_results.append({
                        "Nhân vật": title.replace('_', ' '),
                        "Năm": year,
                        "Sự kiện chi tiết": sentence
                    })
                    
    except requests.exceptions.JSONDecodeError:
        print(f"Lỗi JSON ở {title}. Máy chủ trả về dữ liệu hỏng.")
    except Exception as e:
        print(f"Lỗi khi xử lý {title}: {e}")
               
    # Thời gian nghỉ bắt buộc giữa các lần gọi API để chống bị block
    time.sleep(MIN_VAL)

# 3. Xuất kết quả
df_results = pd.DataFrame(all_results)

if len(df_results) >= MIN_VAL:
    df_results.insert(0, 'STT', range(MIN_VAL, len(df_results) + MIN_VAL))
    
    output_path = "du_lieu.csv"
    df_results.to_csv(output_path, index=False, encoding="utf-8-sig")
    
    print(f"\nHoàn tất. File được lưu tại: {output_path}")
else:
    print("Không trích xuất được câu văn nào chứa dữ kiện thời gian.")