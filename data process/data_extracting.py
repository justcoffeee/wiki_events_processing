import pandas as pd
import requests
import urllib.parse
import re
import time
import threading
from datetime import date

from concurrent.futures import ThreadPoolExecutor, as_completed
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# Tuân thủ quy định giá trị nhỏ nhất
MIN_VAL = 1
BATCH_SIZE = 20  # giảm từ 50: batch 50 + bài dài (vd Hồ Chí Minh ~100KB)
# làm API trả extract rỗng / lỗi JSON. 20 cân bằng tốc độ + ổn định.
MAX_WORKERS = 8
BATCH_DELAY = 0.1  # nghỉ giữa các batch, thay vì sleep(1) mỗi title

# 1. Đọc dữ liệu từ file CSV
try:
    df_urls = pd.read_csv("wiki_people_urls.csv")
    danh_sach_url = df_urls['Link Wikipedia'].tolist()
except Exception:
    print("Không tìm thấy file wiki_people_urls.csv")
    danh_sach_url = []

# Trích xuất tiêu đề bài viết (API hiểu cả "_" nhưng chuẩn hóa về space)
titles = [urllib.parse.unquote(url.split("/wiki/")[-1]).replace("_", " ").strip() for url in danh_sach_url]
titles = [t for t in titles if t]

# Cấu hình API Wikipedia
WIKI_API_URL = "https://vi.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "SentenceExtractorBot/3.0 (https://kaggle.com) python-requests"}

# Regex biên dịch sẵn (tránh compile lại mỗi vòng lặp)
RE_HEADER = re.compile(r'==+.*?==+')
RE_SENT_SPLIT = re.compile(r'(?<=[.!?])\s+')
RE_YEAR = re.compile(r'\b(1[0-9]{3}|20\d{2})\b')

# Năm sự kiện không thể ở tương lai (kế hoạch/dự kiến không phải event đã xảy ra).
YEAR_MAX = date.today().year

# Session riêng mỗi thread (requests.Session không thread-safe)
_thread_local = threading.local()


def _get_session():
    s = getattr(_thread_local, "session", None)
    if s is None:
        s = requests.Session()
        s.headers.update(HEADERS)
        _retry = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
        s.mount("https://", HTTPAdapter(max_retries=_retry, pool_connections=2, pool_maxsize=2))
        _thread_local.session = s
    return s


def _fetch_single(title):
    """Fetch lẻ 1 title — dùng fallback khi batch trả extract rỗng."""
    params = {
        "action": "query",
        "prop": "extracts",
        "titles": title,
        "redirects": 1,
        "explaintext": 1,
        "format": "json",
    }
    try:
        res = _get_session().get(WIKI_API_URL, params=params, timeout=20)
        if res.status_code != 200:
            return None
        pages = res.json().get("query", {}).get("pages", {})
    except Exception:
        return None
    for page_info in pages.values():
        if "missing" in page_info:
            return None
        if page_info.get("extract"):
            return page_info
    return None


def _parse_extract(page_info):
    """Tách câu chứa năm từ 1 page. Trả về list dict."""
    extract = page_info.get("extract", "")
    raw_title = page_info.get("title", "").replace(" ", "_")
    if not extract:
        return []
    clean_extract = RE_HEADER.sub('', extract)
    sentences = RE_SENT_SPLIT.split(clean_extract)
    person_events = []
    seen_sentences = set()
    for sentence in sentences:
        sentence = sentence.strip().replace('\n', ' ')
        if len(sentence) < 20 or sentence in seen_sentences:
            continue
        year_matches = [int(y) for y in RE_YEAR.findall(sentence) if int(y) <= YEAR_MAX]
        if year_matches:
            # lấy năm HỢP LỆ cuối cùng: tránh câu "Sinh năm 1990, năm 2010..."
            # bị gán nhầm thành năm sinh; bỏ năm tương lai (kế hoạch, chưa xảy ra)
            year = year_matches[-1]
            person_events.append((year, sentence))
            seen_sentences.add(sentence)
    if len(person_events) < MIN_VAL:
        return []
    person_events.sort(key=lambda x: x[0])
    display_name = raw_title.replace('_', ' ')
    return [{
        "Nhân vật": display_name,
        "Năm": year,
        "Sự kiện chi tiết": sentence
    } for year, sentence in person_events]


def fetch_batch(batch_titles):
    """Fetch 1 batch trong 1 request duy nhất, fallback lẻ khi extract rỗng."""
    params = {
        "action": "query",
        "prop": "extracts",
        "titles": "|".join(batch_titles),
        "redirects": 1,
        "explaintext": 1,
        "exlimit": "max",
        "format": "json",
    }
    try:
        res = _get_session().get(WIKI_API_URL, params=params, timeout=20)
        if res.status_code != 200:
            print(f"HTTP {res.status_code} cho batch {batch_titles[0]}... Đang bỏ qua batch.")
            return []
        pages = res.json().get("query", {}).get("pages", {})
    except Exception as e:
        print(f"Lỗi batch bắt đầu {batch_titles[0] if batch_titles else '?'}: {e}")
        return []

    batch_results = []
    for page_info in pages.values():
        if "missing" in page_info:
            continue
        # bài dài trong batch hay bị trả extract rỗng -> fetch lẻ lại
        if not page_info.get("extract"):
            single = _fetch_single(page_info.get("title", ""))
            if single is None:
                continue
            page_info = single
        batch_results.extend(_parse_extract(page_info))
    return batch_results


def main():
    total_people = len(titles)
    if total_people == 0:
        print("Không trích xuất được câu văn nào chứa dữ kiện thời gian.")
        return
    print(f"Đang xử lý {total_people} nhân vật ({(total_people + BATCH_SIZE - 1) // BATCH_SIZE} batches)...")

    batches = [titles[i:i + BATCH_SIZE] for i in range(0, total_people, BATCH_SIZE)]
    all_results = []
    done = 0
    start = time.time()

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(fetch_batch, b): i for i, b in enumerate(batches)}
        for fut in as_completed(futures):
            try:
                all_results.extend(fut.result())
            except Exception as e:
                print(f"Lỗi worker: {e}")
            done += 1
            if done % 10 == 0 or done == len(batches):
                elapsed = time.time() - start
                speed = done / elapsed if elapsed > 0 else 0
                print(f"Tiến độ batch: {done}/{len(batches)} | "
                      f"events={len(all_results)} | {speed:.1f} batch/s")
            time.sleep(0)  # nhường lịch; rate-limit chính nằm ở server + retry
            # Delay nhẹ chống rate-limit (chia đều cho workers)
            if BATCH_DELAY:
                time.sleep(BATCH_DELAY / MAX_WORKERS)

    # 3. Xuất kết quả
    df_results = pd.DataFrame(all_results)

    if len(df_results) >= MIN_VAL:
        df_results.insert(0, 'STT', range(MIN_VAL, len(df_results) + MIN_VAL))
        # khớp với INPUT_FILE của data_filtering.py, đầu ra cuối pipeline là data.csv
        output_path = "result.csv"
        df_results.to_csv(output_path, index=False, encoding="utf-8-sig")
        print(f"\nHoàn tất. File được lưu tại: {output_path} ({len(df_results)} dòng)")
    else:
        print("Không trích xuất được câu văn nào chứa dữ kiện thời gian.")


if __name__ == "__main__":
    main()
