import requests
import urllib.parse
import time
import random
import threading

from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed

# =========================
# CONFIG
# =========================

API_URL = "https://vi.wikipedia.org/w/api.php"
HEADERS = {
    "User-Agent": "WikiDataFetcherBot/4.0 (research project)"
}
REQUEST_DELAY = 0.3  # delay giữa các page phân trang (tăng từ 0.05:
# Wikipedia vừa trả 429 khi crawl 8 luồng gắt -> phải lịch sự hơn)
CATEGORY_DELAY = 0.5  # nghỉ giữa các category để hạ tải API
MAX_RETRIES = 5  # tăng từ 3 để vượt qua đợt 429 ngắn
MAX_WORKERS = 4  # giảm từ 8: ít luồng song song -> ít bị throttle hơn
MAX_FAIL_REQUEUE = 2  # category lỗi mạng được xếp lại tối đa mấy lần

# Session riêng cho mỗi thread (keep-alive, connection pooling)
# requests.Session không thread-safe nên không dùng chung + lock
# (lock serialize request, làm MAX_WORKERS vô tác dụng)
_thread_local = threading.local()


def _get_session():
    s = getattr(_thread_local, "session", None)
    if s is None:
        s = requests.Session()
        s.headers.update(HEADERS)
        _thread_local.session = s
    return s

# =========================
# HELPERS
# =========================
_BAD_PATTERNS = (
    "danh sách",
    "định hướng",
    "thảo luận",
    "thành viên",
    "wikipedia:",
    "cổng thông tin:",
    "tập tin:",
    "biểu mẫu:",
    "template:",
)

def build_wiki_url(title: str):
    formatted = urllib.parse.quote(
        title.replace(" ", "_")
    )
    return f"https://vi.wikipedia.org/wiki/{formatted}"


def is_valid_person_page(title: str):
    t = title.lower()
    return not any(x in t for x in _BAD_PATTERNS)


def fetch_category_members(category, cmcontinue=None):
    params = {
        "action": "query",
        "list": "categorymembers",
        "cmtitle": category,
        "cmlimit": "max",
        "cmnamespace": "0|14",
        "maxlag": 5,  # để server tự điều tiết thay vì trả 429 đột ngột
        "format": "json",
    }
    if cmcontinue:
        params["cmcontinue"] = cmcontinue
    for attempt in range(MAX_RETRIES):
        try:
            r = _get_session().get(API_URL, params=params, timeout=20)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 503):
                # tôn trọng Retry-After của server (nếu có), tối đa 60s
                retry_after = float(r.headers.get("Retry-After", 0) or 0)
                wait = max((2 ** attempt) + random.random(), min(retry_after, 60))
                print(f"[THROTTLE] {category[:50]} HTTP {r.status_code}, nghi {wait:.1f}s (lan {attempt+1})")
                time.sleep(wait)
                continue
            return None  # lỗi 4xx khác: bỏ qua, không retry vô ích
        except Exception as e:
            print(f"[RETRY] {category[:50]} loi {type(e).__name__} (lan {attempt+1})")
        time.sleep((2 ** attempt) + random.random() * 0.5)
    print(f"[FAIL] {category[:60]}: het {MAX_RETRIES} lan thu, se xep lai sau")
    return None


def _drain_category(category):
    """Hút toàn bộ pages của 1 category (xử lý phân trang cmcontinue).
    Trả về (articles, subcats, ok). ok=False nếu có page lỗi mạng
    -> main sẽ xếp category này lại thay vì âm thầm bỏ qua.
    Chạy trong worker thread."""
    articles = []
    subcats = []
    cmcontinue = None
    ok = True
    while True:
        data = fetch_category_members(category, cmcontinue)
        if not data:
            ok = False
            break
        members = data.get("query", {}).get("categorymembers", [])
        for item in members:
            title = item["title"]
            ns = item["ns"]
            if ns == 0:
                if is_valid_person_page(title):
                    articles.append(build_wiki_url(title))
            elif ns == 14:
                subcats.append(title)
        cmcontinue = data.get("continue", {}).get("cmcontinue")
        if not cmcontinue:
            break
        time.sleep(REQUEST_DELAY)
    time.sleep(CATEGORY_DELAY)  # hạ tải giữa các category
    return articles, subcats, ok


# =========================
# MAIN CRAWLER
# =========================
def get_wiki_urls_deep_crawl(seed_categories, target_count, max_depth=3):
    urls = set()
    processed_categories = set(seed_categories)  # đánh dấu sớm để tránh enqueue trùng
    queue = deque((cat, 0) for cat in seed_categories)
    queue_set = set(seed_categories)
    start_time = time.time()
    last_print = 0
    lock = threading.Lock()
    fail_counts = {}  # category lỗi -> số lần xếp lại

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        while queue and len(urls) < target_count:
            # Lấy 1 batch category để crawl song song
            batch = []
            while queue and len(batch) < MAX_WORKERS and len(urls) < target_count:
                cat, depth = queue.popleft()
                queue_set.discard(cat)
                if depth > max_depth:
                    continue
                # processed_categories đã chứa seed; các subcat check lúc enqueue
                batch.append((cat, depth))

            if not batch:
                break

            futures = {pool.submit(_drain_category, cat): (cat, depth) for cat, depth in batch}
            for fut in as_completed(futures):
                cat, depth = futures[fut]
                try:
                    articles, subcats, ok = fut.result()
                except Exception:
                    articles, subcats, ok = [], [], False
                with lock:
                    if not ok:
                        # lỗi mạng/throttle: xếp lại sau, tối đa MAX_FAIL_REQUEUE lần
                        n = fail_counts.get(cat, 0)
                        if n < MAX_FAIL_REQUEUE:
                            fail_counts[cat] = n + 1
                            queue.append((cat, depth))
                            queue_set.add(cat)
                            print(f"[REQUEUE] {cat[:60]} (lan {n+1})")
                        else:
                            processed_categories.add(cat)
                        continue
                    processed_categories.add(cat)
                    for u in articles:
                        if len(urls) >= target_count:
                            break
                        urls.add(u)
                    if depth + 1 <= max_depth:
                        for s in subcats:
                            if s not in processed_categories and s not in queue_set:
                                queue.append((s, depth + 1))
                                queue_set.add(s)

                    after = len(urls)
                    if after - last_print >= 100 and after > 0:
                        last_print = after
                        progress = after / target_count * 100
                        elapsed = time.time() - start_time
                        speed = after / elapsed if elapsed > 0 else 0
                        eta = (target_count - after) / speed if speed > 0 else 0
                        print(
                            f"[PROGRESS] "
                            f"{after}/{target_count} "
                            f"({progress:.2f}%) | "
                            f"cats={len(processed_categories)} | "
                            f"queue={len(queue)} | "
                            f"speed={speed:.2f}/sec | "
                            f"ETA={eta/60:.1f} min"
                        )
                if len(urls) >= target_count:
                    break
            # Hủy futures thừa khi đã đủ target để dừng sớm
            if len(urls) >= target_count:
                for f in futures:
                    f.cancel()
                break

    elapsed = time.time() - start_time
    print("\n=========================")
    print("CRAWL FINISHED")
    print("=========================")
    print(f"Collected : {len(urls)} URLs")
    print(f"Categories: {len(processed_categories)}")
    print(f"Requeued-failed: {len(fail_counts)} cats")
    print(f"Time      : {elapsed/60:.2f} minutes")
    print("=========================\n")
    return list(urls)[:target_count]


def _save_urls(path, urls):
    with open(path, "w", encoding="utf-8") as f:
        for url in urls:
            f.write(url + "\n")


if __name__ == "__main__":
    # =========================
    # FAMOUS PEOPLE
    # =========================
    cats_famous = [
        "Thể_loại:Nguyên_thủ_quốc_gia",
        "Thể_loại:Chính_khách",
        "Thể_loại:Nhà_khoa_học",
        "Thể_loại:Diễn_viên",
        "Thể_loại:Ca_sĩ",
        "Thể_loại:Cầu_thủ_bóng_đá",
        "Thể_loại:Doanh_nhân",
        "Thể_loại:Nhà_văn",
        "Thể_loại:Đạo_diễn",
        "Thể_loại:Nhân_vật_lịch_sử",
    ]
    print("=== START FAMOUS PEOPLE CRAWL ===\n")
    urls_famous = get_wiki_urls_deep_crawl(
        seed_categories=cats_famous,
        target_count=55000,
        max_depth=3
    )

    # =========================
    # OBSCURE PEOPLE
    # =========================
    cats_obscure = [
        "Thể_loại:Nhà_côn_trùng_học",
        "Thể_loại:Nhà_khí_tượng_học",
        "Thể_loại:Nhà_thực_vật_học",
        "Thể_loại:Nhà_hải_dương_học",
        "Thể_loại:Nhà_ngôn_ngữ_học",
        "Thể_loại:Nhà_thư_viện_học",
        "Thể_loại:Nhà_cổ_sinh_vật_học",
        "Thể_loại:Nhà_thần_học",
    ]

    print("\n=== START OBSCURE PEOPLE CRAWL ===\n")
    print("Nghi 60s cho Wikipedia ha throttle truoc dot 2...")
    time.sleep(60)
    urls_obscure = get_wiki_urls_deep_crawl(
        seed_categories=cats_obscure,
        target_count=2000,
        max_depth=2
    )

    # =========================
    # MERGE
    # =========================
    all_urls = list(
        set(urls_famous + urls_obscure)
    )
    print(f"\nTOTAL UNIQUE URLS: {len(all_urls)}")

    # =========================
    # SAVE
    # =========================
    _save_urls("wiki_people_urls.txt", all_urls)
    print("\nSaved to wiki_people_urls.txt")
