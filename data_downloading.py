import requests
import urllib.parse
import time
import random

from collections import deque

# =========================
# CONFIG
# =========================

API_URL = "https://vi.wikipedia.org/w/api.php"
HEADERS = {
    "User-Agent": "WikiDataFetcherBot/4.0 (research project)"
}
REQUEST_DELAY = 0.15
MAX_RETRIES = 3

# =========================
# HELPERS
# =========================
def build_wiki_url(title: str):
    formatted = urllib.parse.quote(
        title.replace(" ", "_")
    )
    return f"https://vi.wikipedia.org/wiki/{formatted}"

def is_valid_person_page(title: str):
    t = title.lower()
    bad_patterns = [
        "danh sách",
        "định hướng",
        "wikipedia:",
        "cổng thông tin:",
        "tập tin:",
        "biểu mẫu:",
        "template:",
    ]
    return not any(x in t for x in bad_patterns)


def fetch_category_members(category, cmcontinue=None):
    params = {
        "action": "query",
        "list": "categorymembers",
        "cmtitle": category,
        "cmlimit": "max",
        "cmnamespace": "0|14",
        "format": "json",
    }
    if cmcontinue:
        params["cmcontinue"] = cmcontinue
    for attempt in range(MAX_RETRIES):
        try:
            r = requests.get(
                API_URL,
                params=params,
                headers=HEADERS,
                timeout=20
            )
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        sleep_time = (2 ** attempt) + random.random()
        time.sleep(sleep_time)
    return None

# =========================
# MAIN CRAWLER
# =========================
def get_wiki_urls_deep_crawl(seed_categories,target_count,max_depth=3):
    urls = set()
    processed_categories = set()
    queue = deque()
    start_time = time.time()
    last_print = 0

    for cat in seed_categories:
        queue.append((cat, 0))

    while queue and len(urls) < target_count:
        current_cat, depth = queue.popleft()
        if current_cat in processed_categories:
            continue
            
        processed_categories.add(current_cat)
        
        if depth > max_depth:
            continue
            
        cmcontinue = None

        while len(urls) < target_count:
            data = fetch_category_members(
                current_cat,
                cmcontinue
            )
            if not data:
                break

            members = data.get(
                "query", {}).get(
                "categorymembers", [])
            random.shuffle(members)

            for item in members:
                title = item["title"]
                ns = item["ns"]
                # =====================
                # ARTICLE
                # =====================
                if ns == 0:
                    if is_valid_person_page(title):
                        before = len(urls)
                        urls.add(
                            build_wiki_url(title)
                        )
                        after = len(urls)
                        # Chỉ in khi có URL mới
                        if after > before:
                            # progress %
                            progress = (
                                after / target_count
                            ) * 100
                            elapsed = (
                                time.time() - start_time
                            )
                            speed = (
                                after / elapsed
                                if elapsed > 0 else 0
                            )
                            eta = (
                                (target_count - after) / speed
                                if speed > 0 else 0
                            )
                            # tránh spam terminal
                            if after - last_print >= 25:
                                last_print = after
                                print(
                                    f"[PROGRESS] "
                                    f"{after}/{target_count} "
                                    f"({progress:.2f}%) | "
                                    f"cats={len(processed_categories)} | "
                                    f"queue={len(queue)} | "
                                    f"speed={speed:.2f}/sec | "
                                    f"ETA={eta/60:.1f} min"
                                )
                # =====================
                # SUBCATEGORY
                # =====================
                elif ns == 14:
                    if title not in processed_categories:
                        queue.append(
                            (title, depth + 1)
                        )
                if len(urls) >= target_count:
                    break
            cmcontinue = data.get(
                "continue", {}
            ).get("cmcontinue")
            if not cmcontinue:
                break
            time.sleep(REQUEST_DELAY)

    elapsed = time.time() - start_time
    print("\n=========================")
    print("CRAWL FINISHED")
    print("=========================")
    print(f"Collected : {len(urls)} URLs")
    print(f"Categories: {len(processed_categories)}")
    print(f"Time      : {elapsed/60:.2f} minutes")
    print("=========================\n")
    return list(urls)[:target_count]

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
    target_count=20000,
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
with open(
    "wiki_people_urls.txt",
    "w",
    encoding="utf-8"
) as f:
    for url in all_urls:
        f.write(url + "\n")
print("\nSaved to wiki_people_urls.txt")