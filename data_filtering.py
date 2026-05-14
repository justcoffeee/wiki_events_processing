import pandas as pd
from underthesea import sent_tokenize, pos_tag
import sys
import re
import requests
import time
import json
import os

INPUT_FILE = 'result.csv'
OUTPUT_FILE = 'data.csv'
CACHE_FILE = 'wikidata_cache.json'
MIN_SENTENCE_LENGTH = 15

# Tải cache từ file nếu có
if os.path.exists(CACHE_FILE):
    with open(CACHE_FILE, 'r', encoding='utf-8') as f:
        wikidata_cache = json.load(f)
else:
    wikidata_cache = {}

def save_cache():
    with open(CACHE_FILE, 'w', encoding='utf-8') as f:
        json.dump(wikidata_cache, f, ensure_ascii=False, indent=4)

def clean_sentence_start(text):
    """Xóa dấu chấm tròn, gạch đầu dòng và ký tự lạ đầu câu."""
    text = re.sub(r'^[^a-zA-ZÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚĂĐĨŨƠàáâãèéêìíòóôõùúăđĩũơƯĂÂÊÔƠƯ\d]+', '', text)
    return text.strip()

def is_garbage_line(text):
    text_lower = text.lower()
    garbage_keywords = [
        'isbn', 'issn', 'wayback machine', 'pdf-datei', 'mb', 
        'lưu trữ ngày', 'nxb', 'nhà xuất bản', 'trang web', 
        'council', 'lưu trữ tại', 'chỉnh sửa tại', 'truy cập ngày'
    ]
    if any(word in text_lower for word in garbage_keywords):
        return True
    if re.search(r'isbn\s*[\d-]{10,}', text_lower):
        return True
    if re.search(r'\d{4}-\d{4}', text) or re.search(r'\d+,\d+\s*mb', text_lower):
        return True
    return False

def is_reference_like(text):
    text = text.strip()
    if re.match(r'^\d{4}\s+[A-Z]', text): return True

    text_lower = text.lower()
    # Nếu câu quá ngắn và có nhiều dấu ngoặc đơn/trích dẫn thường là nguồn tham khảo
    if len(text.split()) < 10 and (text.count('(') > 0 or text.count('"') > 0):
        return True

    ref_keywords = ['journal', 'press', 'publisher', 'university', 'edition', 'vol.', 'pp.', 'retrieved', 'archived']
    if any(k in text_lower for k in ref_keywords):
        return True
    return False

def is_intro_definition_sentence(text, person_name):
    text_lower = text.lower()
    # Các pattern nhận diện câu định nghĩa (giới thiệu chung)
    intro_patterns = [
        r'sinh ngày .*? là', r'tên khai sinh là', r'thường được biết đến với',
        r'nghệ danh', r'là một\s+', r'là (nam|nữ)\s+', r'là nhà\s+',
        r'là người\s+', r'là cựu\s+', r'là\s+(diễn viên|ca sĩ|doanh nhân|cầu thủ|chính trị gia|tác giả|đạo diễn|nhà khoa học)'
    ]
    return any(re.search(p, text_lower) for p in intro_patterns)

def is_valid_person_name(name):
    name = str(name).strip()
    if not name or len(name) < 2: return False
    if name in wikidata_cache: return wikidata_cache[name]

    search_url = "https://www.wikidata.org/w/api.php"
    
    # Danh sách ưu tiên các ngôn ngữ để tìm kiếm
    for lang in ["vi", "zh", "en"]:
        params = {
            "action": "wbsearchentities",
            "format": "json",
            "language": lang,
            "search": name,
            "limit": 5  # Tăng lên 5 để tránh bỏ lỡ thực thể người ở vị trí 2, 3
        }
        headers = {"User-Agent": "MyDataBot/1.0 (contact: your-email@example.com)"}

        try:
            response = requests.get(search_url, params=params, headers=headers, timeout=5)
            data = response.json()
            
            if "search" in data:
                for item in data["search"]:
                    entity_id = item["id"]
                    
                    # Truy cập chi tiết thực thể để check P31 (Instance of)
                    detail_url = f"https://www.wikidata.org/wiki/Special:EntityData/{entity_id}.json"
                    res = requests.get(detail_url, headers=headers, timeout=5)
                    ent_data = res.json()
                    
                    claims = ent_data["entities"][entity_id].get("claims", {})
                    
                    # P31: instance of, Q5: human
                    if "P31" in claims:
                        for claim in claims["P31"]:
                            val = claim.get("mainsnak", {}).get("datavalue", {}).get("value", {}).get("id")
                            if val == "Q5": 
                                wikidata_cache[name] = True
                                return True
            time.sleep(0.2) # Nghỉ một chút để tránh bị rate limit
        except:
            continue

    wikidata_cache[name] = False
    return False

def has_verb(text):
    """Sử dụng underthesea để check động từ - bước này nặng nên để sau cùng."""
    try:
        tags = pos_tag(text)
        return any(tag == 'V' for word, tag in tags)
    except: return False

def is_related(text, person_name):
    text_lower = text.lower()
    # Tách tên để bắt các từ quan trọng (ví dụ: "Nguyễn Huệ" bắt được "Huệ")
    main_name = re.sub(r'\(.*\)', '', person_name).strip().lower()
    name_parts = [p for p in main_name.split() if len(p) > 2] # Chỉ lấy từ có nghĩa
    
    pronouns = ['ông', 'bà', 'anh', 'chị', 'hắn', 'y', 'vị']
    keywords = [main_name] + name_parts + pronouns
    
    # Check xem có chứa ít nhất 1 từ định danh nhân vật không
    return any(f" {kw} " in f" {text_lower} " for kw in keywords)

def process_data():
    try:
        df = pd.read_csv(INPUT_FILE)
    except Exception as e:
        print(f"Lỗi: {e}")
        return

    # Lọc danh sách nhân vật duy nhất trước
    unique_names = df['Nhân vật'].dropna().unique()
    valid_people = set()
    
    print("--- Đang kiểm tra Wikidata ---")
    for i, name in enumerate(unique_names):
        if is_valid_person_name(name):
            valid_people.add(name)
        if i % 10 == 0: # Cứ 10 người thì lưu cache một lần cho chắc
            save_cache()
        sys.stdout.write(f"\rTiến độ: {i+1}/{len(unique_names)}")
    save_cache()

    new_rows = []
    content_col = 'Sự kiện chi tiết' if 'Sự kiện chi tiết' in df.columns else 'Sự kiện'

    print("\n--- Đang xử lý nội dung câu ---")
    for idx, row in df.iterrows():
        full_name = str(row['Nhân vật'])
        if full_name not in valid_people: continue

        content = str(row[content_col])
        sentences = sent_tokenize(content)

        for s in sentences:
            s_clean = clean_sentence_start(s)
            
            # --- BỘ LỌC NHANH (Regex/String) ---
            if len(s_clean) < MIN_SENTENCE_LENGTH: continue
            if is_garbage_line(s_clean): continue
            if is_reference_like(s_clean): continue
            if is_intro_definition_sentence(s_clean, full_name): continue
            if not is_related(s_clean, full_name): continue
            
            # --- BỘ LỌC CHẬM (NLP) ---
            if has_verb(s_clean):
                new_rows.append({
                    'Nhân vật': full_name,
                    'Năm': row['Năm'],
                    'Sự kiện': s_clean
                })
        
        sys.stdout.write(f"\rDòng: {idx+1}/{len(df)}")

    # Gộp và lọc số lượng
    if new_rows:
        final_df = pd.DataFrame(new_rows)
        final_df = (final_df.groupby('Nhân vật').filter(lambda x: len(x) >= 5)
                            .groupby('Nhân vật').head(15))
        final_df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
        print(f"\nXong! File lưu tại {OUTPUT_FILE}")

if __name__ == "__main__":
    process_data()