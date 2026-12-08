import pandas as pd
from underthesea import sent_tokenize, pos_tag
import sys
import re
import requests
import time
import json
import os
import threading
import unicodedata
from datetime import date

from concurrent.futures import ThreadPoolExecutor, as_completed
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

INPUT_FILE = 'result.csv'
OUTPUT_FILE = 'data.csv'
CACHE_FILE = 'wikidata_cache.json'
MIN_SENTENCE_LENGTH = 15
MIN_EVENTS_PER_PERSON = 5  # mỗi người giữ tối thiểu 5 sự kiện
MAX_EVENTS_PER_PERSON = 15
MAX_WORKERS = 8

# --- Session dùng chung (keep-alive) ---
_session = requests.Session()
_session.headers.update({"User-Agent": "MyDataBot/1.0 (contact: your-email@example.com)"})
_retry = Retry(total=3, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504])
_session.mount("https://", HTTPAdapter(max_retries=_retry, pool_connections=MAX_WORKERS, pool_maxsize=MAX_WORKERS))

# Tải cache từ file nếu có
if os.path.exists(CACHE_FILE):
    with open(CACHE_FILE, 'r', encoding='utf-8') as f:
        wikidata_cache = json.load(f)
else:
    wikidata_cache = {}

_cache_lock = threading.Lock()

def save_cache():
    with _cache_lock:
        snapshot = dict(wikidata_cache)
    with open(CACHE_FILE, 'w', encoding='utf-8') as f:
        json.dump(snapshot, f, ensure_ascii=False, indent=4)

# --- Regex biên dịch sẵn ---
# Xóa ký tự lạ đầu câu (bullet •, gạch -, ngoặc...). Dùng [^\w] Unicode thay vì
# liệt kê tay từng chữ (bản cũ thiếu Ả/Ở/ố/Ệ... nên ăn mất chữ cái đầu:
# 'Ảnh hưởng' -> 'nh hưởng'). \w đã gồm mọi chữ cái Unicode + số.
RE_CLEAN_START = re.compile(r'^[^\w]+', re.UNICODE)
RE_ISBN = re.compile(r'isbn\s*[\d-]{10,}', re.IGNORECASE)
RE_RANGE = re.compile(r'\d{4}-\d{4}')
RE_MB = re.compile(r'\d+,\d+\s*mb', re.IGNORECASE)
RE_REF_START = re.compile(r'^\d{4}\s+[A-Z]')
RE_PARENS = re.compile(r'\(.*\)')
# Cặp 'Genus species' dài kiểu danh pháp Latin (loài, tác phẩm tiếng Latin...).
# Câu sự kiện thật hiếm khi chứa ≥4 cặp này; đo trên data.csv (154k dòng):
# 15/15 câu vượt ngưỡng đều là dump liệt kê (loài, vai diễn, sách...).
RE_LATIN_BINOMIAL = re.compile(r'\b[A-Z][a-z]{5,}\s+[a-z]{5,}\b')
ENUM_DUMP_THRESHOLD = 4
# Năm trong ngoặc: dấu hiệu liệt kê tác phẩm/phim/tour ('Title (1998), ...').
RE_YEAR_PAREN = re.compile(r'\([^()]*\b\d{4}\b[^()]*\)')
YEAR_LIST_THRESHOLD = 4
# Ngoặc năm chỉ là chú thích niên hiệu ('năm Càn Long thứ 20 (1755)') -> sự kiện
# thật (phong tước, cách chức...), phải TRỪ ra trước khi đếm.
RE_ERA_GLOSS = re.compile(
    r'(Khang Hi|Càn Long|Ung Chính|Gia Khánh|Đạo Quang|Hàm Phong|Đồng Trị|Quang Tự|'
    r'Tuyên Thống|Thuận Trị|Gia Long|Minh Mạng|Thiệu Trị|Tự Đức|Đồng Khánh|Thành Thái|'
    r'Duy Tân|Khải Định|Bảo Đại|Minh Trị|Đại Chính|Chiêu Hòa|Bình Thành|Lệnh Hòa|'
    r'Hồng Vũ|Vĩnh Lạc|Gia Tĩnh|Vạn Lịch|Chính Đức|Hồng Trị|Hồng Đức|Cảnh Hưng|Quang Trung|'
    r'Cảnh Thịnh|niên hiệu|năm thứ\s+\d+)[^\n(]{0,30}\(\d{4}\)'
)
INTRO_PATTERNS = re.compile(
    r'sinh ngày|sinh năm|chào đời|năm sinh|tên khai sinh|được biết đến với|'
    r'còn được gọi là|còn gọi là|nghệ danh|tên thật là|tên đầy đủ là'
)
INTRO_ROLE_PATTERN = re.compile(
    r'\blà\s+(một\s+)?(nam|nữ|nhà|người|cựu|diễn viên|ca sĩ|doanh nhân|cầu thủ|chính trị gia|tác giả|đạo diễn|nhà khoa học|'
    r'họa sĩ|nhạc sĩ|nghệ sĩ|nhà báo|người mẫu|tổng thống|thủ tướng|chủ tịch|giáo sư|tiến sĩ|bác sĩ|luật sư|thẩm phán|kỹ sư|kiến trúc sư|phi công|nhà giáo|giáo viên|giảng viên|nhà nghiên cứu|nhà hoạt động|anh hùng|chính khách|quan chức|ngoại giao|đại sứ|bộ trưởng|nghị sĩ|sĩ quan|tướng|chiến sĩ|liệt sĩ|huấn luyện viên|trọng tài|võ sĩ|kỳ thủ|tay đua|tay vợt|tu sĩ|linh mục|mục sư|giám mục|giáo hoàng|hòa thượng|thiền sư|nông dân|công nhân|thợ|đầu bếp|y tá|phóng viên|người dẫn chương trình|phát thanh viên|bình luận viên|biên kịch|biên tập viên|nhiếp ảnh gia|lập trình viên|nhà phát triển|thiết kế|diễn viên hài|nghệ sĩ hài|ảo thuật gia|blogger|vlogger|streamer|sử gia|triết gia|nhà phê bình|tỷ phú|nhà đầu tư|nhà từ thiện|vận động viên)\b'
)
# 'là một trong/những/số...' là sự kiện xếp hạng (vd 'là một trong 10 học trò'),
# KHÔNG phải định nghĩa -> loại trừ trước.
INTRO_EVENT_GUARD = re.compile(r'\blà\s+một\s+(trong|những|số)\b')
# Từ/cụm báo mốc thời gian-bối cảnh: nếu đứng TRƯỚC 'là <vai>' thì đó là sự kiện
# trong 1 năm cụ thể ('Năm 2010, ông là đạo diễn phim X'), không phải định nghĩa.
INTRO_BEFORELINK = frozenset(
    """năm tháng ngày giờ tuần lúc hồi dịp mùa xuân hạ thu đông khi sau trước trong tại vào từ đến giữa cuối đầu""".split()
)
GARBAGE_KEYWORDS = (
    'isbn', 'issn', 'wayback machine', 'pdf-datei', 'mb',
    'lưu trữ ngày', 'nxb', 'nhà xuất bản', 'trang web',
    'council', 'lưu trữ tại', 'chỉnh sửa tại', 'truy cập ngày',
    'bản mẫu',  # rác template wiki ('Bản mẫu:Đội hình...') dính vào câu
)
REF_KEYWORDS = ('journal', 'press', 'publisher', 'university', 'edition', 'vol.', 'pp.', 'retrieved', 'archived')
RE_VOL_ISSUE = re.compile(r'quyển\s+\d+\s+số')
# Trích dẫn khoa học ('doi:10.1016/...', 'PMID:15003624', 'et al.'). BẮT BUỘC biên
# từ \b: substring thô 'doi' dính cả tên cầu thủ Odoi/Hudson-Odoi; DOI chuẩn nhận
# diện bằng '10.xxxx/'. KHÔNG cho 'arxiv' vào: 'đăng bản thảo trên arXiv' là event thật.
RE_CITATION = re.compile(r'\bdoi\b|\bpmid\b|\bpmc\b|\bet al\.?|10\.\d{3,}/', re.IGNORECASE)
# Mục thư mục sách/thư mục tác phẩm ('A P J Abdul Kalam: The Visionary of India
# by K Bhushan, G Katyal; A P H Pub Corp, 2002.'): có tên nhân vật nên qua related,
# tagger có thể gán bừa verb nên qua has_verb. KHÔNG mở rộng REF_KEYWORDS bằng
# 'inc/corp/pub' vì dính nhầm sự kiện thật ('chủ tịch công ty Digital Pathways, Inc.').
BIB_PHRASES = ('bibliography', 'discography', 'filmography', 'published by', 'edited by',
               'written by', 'authored by', 'compiled by', 'translated by')
RE_BIB_TAIL = re.compile(r';[^;]{5,120}\b(1[0-9]{3}|20\d{2})\b\.?$')
# Tên NXB tiếng Anh: 'My Journey ... by A P J Abdul Kalam; August 2013 by the Rupa
# Publication.' né luật đuôi-năm vì NXB đứng SAU ngày tháng. Cần cả 3: 'by' + ';'
# + tên NXB — thiếu 1 thì thôi ('Flower by Kenzo' là event thật, không NXB).
BIB_PUBLISHERS = frozenset({"publication", "publisher", "books", "collins", "penguin", "harper",
                            "rupa", "simon", "schuster", "macmillan", "random house", "hachette",
                            "bloomsbury", "wiley", "springer", "elsevier", "routledge", "pearson",
                            "doubleday", "knopf", "viking", "norton", "bantam", "pocket"})
# Chỉ giữ đại từ tự xưng ngôi 3 (người viết chỉ nhân vật chính).
# ĐÃ LOẠI: họ/em/mình (mơ hồ), vợ/chồng (chỉ người khác).
SELF_PRONOUNS = {'ông', 'bà', 'anh', 'chị', 'cô', 'bác', 'chú', 'cậu', 'cụ', 'ngài'}
# Họ phổ biến + tên đệm phổ biến: khớp 1 token này KHÔNG đủ kết luận liên quan
# (vd 'nguyễn' có ở hàng triệu người; câu về Nguyễn Du trong bài Nguyễn Văn Thọ
# trước đây bị giữ nhầm chỉ vì chung chữ 'nguyễn').
COMMON_TOKENS = frozenset("""nguyễn trần lê phạm hoàng huỳnh phan vũ võ đặng bùi đỗ hồ ngô dương lý
trịnh trương đoàn tạ tống cao đinh lương triệu chu mai lâm quách từ hàn giang hà thạch tăng hứa kiều tiêu lữ tào
khương doãn nông âu sử tôn nghiêm văn thị minh anh đức công hữu xuân thanh hồng quốc đình ngọc kim quang tuấn mạnh
trung hiếu nghĩa trí thành chiến thắng tiến dũng hải sơn nam thế gia bảo phúc tài lộc thọ khang ninh bình an khánh
linh hương lan huệ phương thảo hằng nga dung loan mai cúc quỳnh trâm anh tú tài tuấn kiệt hùng cường long phụng vân""".split())
# Bổ sung: 'xứ' (tước hiệu địa danh: xứ Provence/Wales... — câu về người khác có
# 'xứ Brittany' từng lọt chỉ vì chung chữ này) + tiểu từ tên ngoại quốc
# (de/van/von/ibn...) cũng chung hàng loạt tên và văn bản Pháp/Đức.
COMMON_TOKENS = COMMON_TOKENS | frozenset(
    """xứ de la le les du des van von der den het ten ter zur zum vom af av ap ab di del della
    el al ibn bin bint ben dos das os as en et mac fitz san santa santo saint st ste sr jr""".split()
)
# Bổ sung 2: 'của' (giới từ 'of' — câu 'con trai của ông' từng khớp bừa tên
# 'Abbas I của Ai Cập') + tên nước/vùng trong tước hiệu ('Ai Cập', 'Ba Tư', 'Pháp'...:
# câu nhắc 'nước Pháp' không phải sự kiện của vua Pháp). Cơ chế an toàn: tên chỉ còn
# toàn chữ phổ biến thì fallback vẫn giữ token cuối làm neo nên không mất recall.
COMMON_TOKENS = COMMON_TOKENS | frozenset(
    """của ai cập pháp anh mỹ nga nhật hàn thái lào ý tây ban nha bồ đào ấn độ hy lạp
    ba tư la mã thổ nhĩ kỳ""".split()
)
# Từ thân tộc/dòng họ: câu có người khác + từ này + không tín hiệu subject => viết về người khác
KINSHIP_WORDS = frozenset("""cha mẹ bố thầy u vợ chồng con trai gái dâu rể cháu chắt nội ngoại gia đình dòng
họ thân sinh phụ mẫu huynh đệ tỷ muội phu thê tẩu anh chị em bạn""".split())
_W = r'[^\W\d_]'  # 1 ký tự chữ Unicode (bắt được ễ/ệ/ỡ... mà class liệt kê tay hay sót)
RE_WORD = re.compile(_W + r'+')
# Lời thoại trích dẫn ở ĐẦU câu: tách câu không cắt trong ngoặc kép nên
# '"Tôi sẽ làm được!"" Tháng 9 năm 2008, ...' dính thành 1 câu, năm 2008 của
# vế sau khiến cả cụm lọt cửa. Chỉ cắt quote chứa !/? (câu cảm/thán).
RE_LEADING_QUOTE_SPEECH = re.compile(r'^\s*"[^"]*[!?][^"]*"\s*')
RE_YEAR_ANY = re.compile(r'\b(1[0-9]{3}|20\d{2})\b')
# Nền tảng chỉ xuất hiện trong mục liên kết ngoài / trích dẫn của wiki.
LINK_PLATFORMS = ("facebook", "instagram", "tiktok", "youtube", "soundcloud", "spotify",
                  "twitter", "threads", "zalo", "vimeo", "twitch", "weibo", "douban",
                  "flickr", "tumblr", "pinterest", "discord", "telegram", "myspace",
                  "dailymotion", "musicbrainz", "allmusic", "deezer", "tidal", "bandcamp",
                  "linkedin", "imdb", "discogs", "sina weibo", "apple music")
RE_LINK_CAND = re.compile(r'(\S+(?:\s+\S+){0,2})\s+trên\s+(\S+)', re.IGNORECASE)
# Nền tảng thuần link-section ('trên IMDb/Discogs...'): chỉ xuất hiện trong mục
# liên kết ngoài/trích dẫn, câu sự kiện thật không bao giờ viết vậy (câu thật
# viết 'điểm cao trên IMDb' với từ thường trước 'trên' nên thoát). Gặp 1 cái
# cũng cắt, không cần đợi đủ 2 như nền tảng chung (YouTube/TikTok...).
PURE_LINK_PLATFORMS = frozenset({"imdb", "discogs", "sina weibo", "apple music", "deezer",
                                 "musicbrainz", "allmusic", "culture.pl", "wikimedia commons"})
RE_PURE_LINK = re.compile(r'(\S+(?:\s+\S+){0,2})\s+(?:trên|tại|at)\s+(\S+(?:\s+\S+)?)', re.IGNORECASE)
# Năm sự kiện không thể ở tương lai (data.csv hiện có năm 2057!). Năm > hiện tại
# là kế hoạch/dự kiến, không phải event đã xảy ra -> bỏ qua khi chốt năm.
YEAR_MAX = date.today().year


def pick_event_year(text):
    """Năm của event = năm HỢP LỆ (<= hiện tại) CUỐI cùng trong câu.
    Trả None nếu câu không có năm nào đã xảy ra -> câu đó không phải event."""
    years = [int(y) for y in RE_YEAR_ANY.findall(text) if int(y) <= YEAR_MAX]
    return years[-1] if years else None
RE_PRONOUN_AS_TITLE = re.compile(r'\b(ông|bà|anh|chị|cô|bác|chú|cậu|cụ|ngài)\s+([^\W\d_]+)', re.IGNORECASE)


def _strip_pronoun_title(text):
    """Xóa đại từ khi nó là danh xưng ('bà Nguyễn', 'ông Trần') chứ không phải
    đại từ nhân xưng ('Ông mất...', 'ông cùng Lê Lợi...')."""
    def _rep(m):
        nxt = m.group(2)
        return ' ' if nxt and nxt[0].isupper() else m.group(0)
    return RE_PRONOUN_AS_TITLE.sub(_rep, text)


def _has_cap_sequence(text):
    """Prefilter rẻ: có ≥2 từ viết hoa liên tiếp (dấu hiệu tên riêng) mới đáng gọi NER."""
    run = 0
    for m in RE_WORD.finditer(text):
        if m.group(0)[0].isupper():
            run += 1
            if run >= 2:
                return True
        else:
            run = 0
    return False
_NONWORD = re.compile(r'[^\w\s]', re.UNICODE)

def clean_sentence_start(text):
    """Xóa dấu chấm tròn, gạch đầu dòng và ký tự lạ đầu câu."""
    text = unicodedata.normalize('NFC', text)
    return RE_CLEAN_START.sub('', text).strip()

def strip_leading_quote_speech(text):
    """Bỏ lời thoại trích dẫn dính ở ĐẦU câu, giữ phần sự kiện còn lại:
    '"Tôi sẽ làm được!"" Tháng 9 năm 2008, ...' -> 'Tháng 9 năm 2008, ...'.
    Chỉ cắt khi phần còn lại vẫn chứa năm (đúng năm sự kiện) — nếu năm nằm
    trong chính lời thoại thì câu đó không phải sự kiện tiểu sử -> bỏ hẳn.
    Quote giữa câu (tên bài 'Burnitup!') giữ nguyên."""
    m = RE_LEADING_QUOTE_SPEECH.match(text)
    if not m:
        return text
    rest = text[m.end():]
    if RE_YEAR_ANY.search(rest):
        return rest
    return ""

def _is_proper_token(tok):
    t = tok.lstrip('"\'«»“”‘’(‘')
    return bool(t) and not t[0].islower()  # tên riêng/số ('52Hz','Anh'), loại 'lượt xem','xu hướng'

def strip_trailing_link_list(text):
    """Cắt đuôi liệt kê liên kết ngoài wiki ('52Hz trên Facebook ... trên TikTok',
    '... Danh sách đĩa nhạc ... trên Discogs', rác template '{{...}}').
    - Chuỗi 'Tên trên Platform' chung cần ≥2 mắt xích mới cắt (1 cái lẻ có thể là legit).
    - Đuôi thuần link ('Ada Falcon trên IMDb', 'tại Wikimedia Commons'): 1 cái cũng cắt.
    - Câu sự kiện thật ('14 triệu lượt xem trên YouTube') có từ thường trước
      'trên' nên không khớp, giữ nguyên.
    Phần đầu còn lại vẫn phải qua đủ các cửa (năm, related, verb) ở dưới."""
    low = text.lower()
    if 'discogs' in low:
        i = low.find('discogs')
        j = low.rfind('trên', 0, i)
        text = text[:j if j != -1 else i]
    b, e = text.find('{{'), text.find('}}')
    cut = min([x for x in (b, e) if x != -1], default=-1)
    if cut != -1:
        text = text[:cut]
    # Đuôi thuần link ('Ada Falcon trên IMDb'): 1 cái cũng cắt, làm TRƯỚC để
    # khối danh sách bên dưới tính trên text đã gọn.
    for m in RE_PURE_LINK.finditer(text):
        prev = m.group(1).split()[-1]
        plat = m.group(2).strip('"\'«»“”‘’(‘').strip('(),.:;!?').lower()
        if _is_proper_token(prev) and plat in PURE_LINK_PLATFORMS:
            text = text[:m.start(1)]
            break
    links = []
    for m in RE_LINK_CAND.finditer(text):
        prev = m.group(1).split()[-1]
        plat = m.group(2).strip('"\'«»“”‘’(‘').strip('(),.:;!?')
        if _is_proper_token(prev) and plat and not plat[0].islower():
            links.append((m.start(1), plat.lower()))
    known = [s for s, p in links if p in LINK_PLATFORMS]
    # Danh sách link (>=2 nền tảng đã biết) -> cắt từ mắt xích proper ĐẦU TIÊN
    # đứng trước/cùng cụm (kể cả platform lạ như DAO), để đầu còn lại sạch hẳn.
    if len(known) >= 2:
        text = text[:min(s for s, _ in links if s <= known[0])]
    return text

def is_bibliography(text):
    """Mục thư mục sách/tác phẩm, không phải event ('... by K Bhushan; A P H Pub Corp, 2002.').
    Đo trên data.csv: ' by + Tên' 128 câu, 'NXB' 84 câu — nhưng chặn bừa 'inc/corp'
    sẽ giết sự kiện thật ('chủ tịch công ty Digital Pathways, Inc.'), nên chỉ bắt
    3 dạng chắc ăn: cụm thể loại, cụm credit tiếng Anh, đuôi 'by...; NXB, năm'."""
    low = text.lower()
    if any(p in low for p in BIB_PHRASES):
        return True
    if ' by ' in low and RE_BIB_TAIL.search(text.strip()):
        return True
    if ' by ' in low and ';' in text and any(p in low for p in BIB_PUBLISHERS):
        return True
    return False

def is_garbage_line(text):
    text_lower = text.lower()
    if any(word in text_lower for word in GARBAGE_KEYWORDS):
        return True
    if RE_ISBN.search(text_lower):
        return True
    if RE_RANGE.search(text) or RE_MB.search(text_lower):
        return True
    return False

def is_reference_like(text):
    text = text.strip()
    if RE_REF_START.match(text):
        return True
    text_lower = text.lower()
    if len(text.split()) < 10 and (text.count('(') > 0 or text.count('"') > 0):
        return True
    if any(k in text_lower for k in REF_KEYWORDS):
        return True
    if RE_CITATION.search(text):
        return True
    # Trích dẫn tạp chí không DOI ('Trends Cell Biol., quyển 14 số 3...').
    # Đánh số quyển+số KHÔNG bao giờ xuất hiện trong câu sự kiện thường.
    if RE_VOL_ISSUE.search(text):
        return True
    return False

def is_enumeration_dump(text):
    """Dump liệt kê tên Latin ('Chaetogastra goudotii ... (Charles Naudin đặt tên)...').
    Lọt qua các cửa trước vì có tên nhân vật + động từ 'đặt'. Ngưỡng 4 đã kiểm
    chứng: câu sự kiện thường không bao giờ đạt."""
    return len(RE_LATIN_BINOMIAL.findall(text)) >= ENUM_DUMP_THRESHOLD

def is_year_list_dump(text):
    """Dump liệt kê tác phẩm/tour ('A (1998), B (2000)...', filmography...).
    Đo trên data.csv: ~1000 câu vượt ngưỡng toàn là list, trừ 3 câu niên hiệu
    (Càn Long/Khang Hi...) là sự kiện thật nên trừ ngoặc niên hiệu ra trước."""
    total = len(RE_YEAR_PAREN.findall(text))
    if total < YEAR_LIST_THRESHOLD:
        return False
    era = len(RE_ERA_GLOSS.findall(text))
    return (total - era) >= YEAR_LIST_THRESHOLD

# Dump liệt kê tên đa ngữ ('tiếng Đức: ...; tiếng Hà Lan: ...; tiếng Anh: ...;
# tên đầy đủ: ...'): mở đầu bài wiki, không phải event. Câu sự kiện thật không
# bao giờ ghi tên 2+ thứ tiếng.
RE_LANG_LABEL = re.compile(r'tiếng\s+[^\W\d_]+\s*:')

def is_lang_list_dump(text):
    return len(RE_LANG_LABEL.findall(text.lower())) >= 2

def is_intro_definition_sentence(text, person_name):
    """Bắt câu định nghĩa mở đầu ('X (...) là người/nhà...').
    Bản cũ yêu cầu 'không chứa năm' nên câu nào có năm sinh/năm mất trong
    ngoặc cũng thoát (vd Paddy Crosbie ... là người Ailen...).
    Logic mới: 'là <vai>' là định nghĩa khi nó là vị ngữ ĐẦU TIÊN của câu
    (bỏ phần ngày tháng trong ngoặc, trước nó không có mốc thời gian); còn
    'Năm 2010, ông là đạo diễn...' hay 'là một trong...' là sự kiện -> giữ."""
    head = text.lower()[:150]
    if INTRO_PATTERNS.search(head):
        return True
    if INTRO_EVENT_GUARD.search(head):
        return False
    # bỏ (ngày sinh - ngày mất) trong ngoặc để 'là' lộ ra là vị ngữ đầu
    deparen = RE_PARENS.sub(' ', head)
    m = INTRO_ROLE_PATTERN.search(deparen)
    if not m:
        return False
    before = deparen[:m.start()]
    if re.search(r'\d', before):
        return False
    if any(f" {w} " in f" {before} " for w in INTRO_BEFORELINK):
        return False
    return True

def _check_entity_is_human(entity_ids):
    """Check entity Wikidata có phải người (P31=Q5).
    Chỉ chấp nhận khi kết quả ĐẦU TIÊN là người — tránh false-positive
    khi tên trùng với địa danh/tác phẩm nhưng có người cùng tên ở hạng 2-5."""
    if not entity_ids:
        return False
    first_id = entity_ids[0]
    try:
        r = _session.get(
            "https://www.wikidata.org/w/api.php",
            params={
                "action": "wbgetentities",
                "ids": first_id,
                "props": "claims",
                "format": "json",
            },
            timeout=10,
        )
        data = r.json()
        ent = data.get("entities", {}).get(first_id, {})
        for claim in ent.get("claims", {}).get("P31", []):
            val = claim.get("mainsnak", {}).get("datavalue", {}).get("value", {}).get("id")
            if val == "Q5":
                return True
    except Exception:
        pass
    return False


def _search_ids(name, lang):
    try:
        r = _session.get(
            "https://www.wikidata.org/w/api.php",
            params={
                "action": "wbsearchentities",
                "format": "json",
                "language": lang,
                "search": name,
                "limit": 5,
            },
            timeout=5,
        )
        return [item["id"] for item in r.json().get("search", []) if "id" in item]
    except Exception:
        return []


def _base_name(name: str) -> str:
    """Bỏ ngoặc định hướng wiki: 'Nguyễn Văn Thọ (nhà văn)' -> 'Nguyễn Văn Thọ'."""
    return RE_PARENS.sub('', name).strip()


def is_valid_person_name(name):
    name = str(name).strip()
    if not name or len(name) < 2:
        return False
    with _cache_lock:
        if name in wikidata_cache:
            return wikidata_cache[name]

    # search bằng tên gốc đã bỏ ngoặc: Wikidata không hiểu '(nhà văn)'
    query = _base_name(name) or name

    # Ưu tiên vi -> en (bỏ zh để giảm 1/3 request; zh hiếm khi cần cho tên VN)
    found = False
    for lang in ("vi", "en"):
        ids = _search_ids(query, lang)
        if ids and _check_entity_is_human(ids):
            found = True
            break
        time.sleep(0.05)  # giảm từ 0.2

    with _cache_lock:
        wikidata_cache[name] = found
    return found


def has_verb(text):
    """Sử dụng underthesea để check động từ - bước này nặng nên để sau cùng."""
    try:
        tags = pos_tag(text)
        return any(tag == 'V' for _, tag in tags)
    except Exception:
        return False


from functools import lru_cache


@lru_cache(maxsize=4096)
def _name_signals(person_name):
    base = RE_PARENS.sub('', str(person_name)).strip().lower()
    toks = [t for t in re.split(r'\s+', base) if t]
    distinct = tuple(t for t in toks if t not in COMMON_TOKENS and len(t) >= 2)
    if not distinct and toks:
        distinct = (toks[-1],)  # tên chỉ toàn chữ phổ biến -> lấy tên gọi làm neo
    return base, distinct


def _kin_acts(text_lower, distinct_toks, base_name=""):
    """True nếu người thân (cha/mẹ/vợ/con...) + tên subject là chủ ngữ hành động
    ('cha Abbas lên làm vua', 'Cha của Hồ Chí Minh là...') -> event của NGƯỜI THÂN,
    không phải nhân vật được chọn. Chỉ soi cửa sổ 3 từ sau tên với động từ hành
    động nên 'Vợ chồng Abbas mở quán...' (mở ∉ list) hay 'Mẹ và Abbas đi...'
    (và chen giữa) không dính."""
    KIN = frozenset({"cha", "mẹ", "bố", "vợ", "chồng", "con", "anh", "chị", "em", "cháu",
                      "chú", "bác", "cô", "dì", "cậu", "mợ", "dượng", "thím", "ông", "bà", "cụ"})
    ACT = frozenset({"là", "có", "còn", "lên", "làm", "được", "trở", "thành", "mất", "sinh",
                      "chết", "cưới", "lấy", "kế", "đăng", "băng", "thoái", "nhậm", "giữ",
                      "nhận", "phong", "xử", "cai", "trị", "nắm", "điều", "thắng", "bại",
                      "hàng", "khởi", "giành", "đoạt", "đánh"})
    RE_KIN = re.compile(r'\b(?:cha|mẹ|bố|vợ|chồng|con|anh|chị|em|cháu|chú|bác|cô|dì|cậu|mợ|dượng|thím|ông|bà|cụ)\s+(?:của\s+)?')
    S = set(distinct_toks)
    if not any(k in text_lower for k in KIN):
        return False
    for m in RE_KIN.finditer(text_lower):
        rest = _NONWORD.sub(" ", text_lower[m.end():])
        if base_name and rest.startswith(base_name + " "):
            tail = rest[len(base_name):].split()[:3]
        else:
            parts = rest.split()
            if not parts or parts[0] not in S:
                continue
            tail = parts[1:4]
        if any(x in ACT for x in tail):
            return True
    return False


def is_related(text, person_name):
    """Chỉ giữ câu thật sự liên quan nhân vật chính (3 tầng, chặt dần):
    1. Tên đầy đủ xuất hiện -> giữ (kể cả khi nhắc thêm người khác).
    2. Token ĐẶC TRƯNG (tên gọi, đã trừ họ/đệm phổ biến) xuất hiện -> giữ.
       Trước đây khớp bừa 1 token ('nguyễn') nên câu về người khác vẫn lọt.
    3. Đại từ tự xưng (ông/bà/...) + không có bằng chứng viết về người khác -> giữ.
       Bác bỏ khi: câu nêu tên riêng người khác (NER: PER) ĐI KÈM từ thân tộc
       ('Cha ông là Nguyễn Sinh Sắc...') mà không có tín hiệu subject.
    So khớp theo ranh giới từ (regex) để 'Thọ,' 'ông.' vẫn khớp."""
    text_lower = text.lower()
    norm = f" {_NONWORD.sub(' ', text_lower)} "
    base, distinct = _name_signals(person_name)
    if not base:
        return False

    # Veto người thân hành động ('cha Abbas lên làm vua...') trước mọi tầng:
    # có tên subject nhưng event là của cha/mẹ/vợ/con.
    if _kin_acts(text_lower, distinct, base):
        return False
    # Tầng 1: tên đầy đủ
    if f" {base} " in norm:
        return True
    # Tầng 2: token đặc trưng
    for tok in distinct:
        if f" {tok} " in norm:
            return True

    # Tầng 3: đại từ (trừ dạng danh xưng 'bà Nguyễn', 'ông Trần')
    tmp = _strip_pronoun_title(text)
    norm2 = f" {_NONWORD.sub(' ', tmp.lower())} "
    if not any(f" {p} " in norm2 for p in SELF_PRONOUNS):
        return False
    # Có đại từ: chỉ bác khi nêu đích danh người khác trong vai thân tộc
    if _mentions_other_person(text, base) and any(f" {k} " in norm for k in KINSHIP_WORDS):
        return False
    return True


def _mentions_other_person(text, subject_base):
    """True nếu câu nêu tên người (NER: PER) không phải nhân vật chính.
    CHỈ NER khi có cụm viết hoa (prefilter rẻ); LOC như 'Nghệ An'
    không tính. NER lỗi/thiếu -> an toàn giữ (False)."""
    if not _has_cap_sequence(text):
        return False
    try:
        from underthesea import ner as _ner
    except Exception:
        return False
    try:
        subject_toks = set(subject_base.split())
        cur = []
        spans = []

        def _flush():
            if cur:
                spans.append(' '.join(cur).lower())

        for tok in _ner(text):
            label = str(tok[3]) if len(tok) >= 4 else 'O'
            word = str(tok[0])
            if label == 'B-PER':
                _flush()
                cur = [word]
            elif label == 'I-PER':
                cur.append(word)
            else:
                _flush()
                cur = []
        _flush()
        for sp in spans:
            if sp == subject_base:
                continue
            if set(sp.split()).issubset(subject_toks):
                continue  # mảnh tên trùng subject (vd họ) -> bỏ qua
            return True
        return False
    except Exception:
        return False


def process_data():
    try:
        df = pd.read_csv(INPUT_FILE)
    except Exception as e:
        print(f"Lỗi: {e}")
        return

    # Lọc danh sách nhân vật duy nhất trước
    unique_names = df['Nhân vật'].dropna().unique()
    valid_people = set()

    print("--- Đang kiểm tra Wikidata (song song) ---")
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(is_valid_person_name, n): n for n in unique_names}
        for i, fut in enumerate(as_completed(futures)):
            name = futures[fut]
            try:
                if fut.result():
                    valid_people.add(name)
            except Exception:
                pass
            if (i + 1) % 20 == 0 or (i + 1) == len(unique_names):
                sys.stdout.write(f"\rTiến độ: {i+1}/{len(unique_names)} | hợp lệ: {len(valid_people)}")
            # lưu cache định kỳ, crash không mất hết
            if (i + 1) % 100 == 0:
                try:
                    save_cache()
                except Exception:
                    pass
    try:
        save_cache()
    except Exception:
        pass
    print(f"\nHợp lệ: {len(valid_people)}/{len(unique_names)}")

    new_rows = []
    content_col = 'Sự kiện chi tiết' if 'Sự kiện chi tiết' in df.columns else 'Sự kiện'

    print("\n--- Đang xử lý nội dung câu ---")
    df_valid = df[df['Nhân vật'].isin(valid_people)]

    for idx, (orig_idx, row) in enumerate(df_valid.iterrows()):
        full_name = str(row['Nhân vật'])
        content = str(row[content_col])
        # extracting.py đã tách câu theo năm -> thường content đã là 1 câu;
        # chỉ tokenize lại khi content dài (nhiều câu), tránh gọi underthesea sent_tokenize vô ích
        sentences = sent_tokenize(content) if len(content) > 300 else [content]

        for s in sentences:
            s = strip_leading_quote_speech(s)
            s = strip_trailing_link_list(s)
            s_clean = clean_sentence_start(s)

            # --- NĂM CỦA CHÍNH CÂU NÀY ---
            # Khi content dài bị tách lại thành nhiều câu con, mỗi câu con phải
            # mang năm của nó (câu không năm / năm tương lai -> bỏ), thay vì ăn
            # theo Năm của cả cụm như trước (sai 'event tại thời điểm đó').
            year = pick_event_year(s_clean)
            if year is None:
                continue

            # --- BỘ LỌC NHANH (Regex/String) ---
            if len(s_clean) < MIN_SENTENCE_LENGTH:
                continue
            if is_garbage_line(s_clean):
                continue
            if is_reference_like(s_clean):
                continue
            if is_bibliography(s_clean):
                continue
            if is_enumeration_dump(s_clean):
                continue
            if is_year_list_dump(s_clean):
                continue
            if is_lang_list_dump(s_clean):
                continue
            if is_intro_definition_sentence(s_clean, full_name):
                continue
            if not is_related(s_clean, full_name):
                continue

            # --- BỘ LỌC CHẬM (NLP) ---
            if has_verb(s_clean):
                new_rows.append({
                    'Nhân vật': full_name,
                    'Năm': year,
                    'Sự kiện': s_clean
                })

        if (idx + 1) % 500 == 0:
            sys.stdout.write(f"\rDòng: {idx+1}/{len(df_valid)} | giữ: {len(new_rows)}")

    # Gộp và lọc số lượng (file cuối pipeline: data.csv)
    # Sắp theo thời gian TRƯỚC khi head(15): batch về lộn xộn (as_completed)
    # nên không sort sẽ giữ 15 câu ngẫu nhiên thay vì dòng thời gian.
    if new_rows:
        final_df = pd.DataFrame(new_rows)
        final_df = final_df.sort_values(['Nhân vật', 'Năm'], kind='stable')
        final_df = (final_df.groupby('Nhân vật').filter(lambda x: len(x) >= MIN_EVENTS_PER_PERSON)
                            .groupby('Nhân vật').head(MAX_EVENTS_PER_PERSON))
        final_df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
        print(f"\nXong! File lưu tại {OUTPUT_FILE} ({len(final_df)} dòng)")

if __name__ == "__main__":
    process_data()
