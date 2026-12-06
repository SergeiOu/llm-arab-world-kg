"""String normalization and matching of model answers against Wikidata labels/aliases (English and Arabic)."""
import math, re, unicodedata
from rapidfuzz import fuzz

AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
TASHKEEL = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭـ]")
NULLS = {"", "null", "none", "unknown", "n a", "na", "غير معروف", "لا اعرف", "غير متوفر", "لا يوجد"}
NULL_PHRASES = ["لا معلومات", "لا مناصب", "غير معروف", "غير متوفر", "غير متاح", "لا يوجد", "لا اعرف", "unknown",
                "no known", "not known", "no information", "not available", "none known", "no record"]


def is_null(x):
    n = norm(x)
    return n in NULLS or any(p in n for p in NULL_PHRASES)


def norm(s):
    s = str(s).translate(AR_DIGITS).strip().lower()
    s = TASHKEEL.sub("", s)
    s = re.sub("[أإآٱ]", "ا", s).replace("ة", "ه").replace("ى", "ي").replace("ؤ", "و").replace("ئ", "ي")
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
    s = re.sub(r"[^\w\s]", " ", s)
    words = [w[2:] if w.startswith("ال") and len(w) > 4 else w for w in s.split()]  # Arabic definite article
    words = [w for w in words if w not in {"the", "of", "city", "governorate", "province", "مدينه", "محافظه"}]
    return " ".join(words)


def as_list(v):
    if v is None:
        return []
    if isinstance(v, list):
        return [x for x in v if x is not None and not is_null(x)]
    return [] if is_null(v) else [v]


def string_match(answer, names):
    parts = [answer] + [p for p in re.split(r"[,،()\[\]/]| - ", str(answer)) if p.strip()]
    return any(_match_one(p, names) for p in parts)


def _match_one(answer, names):
    a = norm(answer)
    if not a:
        return False
    for n in names:
        b = norm(n)
        if not b:
            continue
        if a == b or fuzz.ratio(a, b) >= 90 or fuzz.token_sort_ratio(a, b) >= 92:
            return True
    return False


def to_int(v):
    if v is None:
        return None
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return int(v)
    s = str(v).translate(AR_DIGITS).replace(",", "").replace("٬", "")
    m = re.search(r"-?\d+(\.\d+)?", s)
    if not m:
        return None
    x = float(m.group())
    low = s.lower()
    if "million" in low or "مليون" in low:
        x *= 1e6
    elif "thousand" in low or "ألف" in low or "الف" in low:
        x *= 1e3
    return int(x)


def to_coord(v):
    try:
        if isinstance(v, dict):
            v = [v.get("latitude", v.get("lat")), v.get("longitude", v.get("lon", v.get("lng")))]
        if isinstance(v, str):
            nums = re.findall(r"-?\d+(?:\.\d+)?", v.translate(AR_DIGITS))
            v = nums[:2]
        lat, lon = float(v[0]), float(v[1])
        return lat, lon
    except (TypeError, ValueError, IndexError):
        return None


def km(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(h))
