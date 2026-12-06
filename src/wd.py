"""Small helpers for the Wikidata SPARQL endpoint and the wbgetentities API, with an on-disk cache
and polite pacing (Wikimedia rate-limits clients that send requests too fast)."""
import hashlib, json, time, requests
from pathlib import Path

UA = {"User-Agent": "CMPS364-LLM-KG-project/0.1 (AUB student project; sko05@mail.aub.edu)"}
SPARQL = "https://query.wikidata.org/sparql"
API = "https://www.wikidata.org/w/api.php"
CACHE = Path(__file__).parent.parent / "data" / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
_last = [0.0]


def _get(url, params, timeout):
    for attempt in range(8):
        gap = time.time() - _last[0]
        if gap < 1.0:
            time.sleep(1.0 - gap)
        _last[0] = time.time()
        try:
            r = requests.get(url, params=params, headers=UA, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            wait = int(r.headers.get("Retry-After", 0) or 0) or 10 * (attempt + 1)
            print(f"  HTTP {r.status_code}, waiting {wait}s", flush=True)
        except requests.RequestException as e:
            wait = 10 * (attempt + 1)
            print(f"  {type(e).__name__}, waiting {wait}s", flush=True)
        time.sleep(wait)
    raise RuntimeError(f"request failed: {url}")


def _cached(key, fn):
    p = CACHE / (hashlib.md5(key.encode()).hexdigest() + ".json")
    if p.exists():
        return json.loads(p.read_text())
    val = fn()
    p.write_text(json.dumps(val))
    return val


def sparql(query, timeout=90):
    return _cached("sparql:" + query, lambda: _get(SPARQL, {"query": query, "format": "json"}, timeout)["results"]["bindings"])


def get_entities(qids, props="labels|aliases|claims|descriptions|sitelinks", languages="en|ar"):
    """wbgetentities in chunks of 50. Returns {qid: entity_json}."""
    out = {}
    qids = list(dict.fromkeys(qids))
    for i in range(0, len(qids), 50):
        chunk = qids[i:i + 50]
        key = f"ents:{props}:{languages}:" + "|".join(chunk)
        out.update(_cached(key, lambda: _get(API, {"action": "wbgetentities", "ids": "|".join(chunk), "props": props,
                                                   "languages": languages, "format": "json"}, 60).get("entities", {})))
    return out


def search(text, lang, limit=5):
    """wbsearchentities: candidate QIDs for a label."""
    key = f"search:{lang}:{limit}:{text}"
    return _cached(key, lambda: [h["id"] for h in _get(API, {"action": "wbsearchentities", "search": text, "language": lang,
                                                            "uselang": lang, "limit": limit, "type": "item",
                                                            "format": "json"}, 30).get("search", [])])


def qid(uri):
    return uri.rsplit("/", 1)[-1]
