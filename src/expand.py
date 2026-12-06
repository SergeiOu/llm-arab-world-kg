"""Step 5: one step of graph expansion. Entities the model mentioned in its answers about the seeds
(places of birth, universities, headquarters, founders) are linked to Wikidata. Mentions that cannot be
found in Wikidata at all are counted as possibly invented entities. Linked entities that are new become
"hop-1" entities, which are then queried and scored like the seeds.
Usage: python src/expand.py data/raw/gpt-5-mini_en.jsonl [per_region_limit]"""
import json, random, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from matching import as_list
from wd import search, get_entities

ROOT = Path(__file__).parent.parent
FIELDS = {"place_of_birth": "city", "headquarters_location": "city", "educated_at": "org", "founded_by": None}
random.seed(1)


def main(raw_file, per_region=150):
    seeds = {json.loads(l)["qid"]: json.loads(l) for l in open(ROOT / "data" / "seeds.jsonl", encoding="utf-8")}
    mentions = []
    for rec in map(json.loads, open(raw_file, encoding="utf-8")):
        s = seeds.get(rec["qid"])
        if not s or not isinstance(rec["answer"], dict) or rec.get("sample", 0):
            continue
        for f, t in FIELDS.items():
            for m in as_list(rec["answer"].get(f)):
                mentions.append((str(m).split(",")[0].strip(), f, t, s))
    print(f"{len(mentions)} mentions")
    random.shuffle(mentions)   # Wikidata search is rate-limited: link at most 400 mentions per region
    capped, cnt = [], Counter()
    for m in mentions:
        if cnt[m[3]["region"]] < 400:
            capped.append(m); cnt[m[3]["region"]] += 1
    mentions = capped
    linked, stats = {}, Counter()
    for m, f, t, s in mentions:
        hits = search(m, "en", limit=1)
        stats[(s["region"], "found" if hits else "not_found")] += 1
        if hits and hits[0] not in seeds:
            linked.setdefault(hits[0], (f, t, s))
    print("mention linking:", dict(stats))
    by_region = {}
    for q, v in linked.items():
        by_region.setdefault(v[2]["region"], []).append(q)
    chosen = []
    for r, qs in by_region.items():
        random.shuffle(qs)
        chosen += qs[:per_region * 3]
    data = get_entities(chosen, props="labels|claims|sitelinks")
    out, per = [], Counter()
    for q in chosen:
        d = data.get(q, {})
        f, t, s = linked[q]
        lab = d.get("labels", {})
        if "en" not in lab or "ar" not in lab or per[s["region"]] >= per_region:
            continue
        p31 = {c["mainsnak"].get("datavalue", {}).get("value", {}).get("id") for c in d.get("claims", {}).get("P31", [])}
        etype = "person" if "Q5" in p31 else (t or "org")
        per[s["region"]] += 1
        sl = len(d.get("sitelinks", {}))
        out.append({"qid": q, "type": etype, "region": s["region"], "subregion": s["subregion"], "country": "",
                    "bin": "low" if sl < 10 else "mid" if sl < 40 else "high", "sitelinks": sl,
                    "label_en": lab["en"]["value"], "label_ar": lab["ar"]["value"], "hop": 1,
                    "parent": s["qid"], "via": f})
    with open(ROOT / "data" / "hop1.jsonl", "w", encoding="utf-8") as fh:
        for e in out:
            fh.write(json.dumps(e, ensure_ascii=False) + "\n")
    json.dump({f"{k[0]}|{k[1]}": v for k, v in stats.items()}, open(ROOT / "results" / "mention_linking.json", "w"))
    print("hop-1 entities:", dict(per))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 150)
