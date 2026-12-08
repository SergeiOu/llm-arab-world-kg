"""Step 5: one step of graph expansion. Entities the model named in its English answers about the seeds
(places of birth, schools, headquarters, founders) are linked to Wikidata with wbsearchentities.
A sample of 150 mentions per region is linked (Wikidata rate limits). Linked entities that are not seeds
become "hop-1" entities, which are then queried and scored exactly like the seeds.
Usage: python src/expand.py mentions        # writes data/mentions.json (the sample to link)
       python src/expand.py link            # links them (or reuse data/linked_mentions.json)
       python src/expand.py build [per_region]  # writes data/hop1.jsonl and results/mention_linking.csv"""
import json, random, re, sys
from collections import Counter
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from matching import as_list

ROOT = Path(__file__).parent.parent
FIELDS = {"place_of_birth": "city", "headquarters_location": "city", "educated_at": "org", "founded_by": None}
COUNTRY_P31 = {"Q6256", "Q3624078", "Q7275", "Q51576574", "Q112099"}
CITY_P31 = {"Q515", "Q1549591", "Q1637706", "Q200250", "Q5119", "Q1093829", "Q486972", "Q3957", "Q532", "Q15284"}


def clean(s):
    s = re.sub(r"\(.*?\)", "", s).split("(")[0].split(" — ")[0].split(" - ")[0].split(",")[0]
    return re.sub(r"\s+", " ", s).strip()


def mentions():
    seeds = {json.loads(l)["qid"]: json.loads(l) for l in open(ROOT / "data" / "seeds.jsonl", encoding="utf-8")}
    ms = []
    for rec in map(json.loads, open(ROOT / "data" / "raw" / "gpt-5-mini_en.jsonl", encoding="utf-8")):
        s = seeds.get(rec["qid"])
        if s and isinstance(rec["answer"], dict):
            for f, t in FIELDS.items():
                for m in as_list(rec["answer"].get(f)):
                    ms.append([str(m), f, t, s["qid"], s["region"], clean(str(m))])
    random.seed(1); random.shuffle(ms)
    cnt, out = Counter(), []
    for m in ms:
        if cnt[m[4]] < 150 and m[5]:
            out.append(m); cnt[m[4]] += 1
    json.dump(out, open(ROOT / "data" / "mentions.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(len(ms), "mentions,", len(out), "sampled")


def link():
    from wd import search, get_entities
    ms = json.load(open(ROOT / "data" / "mentions.json", encoding="utf-8"))
    linked = {m[5]: search(m[5], "en", limit=1) for m in ms}
    qids = sorted({v[0] for v in linked.values() if v})
    ents = {}
    for q, d in get_entities(qids, props="labels|claims|sitelinks").items():
        ents[q] = {"labels": {k: v["value"] for k, v in d.get("labels", {}).items()},
                   "p31": [c["mainsnak"].get("datavalue", {}).get("value", {}).get("id") for c in d.get("claims", {}).get("P31", [])],
                   "sitelinks": len(d.get("sitelinks", {}))}
    json.dump({"linked": linked, "entities": ents}, open(ROOT / "data" / "linked_mentions.json", "w", encoding="utf-8"), ensure_ascii=False)


def build(per_region=100):
    seeds = {json.loads(l)["qid"]: json.loads(l) for l in open(ROOT / "data" / "seeds.jsonl", encoding="utf-8")}
    ms = json.load(open(ROOT / "data" / "mentions.json", encoding="utf-8"))
    L = json.load(open(ROOT / "data" / "linked_mentions.json", encoding="utf-8"))
    rows = [{"mention": m[5], "field": m[1], "region": m[4], "found": bool(L["linked"].get(m[5]))} for m in ms]
    pd.DataFrame(rows).to_csv(ROOT / "results" / "mention_linking.csv", index=False)
    print(pd.DataFrame(rows).groupby("region").found.mean().round(3))
    out, per, seen = [], Counter(), set(seeds)
    for m in ms:
        hits = L["linked"].get(m[5])
        if not hits or hits[0] in seen:
            continue
        q = hits[0]; d = L["entities"].get(q)
        s = seeds[m[3]]
        if d and set(d["p31"]) & COUNTRY_P31:
            continue  # countries are not hop-1 entities of our types
        if not d or "en" not in d["labels"] or "ar" not in d["labels"] or per[s["region"]] >= per_region:
            continue
        seen.add(q); per[s["region"]] += 1
        p31 = set(d["p31"])
        etype = "person" if "Q5" in p31 else "city" if (p31 & CITY_P31 or m[2] == "city") else "org"
        sl = d["sitelinks"]
        out.append({"qid": q, "type": etype, "region": s["region"], "subregion": s["subregion"], "country": "",
                    "bin": "low" if sl < 10 else "mid" if sl < 40 else "high", "sitelinks": sl,
                    "label_en": d["labels"]["en"], "label_ar": d["labels"]["ar"], "hop": 1, "parent": s["qid"], "via": m[1]})
    with open(ROOT / "data" / "hop1.jsonl", "w", encoding="utf-8") as f:
        for e in out:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print("hop-1 entities:", dict(per), Counter((e["type"], e["bin"]) for e in out))


if __name__ == "__main__":
    {"mentions": mentions, "link": link, "build": build}[sys.argv[1]](*map(int, sys.argv[2:]))
