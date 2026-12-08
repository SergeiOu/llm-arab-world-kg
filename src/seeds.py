"""Step 1: sample seed entities from Wikidata (people, cities, organizations) for the Arab world
and a US control region, stratified by sub-region and popularity (sitelinks).
Writes data/seeds.jsonl. Only entities that have both an English and an Arabic label are kept."""
import json, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from config import SUBREGIONS, CONTROL, BINS, PER_CELL, CONTROL_FACTOR, CITY_TYPES, ORG_TYPES
from wd import sparql, get_entities, qid

random.seed(364)
OUT = Path(__file__).parent.parent / "data"


def q_person(countries, lo, hi, limit=3000):
    vals = " ".join("wd:" + c for c in countries)
    return f"""SELECT DISTINCT ?e ?sl ?country WHERE {{ VALUES ?country {{ {vals} }}
 ?e wdt:P27 ?country ; wdt:P31 wd:Q5 ; wikibase:sitelinks ?sl . FILTER(?sl >= {lo} && ?sl < {hi}) }} LIMIT {limit}"""


def q_typed(types, country, limit=5000):
    vals = " ".join("wd:" + t for t in types)
    return f"""SELECT DISTINCT ?e ?sl WHERE {{ VALUES ?t {{ {vals} }}
 ?e wdt:P31 ?t ; wdt:P17 wd:{country} ; wikibase:sitelinks ?sl . FILTER(?sl >= 3) }} LIMIT {limit}"""


def bin_of(sl):
    for name, (lo, hi) in BINS.items():
        if lo <= sl < hi:
            return name


def candidates(region, countries, etype):
    """Return {bin: [(qid, sitelinks, country_qid)]}."""
    out = {b: [] for b in BINS}
    if etype == "person":
        for b, (lo, hi) in BINS.items():
            rows = sparql(q_person(list(countries), lo, hi))
            out[b] = [(qid(r["e"]["value"]), int(r["sl"]["value"]), qid(r["country"]["value"])) for r in rows]
    else:
        types = CITY_TYPES if etype == "city" else ORG_TYPES
        for c in countries:
            for r in sparql(q_typed(types, c)):
                sl = int(r["sl"]["value"])
                out[bin_of(sl)].append((qid(r["e"]["value"]), sl, c))
    for b in out:  # de-duplicate
        seen, uniq = set(), []
        for t in out[b]:
            if t[0] not in seen:
                seen.add(t[0]); uniq.append(t)
        out[b] = uniq
    print(f"  {region:12s} {etype:6s} " + " ".join(f"{b}={len(v)}" for b, v in out.items()), flush=True)
    return out


def take(cands, n, region_name, group, etype, bin_name):
    """Sample n candidates that have both an English and an Arabic label."""
    random.shuffle(cands)
    picked = []
    for i in range(0, len(cands), 50):
        ents = get_entities([c[0] for c in cands[i:i + 50]], props="labels|descriptions")
        for q, sl, country in cands[i:i + 50]:
            e = ents.get(q, {})
            lab = e.get("labels", {})
            if "en" in lab and "ar" in lab:
                picked.append({"qid": q, "type": etype, "region": group, "subregion": region_name, "country": country,
                               "bin": bin_name, "sitelinks": sl, "label_en": lab["en"]["value"],
                               "label_ar": lab["ar"]["value"],
                               "description_en": e.get("descriptions", {}).get("en", {}).get("value", "")})
            if len(picked) == n:
                return picked
    return picked


def main():
    seeds = []
    groups = [("arab", name, cs) for name, cs in SUBREGIONS.items()] + [("control", n, cs) for n, cs in CONTROL.items()]
    for group, name, countries in groups:
        for etype in ["person", "city", "org"]:
            cands = candidates(name, countries, etype)
            n = PER_CELL[etype] * (CONTROL_FACTOR if group == "control" else 1)
            for b in BINS:
                got = take(cands[b], n, name, group, etype, b)
                if len(got) < n:
                    print(f"    only {len(got)}/{n} for {name} {etype} {b}")
                seeds += got
    OUT.mkdir(exist_ok=True)
    with open(OUT / "seeds.jsonl", "w", encoding="utf-8") as f:
        for s in seeds:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print("seeds:", len(seeds))


if __name__ == "__main__":
    main()
