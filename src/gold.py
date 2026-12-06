"""Step 3: fetch the Wikidata facts (the "gold" answers) for every entity, plus English/Arabic labels
and aliases of every value, so model answers in either language can be matched.
Writes data/gold.jsonl (one line per entity) and data/labels.json ({qid: {"en": [...], "ar": [...], "parents": [...]}})."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from config import RELATIONS
from wd import get_entities

ROOT = Path(__file__).parent.parent


def year(tv):
    t = tv["time"]  # "+1950-03-01T00:00:00Z"
    sign = -1 if t.startswith("-") else 1
    try:
        return sign * int(t[1:].split("-")[0])
    except ValueError:
        return None


def values(claims, prop, kind):
    out = []
    stmts = [s for s in claims.get(prop, []) if s.get("rank") != "deprecated"]
    preferred = [s for s in stmts if s.get("rank") == "preferred"]
    for s in stmts:
        dv = s["mainsnak"].get("datavalue")
        if not dv:
            continue
        v = dv["value"]
        if kind == "entity" and isinstance(v, dict) and "id" in v:
            out.append(v["id"])
        elif kind == "year" and isinstance(v, dict) and "time" in v:
            y = year(v)
            if y is not None:
                out.append(y)
        elif kind == "coord" and isinstance(v, dict) and "latitude" in v:
            out.append([v["latitude"], v["longitude"]])
        elif kind == "quantity" and isinstance(v, dict) and "amount" in v:
            when = s.get("qualifiers", {}).get("P585", [{}])[0].get("datavalue", {}).get("value", {})
            out.append({"amount": float(v["amount"]), "year": year(when) if when else None,
                        "preferred": s in preferred})
    return out


def main(inputs, suffix=""):
    ents = []
    for p in inputs:
        ents += [json.loads(l) for l in open(p, encoding="utf-8")]
    data = get_entities([e["qid"] for e in ents], props="claims")
    gold, value_qids = [], set()
    for e in ents:
        claims = data.get(e["qid"], {}).get("claims", {})
        g = {"qid": e["qid"], "type": e["type"], "facts": {}}
        for field, (prop, kind, multi) in RELATIONS[e["type"]].items():
            vals = values(claims, prop, kind)
            if vals:
                g["facts"][field] = vals
                if kind == "entity":
                    value_qids.update(vals)
        gold.append(g)
    # labels + aliases of every value, and its parent administrative units (P131), to match place names leniently
    vdata = get_entities(sorted(value_qids), props="labels|aliases|claims")
    labels, parent_qids = {}, set()
    for q, d in vdata.items():
        lab = {"en": [], "ar": [], "parents": []}
        for lang in ("en", "ar"):
            if lang in d.get("labels", {}):
                lab[lang].append(d["labels"][lang]["value"])
            lab[lang] += [a["value"] for a in d.get("aliases", {}).get(lang, [])]
        lab["parents"] = values(d.get("claims", {}), "P131", "entity")[:3]
        parent_qids.update(lab["parents"])
        labels[q] = lab
    pdata = get_entities(sorted(parent_qids - set(labels)), props="labels|aliases")
    for q, d in pdata.items():
        labels[q] = {lang: ([d["labels"][lang]["value"]] if lang in d.get("labels", {}) else [])
                     + [a["value"] for a in d.get("aliases", {}).get(lang, [])] for lang in ("en", "ar")}
        labels[q]["parents"] = []
    out = ROOT / "data"
    with open(out / f"gold{suffix}.jsonl", "w", encoding="utf-8") as f:
        for g in gold:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    json.dump(labels, open(out / f"labels{suffix}.json", "w", encoding="utf-8"), ensure_ascii=False)
    n_facts = sum(len(v) for g in gold for v in g["facts"].values())
    print(f"gold: {len(gold)} entities, {n_facts} facts, {len(labels)} value labels")


if __name__ == "__main__":
    # python src/gold.py [entity files...] [--suffix _hop1]
    args, suffix = sys.argv[1:], ""
    if "--suffix" in args:
        i = args.index("--suffix"); suffix = args[i + 1]; args = args[:i] + args[i + 2:]
    main(args or [str(ROOT / "data" / "seeds.jsonl")], suffix)
