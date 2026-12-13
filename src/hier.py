"""Hierarchy pass on top of evaluate.score: an incorrect entity answer that names a coarser level of the gold
value's Wikidata hierarchy is re-marked correct in a separate column (status_h), the original status is untouched.
  place fields   -> P131 ancestors (up to 6 levels, countries excluded)        reason "place_ancestor"
  class fields   -> P279 superclasses (2 levels, instance_of 1 level)          reason "class_super"
  educated_at    -> P361 part of / P749 parent organization (1 level)          reason "part_of"
Names must be equal after matching.norm (no fuzzy ratio), and "city"/"مدينة" must be in both names or in neither.
build:  data/hier.json = {"up": {gold_qid: {"place"|"class"|"class1"|"org": [qids]}}, "names": {qid: [en+ar names]}}
        ("class1" is the first P279 level only, used for instance_of)
report: apply to results/items.csv (read-only) and print flips, accuracy before/after and 40 flipped examples.
Usage: python src/hier.py build | report"""
import json, re, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import wd
from gold import values
from matching import norm

ROOT = Path(__file__).parent.parent
OUT = ROOT / "data" / "hier.json"
CAT = {**dict.fromkeys(["place_of_birth", "place_of_death", "headquarters_location", "located_in_administrative_unit"],
                       "place"),
       **dict.fromkeys(["occupation", "industry", "instance_of"], "class"), "educated_at": "org"}
SPEC = {"place": (["P131"], 6), "class": (["P279"], 2), "org": (["P361", "P749"], 1)}  # props, max levels
REASON = {"place": "place_ancestor", "class": "class_super", "org": "part_of"}
COUNTRY_TYPES = {"Q6256", "Q3624078", "Q7275", "Q51576574", "Q112099"}
CITY = re.compile(r"\bcity\b|مدينة|مدينه", re.I)


def same(cand, name):
    """Exact match after normalization; norm drops "city", so "New York City" must not equal "New York" (the state)."""
    return bool(norm(cand)) and norm(cand) == norm(name) and bool(CITY.search(cand)) == bool(CITY.search(name))


def names(e):
    return [x for l in ("en", "ar") for x in ([e["labels"][l]["value"]] if l in e.get("labels", {}) else [])
            + [a["value"] for a in e.get("aliases", {}).get(l, [])]]


def build(gold_rows):
    seeds = {c: set() for c in SPEC}
    for g in gold_rows:
        for f, vals in g["facts"].items():
            if f in CAT:
                seeds[CAT[f]].update(v for v in vals if isinstance(v, str))
    ents, countries = {}, set()

    def fetch(qs):
        new = sorted(set(qs) - ents.keys())
        got = wd.get_entities(new, props="labels|aliases|claims") if new else {}
        for q in new:
            ents[q] = got.get(q, {})
            c = ents[q].get("claims", {})
            countries.update(values(c, "P17", "entity"))
            if set(values(c, "P31", "entity")) & COUNTRY_TYPES:
                countries.add(q)

    up, out_names, stats = {}, {}, {}
    for cat, (props, depth) in SPEC.items():
        parents, frontier = {}, seeds[cat]
        for _ in range(depth):  # level by level, in bulk
            fetch(frontier)
            for q in frontier:
                if not (cat == "place" and q in countries):
                    parents[q] = [p for prop in props for p in values(ents[q].get("claims", {}), prop, "entity")]
            frontier = {p for q in frontier for p in parents.get(q, [])} - parents.keys()
        fetch(frontier)  # labels of the last level
        stop = countries if cat == "place" else set()
        n_with, n_links, max_d = 0, 0, 0
        for s in sorted(seeds[cat]):
            seen, level = {}, [] if s in stop else [s]
            for d in range(1, depth + 1):
                level = [p for q in level for p in parents.get(q, []) if p not in stop and p != s and p not in seen]
                for p in level:
                    seen.setdefault(p, d)
                level = list(dict.fromkeys(level))
            if seen:
                up.setdefault(s, {})[cat] = list(seen)
                if cat == "class" and depth > 1:
                    up[s]["class1"] = [a for a, d in seen.items() if d == 1]
                n_with, n_links, max_d = n_with + 1, n_links + len(seen), max(max_d, *seen.values())
                for a in seen:
                    if names(ents.get(a, {})):
                        out_names[a] = names(ents[a])
        stats[cat] = (len(seeds[cat]), n_with, n_links, max_d)
    return {"up": up, "names": out_names}, stats


def _find(answer, field, gold_qids, hier):
    """-> (gold_qid, ancestor_qid) of the first hit, or None. Only the full answer and its first segment are tried."""
    cat = CAT.get(field)
    if cat is None:
        return None
    key = "class1" if field == "instance_of" else cat
    sep = r"\(" if cat == "org" else r"[,،()\[\]/]| - "  # school names are split only at "("
    first = next((p for p in re.split(sep, str(answer)) if p.strip()), "")
    cands = [str(answer)] + ([first] if first and first != str(answer) else [])
    for q in gold_qids:
        for a in hier["up"].get(q, {}).get(key, []):
            if any(same(c, n) for c in cands for n in hier["names"].get(a, [])):
                return q, a
    return None


def hier_match(answer, field, gold_qids, hier):
    hit = _find(answer, field, gold_qids, hier)
    return (REASON[CAT[field]], hit[0]) if hit else None


def apply_hier(df, gold, hier):
    out = df.copy()
    out["status_h"], out["reason"], out["matched_gold_h"] = out["status"], "", out["matched_gold"]
    for i, r in out[(out.status == "incorrect") & (out.kind == "entity")].iterrows():
        hit = hier_match(r.answer, r.field, gold.get(r.qid, {}).get(r.field, []), hier)
        if hit:
            out.loc[i, ["status_h", "reason", "matched_gold_h"]] = ["correct", hit[0], hit[1]]
    moved = out.status_h != out.status
    assert len(out) == len(df) and (out.status[moved] == "incorrect").all() and (out.status_h[moved] == "correct").all()
    return out


def acc(s):
    c, i = (s == "correct").sum(), (s == "incorrect").sum()
    return round(c / (c + i), 3) if c + i else None


def report():
    df = pd.read_csv(ROOT / "results" / "items.csv", keep_default_na=False)
    gold = {g["qid"]: g["facts"] for g in map(json.loads, open(ROOT / "data" / "gold.jsonl", encoding="utf-8"))}
    hier = json.loads(OUT.read_text(encoding="utf-8"))
    out = apply_hier(df, gold, hier)
    flip = out[out.status != out.status_h]
    pd.set_option("display.width", 200)
    print("flips by reason, all models:", flip.reason.value_counts().to_dict(), "\n")
    print("(a) flips, gpt-5-mini, by reason x lang x region")
    print(flip[flip.model == "gpt-5-mini"].groupby(["reason", "lang", "region"]).size().unstack(fill_value=0), "\n")
    print("(b) accuracy before/after")
    rows = [{"model": m, "lang": l, "region": rg, "before": acc(d.status), "after": acc(d.status_h),
             "flips": int((d.status != d.status_h).sum())} for (m, l, rg), d in out.groupby(["model", "lang", "region"])]
    print(pd.DataFrame(rows).to_string(index=False), "\n")
    print("(c) 40 random flips (seed 1)")
    seeds = {e["qid"]: e for e in map(json.loads, open(ROOT / "data" / "seeds.jsonl", encoding="utf-8"))}
    labels = json.loads((ROOT / "data" / "labels.json").read_text(encoding="utf-8"))
    for _, r in flip.sample(min(40, len(flip)), random_state=1).iterrows():
        g = gold[r.qid][r.field]
        _, anc = _find(r.answer, r.field, g, hier)
        glab = " | ".join((labels.get(q, {}).get("en") or labels.get(q, {}).get("ar") or [q])[0] for q in g)
        print(f"- {seeds[r.qid]['label_en']} | {r.field} | {r.answer!r} | gold: {glab} | {r.reason} | via {hier['names'][anc][0]}")


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        h, stats = build(map(json.loads, open(ROOT / "data" / "gold.jsonl", encoding="utf-8")))
        OUT.write_text(json.dumps(h, ensure_ascii=False), encoding="utf-8")
        for cat, (n, w, k, d) in stats.items():
            print(f"{cat}: {n} gold values, {w} with an ancestor, {k} ancestor links, max depth {d}")
        print(f"{len(h['names'])} ancestor names written to {OUT.name}")
    elif sys.argv[1:] == ["report"]:
        report()
    else:
        print(__doc__)
