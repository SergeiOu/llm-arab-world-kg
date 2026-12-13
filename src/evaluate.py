"""Step 4: score model answers against Wikidata.
For every (entity, relation) the answer is one of:
  correct / incorrect   - Wikidata has a value and the model gave one (each item of a list is scored)
  abstain               - Wikidata has a value but the model said null
  unverifiable          - the model gave a value but Wikidata has none (gap in Wikidata or hallucination)
Entity names are matched by normalized string/fuzzy match against English+Arabic labels and aliases;
remaining mismatches are checked by an LLM judge that only compares names (cached in data/judge_cache.json).
Usage: python src/evaluate.py data/raw/gpt-5-mini_en.jsonl [more raw files...]"""
import asyncio, json, os, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from config import RELATIONS
from matching import as_list, string_match, to_int, to_coord, km
from openai import AsyncOpenAI

ROOT = Path(__file__).parent.parent
PLACE_FIELDS = {"place_of_birth", "place_of_death", "headquarters_location", "located_in_administrative_unit"}
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "gpt-5-mini")  # e.g. openai/gpt-5-mini through OpenRouter
JCACHE = ROOT / "data" / "judge_cache.json"


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def names_of(q, labels, lenient):
    d = labels.get(q, {"en": [], "ar": [], "parents": []})
    names = d["en"] + d["ar"]
    if lenient:
        for p in d.get("parents", []):
            names += labels.get(p, {}).get("en", []) + labels.get(p, {}).get("ar", [])
    return names


async def judge_all(pairs):
    """pairs: {key: (answer, field, [gold names in English])} -> {key: index of the matching gold value or -1}."""
    cache = json.loads(JCACHE.read_text(encoding="utf-8")) if JCACHE.exists() else {}
    todo = {k: v for k, v in pairs.items() if k not in cache}
    if todo:
        client, sem = AsyncOpenAI(), asyncio.Semaphore(24)

        async def one(k, ans, field, golds):
            opts = "\n".join(f"{i}: {g}" for i, g in enumerate(golds))
            msg = (f'A model answered the question "{field.replace("_", " ")}" with: "{ans}".\n'
                   f"Reference values:\n{opts}\n"
                   "Does the answer refer to the same thing as one of the reference values (same entity, a synonym, "
                   "a translation or transliteration, or a clearly equivalent title)? A broader or narrower place or "
                   "category does not count. Reply with JSON {\"match\": <index or -1>}.")
            async with sem:
                for attempt in range(5):
                    try:
                        r = await client.chat.completions.create(
                            model=JUDGE_MODEL, reasoning_effort="minimal", response_format={"type": "json_object"},
                            max_tokens=300,  # OpenRouter reserves each in-flight call's maximum output cost (HTTP 402)
                            messages=[{"role": "user", "content": msg}])
                        return k, int(json.loads(r.choices[0].message.content).get("match", -1))
                    except Exception:
                        await asyncio.sleep(2 ** attempt)
            return k, None

        tasks = [one(k, *v) for k, v in todo.items()]
        print(f"  judging {len(tasks)} new pairs", flush=True)
        for i, coro in enumerate(asyncio.as_completed(tasks), 1):
            k, v = await coro
            if v is not None:
                cache[k] = v
            if i % 250 == 0 or i == len(tasks):
                JCACHE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
                print(f"  judged {i}/{len(tasks)}", flush=True)
    return cache


def score(raw_files, entity_files=("seeds.jsonl",)):
    ents = {}
    for f in entity_files:
        for e in load(ROOT / "data" / f):
            ents[e["qid"]] = e
    gold, labels = {}, {}
    for p in sorted((ROOT / "data").glob("gold*.jsonl")):  # gold.jsonl (seeds) + gold_hop1.jsonl (expansion)
        gold.update({g["qid"]: g["facts"] for g in load(p)})
    # a place can be in both label files with different parents: the file of the scored entity set wins
    for p in sorted((ROOT / "data").glob("labels*.json"), reverse="seeds.jsonl" in entity_files):
        labels.update(json.loads(p.read_text(encoding="utf-8")))
    rows, pending = [], {}
    for rf in raw_files:
        for rec in load(rf):
            e = ents.get(rec["qid"])
            if e is None or rec.get("sample", 0) != 0:
                continue
            ans = rec["answer"] if isinstance(rec["answer"], dict) else {}
            facts = gold.get(rec["qid"], {})
            base = {k: e[k] for k in ("qid", "type", "region", "subregion", "bin", "sitelinks")}
            base.update(model=rec["model"], lang=rec["lang"], run=Path(rf).stem)
            for field, (prop, kind, multi) in RELATIONS[e["type"]].items():
                g = facts.get(field, [])
                a = ans.get(field)
                if kind == "coord":
                    items = [a] if to_coord(a) else []
                else:
                    items = as_list(a)
                if not multi and len(items) > 1:
                    items = items[:1]
                if not items:
                    rows.append({**base, "field": field, "kind": kind, "status": "abstain" if g else "none",
                                 "n_gold": (len(g) if multi else 1) if g else 0, "matched_gold": ""})
                    continue
                for it in items:
                    row = {**base, "field": field, "kind": kind, "answer": str(it),
                           "n_gold": (len(g) if multi else 1) if g else 0, "matched_gold": ""}
                    if not g:
                        row["status"] = "unverifiable"
                    elif kind == "year":
                        y, tol = to_int(it), (1 if field == "inception" else 0)
                        hit = [str(v) for v in g if y is not None and abs(y - v) <= tol]
                        row["status"] = "correct" if hit else "incorrect"; row["matched_gold"] = "|".join(hit[:1])
                    elif kind == "quantity":
                        x = to_int(it)
                        ref = max(g, key=lambda v: (v["preferred"], v["year"] or 0))["amount"]
                        ok = x is not None and ref > 0 and abs(x - ref) / ref <= 0.2
                        row["status"] = "correct" if ok else "incorrect"; row["matched_gold"] = "pop" if ok else ""
                    elif kind == "coord":
                        c = to_coord(it)
                        d = min(km(c, v) for v in g)
                        row["status"] = "correct" if d <= 25 else "incorrect"; row["distance_km"] = round(d, 1)
                        row["matched_gold"] = "coord" if d <= 25 else ""
                    else:
                        hit = [q for q in g if string_match(it, names_of(q, labels, field in PLACE_FIELDS))]
                        if hit:
                            row["status"] = "correct"; row["matched_gold"] = hit[0]
                        else:
                            golds = [(labels.get(q, {}).get("en") or [q])[0] for q in g][:12]
                            key = f"{field}|{it}|{'|'.join(golds)}"
                            pending[key] = (str(it), field, golds)
                            row["status"] = "judge"; row["judge_key"] = key; row["gold_qids"] = g[:12]
                    rows.append(row)
    if pending:
        print(f"LLM judge: {len(pending)} name pairs")
        verdict = asyncio.run(judge_all(pending))
        for r in rows:
            if r.get("status") == "judge":
                v = verdict.get(r["judge_key"], -1)
                if v is not None and 0 <= v < len(r["gold_qids"]):
                    r["status"], r["matched_gold"], r["by_judge"] = "correct", r["gold_qids"][v], True
                else:
                    r["status"] = "incorrect"
    df = pd.DataFrame(rows)
    return df, gold


def summarize(df, gold, by):
    """Accuracy (precision of checkable answers), coverage (share of Wikidata facts recovered), abstention, unverifiable."""
    out = []
    for keys, d in df.groupby(by):
        keys = keys if isinstance(keys, tuple) else (keys,)
        c = (d.status == "correct").sum(); i = (d.status == "incorrect").sum()
        ab = (d.status == "abstain").sum(); un = (d.status == "unverifiable").sum()
        # coverage: distinct gold facts matched / gold facts available for the entities in this group
        n_gold = d.drop_duplicates(["qid", "model", "lang", "field"]).n_gold.sum()
        n_hit = d[d.status == "correct"].drop_duplicates(["qid", "model", "lang", "field", "matched_gold"]).shape[0]
        out.append({**dict(zip(by, keys)), "entities": d.qid.nunique(), "answered": int(c + i + un),
                    "accuracy": round(c / (c + i), 3) if c + i else None,
                    "coverage": round(n_hit / n_gold, 3) if n_gold else None,
                    "abstain_rate": round(ab / (d.status != "none").sum(), 3),
                    "unverifiable": int(un)})
    return pd.DataFrame(out)


if __name__ == "__main__":
    files = sys.argv[1:]
    df, gold = score(files)
    (ROOT / "results").mkdir(exist_ok=True)
    df.to_csv(ROOT / "results" / "items.csv", index=False)
    pd.set_option("display.width", 200)
    for by in (["model", "lang"], ["model", "lang", "region"], ["model", "lang", "type"], ["model", "lang", "bin"]):
        print(summarize(df, gold, by).to_string(index=False)); print()
