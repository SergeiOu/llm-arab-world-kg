"""Build the retrieval-augmented subset: 200 low/mid-popularity entities (100 Arab world, 100 USA) whose prompt
includes their Wikidata facts as English text. Run extract.py on data/rag_subset.jsonl with --tag _rag."""
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from config import RELATIONS

ROOT = Path(__file__).parent.parent
random.seed(7)
seeds = [json.loads(l) for l in open(ROOT / "data" / "seeds.jsonl", encoding="utf-8")]
gold = {json.loads(l)["qid"]: json.loads(l)["facts"] for l in open(ROOT / "data" / "gold.jsonl", encoding="utf-8")}
labels = json.loads((ROOT / "data" / "labels.json").read_text(encoding="utf-8"))


def fmt(v, kind):
    if kind == "entity":
        return (labels.get(v, {}).get("en") or [v])[0]
    if kind == "quantity":
        return f"{int(v['amount']):,}" + (f" ({v['year']})" if v["year"] else "")
    if kind == "coord":
        return f"{v[0]:.4f}, {v[1]:.4f}"
    return str(v)


out = []
for region in ["arab", "control"]:
    pool = [s for s in seeds if s["region"] == region and s["bin"] in ("low", "mid") and gold.get(s["qid"])]
    random.shuffle(pool)
    for s in pool[:100]:
        lines = []
        for field, (prop, kind, multi) in RELATIONS[s["type"]].items():
            vals = gold[s["qid"]].get(field, [])
            if vals:
                lines.append(f"- {field}: " + "; ".join(fmt(v, kind) for v in vals[:6]))
        out.append({**s, "context": "\n".join(lines)})
with open(ROOT / "data" / "rag_subset.jsonl", "w", encoding="utf-8") as f:
    for e in out:
        f.write(json.dumps(e, ensure_ascii=False) + "\n")
print(len(out), "entities;", "example:\n" + out[0]["context"])
