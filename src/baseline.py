"""Majority baseline: answer every question with the most frequent Wikidata value for that relation among the
other entities of the same region and type (leave-one-out). It needs no knowledge about the entity, so it shows
how much accuracy can be reached by guessing the typical answer (e.g. 'Egypt', 'politician')."""
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from config import RELATIONS
from matching import km

ROOT = Path(__file__).parent.parent


def main():
    seeds = [json.loads(l) for l in open(ROOT / "data" / "seeds.jsonl", encoding="utf-8")]
    gold = {json.loads(l)["qid"]: json.loads(l)["facts"] for l in open(ROOT / "data" / "gold.jsonl", encoding="utf-8")}
    rows = []
    for e in seeds:
        peers = [s for s in seeds if s["region"] == e["region"] and s["type"] == e["type"] and s["qid"] != e["qid"]]
        for field, (prop, kind, multi) in RELATIONS[e["type"]].items():
            g = gold.get(e["qid"], {}).get(field)
            if not g:
                continue
            vals = [v for p in peers for v in gold.get(p["qid"], {}).get(field, [])]
            if not vals:
                continue
            if kind == "entity" or kind == "year":
                pred = Counter(vals).most_common(1)[0][0]
                ok = pred in g
            elif kind == "quantity":
                pred = float(np.median([v["amount"] for v in vals]))
                ref = max(g, key=lambda v: (v["preferred"], v["year"] or 0))["amount"]
                ok = ref > 0 and abs(pred - ref) / ref <= 0.2
            else:
                pred = (float(np.mean([v[0] for v in vals])), float(np.mean([v[1] for v in vals])))
                ok = min(km(pred, v) for v in g) <= 25
            rows.append({"qid": e["qid"], "region": e["region"], "type": e["type"], "bin": e["bin"], "field": field,
                         "correct": ok})
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "baseline_items.csv", index=False)
    out = df.groupby(["region"]).correct.mean().round(3)
    print("majority baseline accuracy by region:\n", out)
    print("overall:", round(df.correct.mean(), 3))
    print(df.groupby(["type", "field"]).correct.mean().round(2))
    return df


if __name__ == "__main__":
    main()
