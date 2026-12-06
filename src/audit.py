"""Step 7: draw 100 scored items (gpt-5-mini, correct or incorrect, stratified by region x language x status)
for a manual check of the evaluator. Writes results/audit_sample.csv with an empty "human" column
(fill with correct / incorrect / unsure). Then: python src/audit.py agree"""
import json, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).parent.parent
P = ROOT / "results" / "audit_sample.csv"

if len(sys.argv) > 1 and sys.argv[1] == "agree":
    d = pd.read_csv(P).dropna(subset=["human"])
    d = d[d.human.isin(["correct", "incorrect"])]
    print(f"{len(d)} audited items, agreement with the evaluator: {(d.human == d.status).mean():.3f}")
    print(pd.crosstab(d.status, d.human, rownames=["evaluator"], colnames=["human"]))
    sys.exit()

items = pd.read_csv(ROOT / "results" / "items.csv", low_memory=False)
items = items[(items.model == "gpt-5-mini") & items.status.isin(["correct", "incorrect"]) & (items.kind == "entity")]
labels = {}
for p in sorted((ROOT / "data").glob("labels*.json")):
    labels.update(json.loads(p.read_text(encoding="utf-8")))
names = {json.loads(l)["qid"]: json.loads(l)["label_en"] for l in open(ROOT / "data" / "seeds.jsonl", encoding="utf-8")}
gold = {json.loads(l)["qid"]: json.loads(l)["facts"] for l in open(ROOT / "data" / "gold.jsonl", encoding="utf-8")}
parts = [g.sample(min(len(g), 13), random_state=364) for _, g in items.groupby(["region", "lang", "status"])]
s = pd.concat(parts).sample(frac=1, random_state=1).head(100)
s["entity"] = s.qid.map(names)
s["wikidata_values"] = [" | ".join((labels.get(q, {}).get("en") or [q])[0] for q in gold.get(r.qid, {}).get(r.field, []))[:200]
                        for r in s.itertuples()]
s["by_judge"] = s.get("by_judge", False).fillna(False)
s["human"] = ""
s[["qid", "entity", "region", "lang", "field", "answer", "wikidata_values", "status", "by_judge", "human"]].to_csv(P, index=False)
print(len(s), "items written to", P)
print(s.groupby(["region", "lang", "status"]).size())
