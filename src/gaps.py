"""Arabic Wikidata gaps: (1) values in our gold facts that have no Arabic label, by region; (2) candidate Arabic
labels for them, taken from the model's Arabic answers that the evaluator matched to that value; (3) candidate new
facts: answers Wikidata cannot verify (no value) that the model repeats in 5/5 resamples."""
import json, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))

ROOT = Path(__file__).parent.parent
labels = json.loads((ROOT / "data" / "labels.json").read_text(encoding="utf-8"))
seeds = {json.loads(l)["qid"]: json.loads(l) for l in open(ROOT / "data" / "seeds.jsonl", encoding="utf-8")}
gold = [json.loads(l) for l in open(ROOT / "data" / "gold.jsonl", encoding="utf-8")]
rows = []
for g in gold:
    for f, vals in g["facts"].items():
        for v in vals:
            if isinstance(v, str) and v.startswith("Q"):
                rows.append({"region": seeds[g["qid"]]["region"], "value": v, "has_ar": bool(labels.get(v, {}).get("ar")),
                             "has_en": bool(labels.get(v, {}).get("en"))})
d = pd.DataFrame(rows).drop_duplicates(["region", "value"])
print("share of fact values WITHOUT an Arabic label, by region:\n", (1 - d.groupby("region").has_ar.mean()).round(3))
print("without an English label:\n", (1 - d.groupby("region").has_en.mean()).round(3))
items = pd.read_csv(ROOT / "results" / "items.csv")
ar_ok = items[(items.lang == "ar") & (items.status == "correct") & items.matched_gold.astype(str).str.startswith("Q")]
cand = ar_ok[ar_ok.matched_gold.map(lambda q: not labels.get(q, {}).get("ar"))]
cand = cand.drop_duplicates(["matched_gold", "answer"])[["matched_gold", "answer", "field", "region"]]
cand["english_label"] = cand.matched_gold.map(lambda q: (labels.get(q, {}).get("en") or [""])[0])
cand.to_csv(ROOT / "results" / "candidate_arabic_labels.csv", index=False)
print(f"\ncandidate Arabic labels for values that lack one: {cand.matched_gold.nunique()}")
print(cand.head(10).to_string(index=False))
c = pd.read_csv(ROOT / "results" / "items_with_consistency.csv") if (ROOT / "results" / "items_with_consistency.csv").exists() else None
# consistency was computed only for checkable answers; recompute for unverifiable ones
sys.path.insert(0, str(ROOT / "src"))
from analyze import agree
from matching import as_list
samples = {}
for r in map(json.loads, open(ROOT / "data" / "raw" / "gpt-5-mini_en_s5.jsonl", encoding="utf-8")):
    if isinstance(r["answer"], dict):
        samples.setdefault(r["qid"], []).append(r["answer"])
u = items[(items.model == "gpt-5-mini") & (items.lang == "en") & (items.status == "unverifiable")].copy()


def cons(row):
    ss = samples.get(row.qid, [])
    return sum(any(agree(row.kind, row.answer, it) for it in ([s.get(row.field)] if row.kind == "coord" else as_list(s.get(row.field)))) for s in ss) / max(len(ss), 1)


u["consistency"] = u.apply(cons, axis=1)
hi = u[u.consistency == 1.0]
hi[["qid", "region", "type", "field", "answer"]].assign(label=hi.qid.map(lambda q: seeds[q]["label_en"])).to_csv(
    ROOT / "results" / "candidate_new_facts.csv", index=False)
print(f"\nunverifiable answers: {len(u)}; repeated in 5/5 resamples (candidate new facts): {len(hi)}")
print(hi.groupby(["region", "field"]).size().sort_values(ascending=False).head(10))
