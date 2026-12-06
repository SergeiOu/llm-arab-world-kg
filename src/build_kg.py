"""Step 8: write the knowledge graph extracted from gpt-5-mini (seeds + hop-1, English and Arabic prompts).
One row per triple: subject, relation, object as the model wrote it, the Wikidata entity it was linked to (if any),
the verification status, and the self-consistency score (English seeds only).
Writes results/kg_triples.csv and results/kg_stats.txt."""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).parent.parent

if __name__ == "__main__":
    ents = {}
    for f in ("seeds.jsonl", "hop1.jsonl"):
        p = ROOT / "data" / f
        if p.exists():
            ents.update({e["qid"]: e for e in map(json.loads, open(p, encoding="utf-8"))})
    items = pd.read_csv(ROOT / "results" / "items.csv", low_memory=False)
    cons = pd.read_csv(ROOT / "results" / "items_with_consistency.csv", low_memory=False)
    cons = cons[["qid", "model", "lang", "field", "answer", "consistency"]].drop_duplicates(["qid", "model", "lang", "field", "answer"])
    parts = [items.merge(cons, on=["qid", "model", "lang", "field", "answer"], how="left")]
    if (ROOT / "results" / "hop1_items.csv").exists():
        parts.append(pd.read_csv(ROOT / "results" / "hop1_items.csv", low_memory=False).assign(hop=1))
    d = pd.concat(parts, ignore_index=True)
    d = d[(d.model == "gpt-5-mini") & d.status.isin(["correct", "incorrect", "unverifiable"])]
    d["hop"] = d.get("hop", 0).fillna(0).astype(int)
    d["subject"] = d.qid.map(lambda q: ents.get(q, {}).get("label_en", q))
    d["object_qid"] = d.matched_gold.where(d.matched_gold.astype(str).str.startswith("Q"), "")
    cols = ["qid", "subject", "type", "region", "hop", "lang", "field", "answer", "object_qid", "status", "consistency"]
    kg = d[[c for c in cols if c in d.columns]].rename(columns={"qid": "subject_qid", "field": "relation", "answer": "object"})
    kg.to_csv(ROOT / "results" / "kg_triples.csv", index=False)
    lines = [f"triples: {len(kg)}", f"subjects: {kg.subject_qid.nunique()}",
             f"objects linked to Wikidata: {(kg.object_qid != '').sum()}",
             kg.groupby(["lang", "status"]).size().to_string()]
    (ROOT / "results" / "kg_stats.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
