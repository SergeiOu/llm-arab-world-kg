"""Step 5b: score the hop-1 entities (found by expanding the model's own answers) and compare them with the seeds.
Writes results/hop1.csv and results/hop1_items.csv."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from evaluate import score, summarize

ROOT = Path(__file__).parent.parent

if __name__ == "__main__":
    raw = ROOT / "data" / "raw"
    df, gold = score([raw / "gpt-5-mini_en_hop1.jsonl", raw / "gpt-5-mini_ar_hop1.jsonl"], entity_files=("hop1.jsonl",))
    df.to_csv(ROOT / "results" / "hop1_items.csv", index=False)
    seeds = pd.read_csv(ROOT / "results" / "items.csv")
    seeds = seeds[seeds.model == "gpt-5-mini"]
    rows = []
    for name, d in (("seed", seeds), ("hop1", df)):
        for (region, lang), g in d.groupby(["region", "lang"]):
            c, i = (g.status == "correct").sum(), (g.status == "incorrect").sum()
            rows.append({"set": name, "region": region, "lang": lang, "entities": g.qid.nunique(),
                         "answered": c + i, "accuracy": round(c / (c + i), 3) if c + i else None,
                         "abstain": round((g.status == "abstain").mean(), 3)})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "hop1.csv", index=False)
    print(out.to_string(index=False))
    print(summarize(df, gold, ["region", "type", "lang"]).to_string(index=False))
