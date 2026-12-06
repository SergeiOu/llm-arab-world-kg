"""Compare answers with and without retrieved Wikidata facts on the 200-entity retrieval subset."""
import json, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from evaluate import score, summarize

ROOT = Path(__file__).parent.parent
sub = {json.loads(l)["qid"] for l in open(ROOT / "data" / "rag_subset.jsonl", encoding="utf-8")}
raw = ROOT / "data" / "raw"
df, _ = score([raw / "gpt-5-mini_en.jsonl", raw / "gpt-5-mini_ar.jsonl", raw / "gpt-5-mini_en_rag.jsonl",
               raw / "gpt-5-mini_ar_rag.jsonl"])
df = df[df.qid.isin(sub)]
# score() does not know which file a row came from: tag rows by recomputing from the raw files
rag_keys = set()
for l in ("en", "ar"):
    for r in map(json.loads, open(raw / f"gpt-5-mini_{l}_rag.jsonl", encoding="utf-8")):
        rag_keys.add((r["qid"], l))
df = df.reset_index(drop=True)
# rows are appended file by file in the order given: first the two plain files, then the two rag files
n_plain = len(score([raw / "gpt-5-mini_en.jsonl", raw / "gpt-5-mini_ar.jsonl"])[0].query("qid in @sub"))
df["setting"] = ["no retrieval" if i < n_plain else "with Wikidata facts" for i in range(len(df))]
t = summarize(df, None, ["setting", "lang", "region"])
t.to_csv(ROOT / "results" / "rag.csv", index=False)
print(t.to_string(index=False))
