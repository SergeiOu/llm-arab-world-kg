"""Cross-lingual consistency: for (entity, relation) pairs that gpt-5-mini answers correctly with the English prompt,
what does the Arabic prompt give? (first answer per pair). Writes results/crosslingual.csv."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).parent.parent

if __name__ == "__main__":
    d = pd.read_csv(ROOT / "results" / "items.csv", low_memory=False)
    d = d[d.model == "gpt-5-mini"].drop_duplicates(["qid", "lang", "field"])
    w = d.pivot_table(index=["qid", "region", "field", "kind"], columns="lang", values="status", aggfunc="first").reset_index()
    w = w[w.en == "correct"]
    rows = []
    for keys, g in list(w.groupby("region")) + list(w.groupby(["kind", "region"])):
        keys = keys if isinstance(keys, tuple) else ("all", keys)
        vc = g.ar.value_counts(normalize=True)
        rows.append({"kind": keys[0], "region": keys[1], "n": len(g), **{s: round(vc.get(s, 0), 3) for s in ["correct", "incorrect", "abstain"]}})
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / "results" / "crosslingual.csv", index=False)
    print(t.to_string(index=False))
