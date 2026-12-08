"""Step 12: compare all models and build the voted graph.
Scores every seed run in data/raw (any model; the Arabic run that also gives the English name is labelled
"<model> + EN name"), then counts for each triple how many models agree on it.
Writes results/models_full.csv (models run on all seeds), results/models_subset.csv (all models, on the entities
every model answered), results/ensemble_calibration.csv, results/ensemble_summary.csv and results/kg_ensemble.csv."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from evaluate import score, summarize
from analyze import agree
from matching import norm

ROOT = Path(__file__).parent.parent
RES, RAW = ROOT / "results", ROOT / "data" / "raw"
BY = ["model", "lang", "region"]
ANSWERED = ["correct", "incorrect", "unverifiable"]


def support(d):
    """For each answer: how many models (its own included) give an agreeing answer for the same entity, relation and language."""
    out = pd.Series(1, index=d.index)
    for _, g in d.groupby(["qid", "lang", "field"]):
        if g.model.nunique() < 2:
            continue
        recs = g[["model", "kind", "answer", "matched_gold"]].to_dict("index")
        for i, a in recs.items():
            q = str(a["matched_gold"])
            out[i] = len({a["model"]} | {b["model"] for b in recs.values()
                                         if (q.startswith("Q") and q == str(b["matched_gold"])) or agree(a["kind"], a["answer"], b["answer"])})
    return out


def quality(name, rows, everything):
    c, i = (rows.status == "correct").sum(), (rows.status == "incorrect").sum()
    n_gold = everything.drop_duplicates(["qid", "lang", "field"]).n_gold.sum()
    hit = rows[rows.status == "correct"].drop_duplicates(["qid", "lang", "field", "matched_gold"]).shape[0]
    return {"graph": name, "triples": len(rows), "precision": round(c / (c + i), 3), "coverage": round(hit / n_gold, 3)}


if __name__ == "__main__":
    plain = sorted(list(RAW.glob("*_en.jsonl")) + list(RAW.glob("*_ar.jsonl")))
    df, gold = score(plain)
    both = sorted(RAW.glob("*_ar_both.jsonl"))
    if both:
        b = score(both)[0]
        df = pd.concat([df, b.assign(model=b.model + " + EN name")], ignore_index=True)
    df["model"] = df.model.str.split("/").str[-1]  # drop the provider prefix of OpenRouter names

    n = df.groupby("model").qid.nunique()
    full = df[df.model.isin(n[n >= 0.9 * n.max()].index)]
    common = set.intersection(*(set(g.qid) for _, g in df.groupby(["model", "lang"])))
    sub = df[df.qid.isin(common)]
    t_full, t_sub = summarize(full, gold, BY), summarize(sub, gold, BY)
    t_full.to_csv(RES / "models_full.csv", index=False); t_sub.to_csv(RES / "models_subset.csv", index=False)

    # self-check: the new code path reproduces the reported gpt-5-mini numbers
    ref = pd.read_csv(RES / "summary_region.csv").set_index(BY).accuracy
    for r in t_full[t_full.model == "gpt-5-mini"].itertuples():
        assert abs(r.accuracy - ref[(r.model, r.lang, r.region)]) < 1e-9, (r, ref[(r.model, r.lang, r.region)])

    # voting: one vote per model, so the "+ EN name" run (same model, other prompt) does not vote
    v = df[df.status.isin(ANSWERED) & ~df.model.str.contains("EN name")].copy()
    v["support"] = support(v)
    cal = []
    for scope, d in (("all seeds, models run on all", v[v.model.isin(full.model.unique())]), ("common subset, all models", v[v.qid.isin(common)])):
        d = d[d.status != "unverifiable"].assign(support=support(d))
        for s, g in d.groupby("support"):
            cal.append({"scope": scope, "models_agreeing": s, "n": len(g), "accuracy": round((g.status == "correct").mean(), 3)})
    pd.DataFrame(cal).to_csv(RES / "ensemble_calibration.csv", index=False)

    # ponytail: duplicates are merged on the Wikidata id or the normalized string, so two spellings of an
    # unlinked name stay as two triples; cluster with agree() if the graph is used beyond these counts
    v["key"] = v.matched_gold.where(v.matched_gold.astype(str).str.startswith("Q"), v.answer.map(norm))
    union = v.sort_values("support", ascending=False).drop_duplicates(["qid", "lang", "field", "key"])
    cols = ["qid", "type", "region", "lang", "field", "answer", "matched_gold", "status", "support"]
    union[union.support >= 2][cols].to_csv(RES / "kg_ensemble.csv", index=False)
    everything = df[df.status != "none"]
    summ = pd.DataFrame([quality("gpt-5-mini alone", v[v.model == "gpt-5-mini"], everything),
                         quality("union of all models", union, everything)]
                        + [quality(f"{k}+ models agree", union[union.support >= k], everything)
                           for k in range(2, int(union.support.max()) + 1)])
    summ.to_csv(RES / "ensemble_summary.csv", index=False)

    pd.set_option("display.width", 220)
    for title, t in (("models on all seeds", t_full), (f"all models on the {len(common)} common entities", t_sub),
                     ("accuracy by number of agreeing models", pd.DataFrame(cal)), ("graphs", summ)):
        print(f"== {title}"); print(t.to_string(index=False)); print()
