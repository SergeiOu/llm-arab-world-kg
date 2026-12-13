"""Every number quoted in the report that is not already a column of a results/*.csv table, recomputed offline from
committed or rebuildable files (results/items_v2.csv is rebuilt by python src/ladder.py). Read-only: no network, no API.
Writes results/report_numbers.txt (the same text as printed).
Usage: python src/report_numbers.py"""
import json, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import evaluate
from ladder import BASELINE, LEVELS, RAW, RES, ROOT, acc, counts, field_outcome, share
from stats import boot_diff

ITEMS = RES / "items_v2.csv"
if not ITEMS.exists():
    raise SystemExit(f"{ITEMS} not found: run python src/ladder.py first (rebuilds it offline)")
pd.set_option("display.width", 200)
df = pd.read_csv(ITEMS, low_memory=False)
df["judged"] = df.by_judge.eq(True)
MINI = ["gpt-5-mini_en", "gpt-5-mini_ar"]
out = []


def say(title, x=""):
    out.append(f"== {title}\n{x if isinstance(x, str) else x.to_string()}\n")


def frac(a, b):
    return round(a / b, 3) if b else None


# A. evaluator changes by reason
say("A. evaluator changes by reason", pd.concat({"baseline runs": df.reason[df.run.isin(BASELINE)].value_counts(),
                                                 "all runs": df.reason.value_counts()}, axis=1))

# B. Wikipedia changes by field, gpt-5-mini baseline runs
m = df[df.run.isin(MINI)]
b = pd.DataFrame({"incorrect_before": m[m.status_h == "incorrect"].field.value_counts(),
                  "flipped": m[m.reason == "wikipedia"].field.value_counts()}).fillna(0).astype(int)
say("B. Wikipedia changes by field (gpt-5-mini en + ar)",
    b.assign(share=(b.flipped / b.incorrect_before).round(2)).sort_values("flipped", ascending=False))

# C. answer counts, reasoning minimal vs low (old evaluator)
runs = ["gpt-5-mini_en", "openai_gpt-5-mini_en_eff-low", "gpt-5-mini_ar", "openai_gpt-5-mini_ar_eff-low"]
c = df[df.run.isin(runs)]
say("C. answer counts (status), minimal vs low reasoning",
    pd.crosstab([c.run, c.region], c.status)[["correct", "incorrect", "abstain"]].reindex(runs, level=0))

# D. city accuracy with and without description
runs = ["gpt-5-mini_en", "openai_gpt-5-mini_en_desc", "openai_gpt-5-mini_en_eff-low",
        "google_gemini-3.8-flash_en_eff-minimal", "google_gemini-3.8-flash_en_desc_eff-minimal"]
SAFE = {"population", "coordinates", "inception"}
say("D. city accuracy (v1, v2, v2 on fields the description does not contain)", pd.DataFrame(
    [{"run": r, "region": g, "acc_v1": acc(d.status), "acc_v2": acc(d.status_v2),
      "acc_v2_safe": acc(d.status_v2[d.field.isin(SAFE)])}
     for r in runs for g, d in df[(df.run == r) & (df.type == "city")].groupby("region")]).set_index(["run", "region"]))

# E. audit tallies
s, x = pd.read_csv(RES / "audit_v2_sample.csv"), pd.read_csv(RES / "audit_v2_wikipedia_extra.csv")
j = pd.read_csv(RES / "audit_judge_lang.csv")
wp = pd.concat([s[s.reason == "wikipedia"], x], ignore_index=True)
H = ["y", "u", "n"]
say("E1. audit_v2_sample: reason x human", pd.crosstab(s.reason, s.human))
say("E2. Wikipedia changes (sample + extra): lang x human", pd.crosstab(wp.lang, wp.human).reindex(columns=H, fill_value=0))
say("E3. name judge audit: lang x human", pd.crosstab(j.lang, j.human).reindex(columns=H, fill_value=0))
say("E3. name judge audit: lang x region x human", pd.crosstab([j.lang, j.region], j.human).reindex(columns=H, fill_value=0))
yes = (wp.human == "y").groupby(wp.lang).mean()
r_no = (j.human == "n").groupby(j.lang).mean()

# F. lower reading of the Wikipedia step
ev = pd.read_csv(RES / "ladder_evaluator.csv").set_index(["run", "region"])
say("F. lower reading: acc_h + p * (acc_v2 - acc_h), p = share of clearly right Wikipedia changes", pd.DataFrame(
    [{"run": r, "region": g, "p": round(yes[r[-2:]], 3), "acc_h": e.acc_h, "acc_v2": e.acc_v2,
      "lower": round(e.acc_h + yes[r[-2:]] * (e.acc_v2 - e.acc_h), 3)}
     for r in MINI for g in ("arab", "control") for e in [ev.loc[(r, g)]]]).set_index(["run", "region"]))


# G. name judge share and bias
def judge_bias(d, col, r):
    c, i = (d[col] == "correct").sum(), (d[col] == "incorrect").sum()
    J = (d.judged & (d[col] == "correct")).sum()
    o = field_outcome(d, col).droplevel("region")
    clean = d[(d.n_gold > 0) & (d[col] == "correct") & ~d.judged].groupby(["qid", "field"]).size()
    R, Fj = (o == "right").sum(), ((o == "right") & ~o.index.isin(clean.index)).sum()
    return {"J": J, "acc": frac(c, c + i), "acc_adj": frac(c - r * J, c + i), "right": share(o, "right"),
            "right_adj": frac(R - r * Fj, len(o)), "F": len(o), "R": R, "Fj": Fj}


e = m[(m.kind == "entity") & (m.status == "correct")]
say("G. entity answers correct at v1, and how many the name judge decided",
    e.groupby("run").judged.agg(correct="size", by_judge="sum"))
say("G. judge bias: r = audit share of wrong judge acceptances (en 1/60, ar 12/60)", pd.DataFrame(
    [{"run": run, "region": g, "level": lv, "r": round(r_no[run[-2:]], 3), **judge_bias(d, LEVELS[lv], r_no[run[-2:]])}
     for run in MINI for g, d in m[m.run == run].groupby("region") for lv in ("v1", "v2")]).set_index(["run", "region", "level"]))


# H. verifier verdicts
v = json.loads((ROOT / "data" / "wp_verdicts.json").read_text(encoding="utf-8"))
vs = pd.Series([x["v"] for x in v.values()]).value_counts()
say("H. Wikipedia verifier verdicts", f"entries: {len(v)}  s: {vs.get('s', 0)}  c: {vs.get('c', 0)}  n: {vs.get('n', 0)}  "
    f"downgraded: {sum(bool(x.get('downgraded')) for x in v.values())}")


# I. Arab minus USA with 95% bootstrap intervals over entities (stats.boot_diff: independent groups, B=2000, seed 0)
def right_counts(d):
    o = field_outcome(d, "status_v2")
    return pd.DataFrame({"c": o == "right", "i": o != "right"}).groupby(level="qid").sum()


rows = []
for run in ["gpt-5-mini_en", "google_gemini-3.8-flash_en_eff-minimal", "gpt-5-mini_ar", "google_gemini-3.8-flash_ar_eff-minimal"]:
    d = df[df.run == run]
    A, U = d[d.region == "arab"], d[d.region == "control"]
    for name, f in (("acc_v1", lambda g: counts(g, "status")), ("acc_v2", lambda g: counts(g, "status_v2")),
                    ("right_v2", right_counts)):
        a, u = f(A), f(U)
        est, lo, hi = boot_diff(a, u, "accuracy")
        rows.append({"run": run, "metric": name, "arab": frac(a.c.sum(), a.c.sum() + a.i.sum()),
                     "usa": frac(u.c.sum(), u.c.sum() + u.i.sum()), "diff": round(est, 3), "lo": round(lo, 3), "hi": round(hi, 3)})
say("I. Arab - USA with 95% bootstrap CI over entities", pd.DataFrame(rows).set_index(["run", "metric"]))

# J. volume and cost
recs = {r: evaluate.load(RAW / f"{r}.jsonl") for r in sorted(df.run.unique())}
cost = pd.Series({r: sum((x.get("usage") or {}).get("cost") or 0 for x in v) for r, v in recs.items()})
old = cost.index.isin(BASELINE) | cost.index.str.endswith("_provcheck")
say("J. volume and cost", "\n".join([
    f"runs scored: {df.run.nunique()}", f"rows in items_v2.csv: {len(df)}", f"distinct entities: {df.qid.nunique()}",
    f"raw records in those runs: {sum(map(len, recs.values()))}",
    f"usage.cost total: {cost.sum():.2f}  (baseline + provcheck runs: {cost[old].sum():.2f}; other runs: {cost[~old].sum():.2f})",
    f"runs with any usage.cost: {(cost > 0).sum()}",
    f"judge cache entries: {len(json.loads((ROOT / 'data' / 'judge_cache.json').read_text(encoding='utf-8')))}"]))

text = "\n".join(out)
print(text)
(RES / "report_numbers.txt").write_text(text, encoding="utf-8")
