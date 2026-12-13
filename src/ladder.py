"""Evaluator ladder: score every run in data/raw at three levels and compare prompts, reasoning effort and models.
  v1 = evaluate.score (frozen rules)   h = + Wikidata hierarchy (hier.py)   v2 = + Wikipedia evidence (wiki.py)
Runs are found by file name: <model>_<lang>[_both|_desc][_eff-<level>][_provcheck].jsonl; other files (*_s5, *_hop1,
*_rag) are other experiments and are skipped. The base run of a (model, language) is its native, non-check run with
the lowest effort (default < none < minimal < low < medium < high; ties: most entities).
Writes to results/: items_v2.csv, ladder_evaluator.csv, ladder_prompt.csv, ladder_models.csv, ladder_vote.csv,
ladder_language.csv, waterfall.csv; with audit also audit_v2_sample.csv and audit_judge_lang.csv (only if they do not
exist yet).
verify: first send uncached claims to the paid Wikipedia verifier; without it no verifier call is made.
Usage: python src/ladder.py [verify] [audit]"""
import json, re, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import evaluate, hier, wiki
from evaluate import summarize
from matching import norm
from models_eval import support, quality, ANSWERED
from stats import boot_paired

ROOT = Path(__file__).parent.parent
RAW, RES = ROOT / "data" / "raw", ROOT / "results"
HIER, VERDICTS = hier.OUT, wiki.VCACHE
RUN = re.compile(r"^(?P<model>.+?)_(?P<lang>en|ar)(?:_(?P<name>both|desc))?"
                 r"(?:_eff-(?P<effort>none|minimal|low|medium|high))?(?P<check>_provcheck)?$")
EFFORT = ["default", "none", "minimal", "low", "medium", "high"]
BASELINE = ["gpt-5-mini_en", "gpt-5-mini_ar", "gpt-5-nano_en", "gpt-5-nano_ar"]
BY = ["model", "lang", "region"]
LEVELS = {"v1": "status", "h": "status_h", "v2": "status_v2"}
ALWAYS_LEAKED = {"person": {"country_of_citizenship", "occupation"}, "city": {"country", "located_in_administrative_unit"},
                 "org": {"country", "instance_of", "industry"}}
BUCKETS = ["already correct", "hierarchy", "wikipedia", "english name", "description", "description (leaked field)",
           "more reasoning", "stronger or other model", "none", "total"]
REG = {"arab": "Arab", "control": "USA"}
acc = hier.acc


def abort(ok, msg):
    if not ok:
        raise SystemExit(f"ABORT: {msg}")


# ---------- runs ----------
def parse_run(stem):
    m = RUN.match(stem)
    return m and {"lang": m["lang"], "name": m["name"] or "native", "effort": m["effort"] or "default",
                  "check": bool(m["check"])}


def discover(files):
    rows = []
    for p in map(Path, files):
        r = parse_run(p.stem)
        recs = evaluate.load(p) if r else []
        if recs:
            rows.append({"run": p.stem, "model": recs[0]["model"].split("/")[-1], **r,
                         "entities": len({x["qid"] for x in recs if x.get("sample", 0) == 0})})
    return pd.DataFrame(rows, columns=["run", "model", "lang", "name", "effort", "check", "entities"])


def base_runs(runs):
    """{(model, lang): run}"""
    r = runs[(runs.name == "native") & ~runs.check.astype(bool)]
    r = r.assign(rank=r.effort.map(EFFORT.index)).sort_values(["rank", "entities", "run"], ascending=[True, False, True])
    r = r.drop_duplicates(["model", "lang"])
    return dict(zip(zip(r.model, r.lang), r.run))


def check_judged(df, path=None):
    """A failed judge call is silently scored incorrect: every judged pair must be in the judge cache."""
    path = Path(path or evaluate.JCACHE)
    cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    keys = df["judge_key"].dropna() if "judge_key" in df else pd.Series(dtype=object)
    miss = ~keys.isin(cache.keys())
    if miss.any():
        print(f"{keys[miss].nunique()} name pairs ({int(miss.sum())} rows) have no verdict in {path.name}: "
              "their judge calls failed and they were scored incorrect")
        raise SystemExit("re-run python src/ladder.py to judge them again")


def load_json(p, empty, effect):
    if Path(p).exists():
        return json.loads(Path(p).read_text(encoding="utf-8"))
    print(f"WARNING: {p} not found, treated as empty: {effect}")
    return empty


# ---------- leaks ----------
def leaked(entity, field, kind, gold_values, labels):
    """Does the Wikidata description shown in a desc prompt give this field away?"""
    if field in ALWAYS_LEAKED.get(entity["type"], ()):
        return True
    desc = norm(entity.get("description_en") or "")
    if kind == "year":
        return any(str(v) in re.findall(r"\d+", desc) for v in gold_values)
    if kind == "entity":
        names = {norm(n) for q in gold_values for l in ("en", "ar") for n in labels.get(q, {}).get(l, [])}
        return any(len(n) >= 4 and f" {n} " in f" {desc} " for n in names)
    return False


def leak_pairs(df, ents, gold, labels):
    pairs = df[["qid", "field", "kind"]].drop_duplicates()
    return {(q, f) for q, f, k in pairs.itertuples(index=False)
            if leaked(ents[q], f, k, gold.get(q, {}).get(f, []), labels)}


# ---------- tables ----------
def regions(d):
    return [*d.groupby("region"), ("all", d)]


def counts(g, col, index=None):
    """Per-entity #correct (c) and #incorrect (i) at one status level."""
    t = pd.crosstab(g.qid, g[col]).reindex(columns=["correct", "incorrect"], fill_value=0).set_axis(["c", "i"], axis=1)
    return t if index is None else t.reindex(index, fill_value=0)


def ci(a, b):
    return [round(x, 3) for x in boot_paired(a, b)]


def abstain(d):
    return round((d.status == "abstain").sum() / max((d.status != "none").sum(), 1), 3)


def field_outcome(d, col):
    """One outcome per (qid, field, region) with a Wikidata value: right if any answer is correct, else empty if the
    model abstained, else wrong."""
    d = d[d.n_gold > 0]
    o = d[col].map({"correct": 2, "abstain": 1}).fillna(0).groupby([d.qid, d.field, d.region]).max()
    return o.map({2: "right", 1: "empty", 0: "wrong"})


def share(s, k):
    return round((s == k).sum() / max(len(s), 1), 3)


OUTCOMES = ["right", "wrong", "empty"]
SHARE_COLS = [f"{k}_{lv}" for lv in ("v1", "v2") for k in OUTCOMES]


def level_stats(g):
    """Coverage is a share of Wikidata facts, so it stops at h: a Wikipedia-only correct is not a Wikidata fact.
    right/wrong/empty: shares of asked fields (with a Wikidata value); an empty answer is a miss."""
    t = lambda s, m: summarize(g.assign(status=g[s], matched_gold=g[m]), None, ["run"]).iloc[0]
    v1, h = t("status", "matched_gold"), t("status_h", "matched_gold_h")
    o = {lv: field_outcome(g, LEVELS[lv]) for lv in ("v1", "v2")}
    return {"entities": g.qid.nunique(), "checkable": int(g.status.isin(["correct", "incorrect"]).sum()),
            "acc_v1": v1.accuracy, "acc_h": h.accuracy, "acc_v2": acc(g.status_v2), "acc_ext": acc(g.status_ext),
            "cov_v1": v1.coverage, "cov_h": h.coverage, "abstain_rate": abstain(g),
            **{f"{k}_{lv}": share(o[lv], k) for lv in o for k in OUTCOMES}}


EV_COLS = ["run", "model", "lang", "name", "effort", "check", "region", "entities", "checkable", "acc_v1", "acc_h", "acc_v2",
           "acc_ext", "cov_v1", "cov_h", "abstain_rate"] + [f"d_{a}_{b}{s}" for a, b in (("h", "v1"), ("v2", "h"), ("v2", "v1"))
                                                            for s in ("", "_lo", "_hi")] + SHARE_COLS
MODEL_COLS = ["scope", "model", "lang", "region", "run", "entities", "acc_v1", "acc_h", "acc_v2", "coverage",
              "abstain_rate"] + SHARE_COLS
VOTE_COLS = ["lang", "entities", "table", "label", "n", "accuracy", "coverage"]


def evaluator_table(df, runs):
    meta, rows = runs.set_index("run"), []
    for run, d in df.groupby("run", sort=False):
        for region, g in regions(d):
            row = {"run": run, **meta.loc[run, ["model", "lang", "name", "effort", "check"]].to_dict(), "region": region,
                   **level_stats(g)}
            e = {k: counts(g, c) for k, c in LEVELS.items()}
            for a, b in (("h", "v1"), ("v2", "h"), ("v2", "v1")):
                row[f"d_{a}_{b}"], row[f"d_{a}_{b}_lo"], row[f"d_{a}_{b}_hi"] = ci(e[a], e[b])
            row.update({f"flips_{k}": v for k, v in g.reason[g.reason != ""].value_counts().items()})
            rows.append(row)
    out = pd.DataFrame(rows) if rows else pd.DataFrame(columns=EV_COLS)
    flips = sorted(c for c in out if c.startswith("flips_"))
    out[flips] = out[flips].fillna(0).astype(int)
    return out[[c for c in out if c not in flips + SHARE_COLS] + flips + SHARE_COLS]


PROMPT_COLS = ["model", "lang", "base", "run", "name", "effort", "check", "scope", "region", "entities",
               "acc_v2_base", "acc_v2_run", "d_v2", "d_v2_lo", "d_v2_hi", "acc_v1_base", "acc_v1_run", "d_v1", "d_v1_lo",
               "d_v1_hi", "abstain_base", "abstain_run"]


def prompt_table(df, runs, leaks):
    rows, safe = [], pd.Series([p not in leaks for p in zip(df.qid, df.field)], index=df.index)
    for (model, lang), b in base_runs(runs).items():
        for r in runs[(runs.model == model) & (runs.lang == lang) & (runs.run != b)].itertuples():
            both = set(df.qid[df.run == b]) & set(df.qid[df.run == r.run])
            for scope, m in (("all fields", pd.Series(True, index=df.index)), ("leak-safe fields", safe)):
                for region, d in regions(df[m & df.qid.isin(both) & df.run.isin([b, r.run])]):
                    ents, B, R = sorted(set(d.qid)), d[d.run == b], d[d.run == r.run]
                    row = {"model": model, "lang": lang, "base": b, "run": r.run, "name": r.name, "effort": r.effort,
                           "check": r.check, "scope": scope, "region": region, "entities": len(ents)}
                    for lv in ("v2", "v1"):
                        col = LEVELS[lv]
                        row[f"acc_{lv}_base"], row[f"acc_{lv}_run"] = acc(B[col]), acc(R[col])
                        row[f"d_{lv}"], row[f"d_{lv}_lo"], row[f"d_{lv}_hi"] = ci(counts(R, col, ents), counts(B, col, ents))
                    rows.append({**row, "abstain_base": abstain(B), "abstain_run": abstain(R)})
    return pd.DataFrame(rows, columns=PROMPT_COLS)


def models_table(df, runs):
    rows, base = [], base_runs(runs)
    for lang in sorted(runs.lang.unique()):
        bs = {m: r for (m, l), r in base.items() if l == lang}
        common = set.intersection(*(set(df.qid[df.run == r]) for r in bs.values())) if bs else set()
        for scope in ("own entities", "common entities"):
            for model, r in bs.items():
                d = df[(df.run == r) & (df.qid.isin(common) | (scope == "own entities"))]
                for region, g in regions(d) if len(d) else []:
                    s = level_stats(g)
                    rows.append({"scope": scope, "model": model, "lang": lang, "region": region, "run": r,
                                 "entities": s["entities"], "acc_v1": s["acc_v1"], "acc_h": s["acc_h"],
                                 "acc_v2": s["acc_v2"], "coverage": s["cov_h"], "abstain_rate": s["abstain_rate"],
                                 **{c: s[c] for c in SHARE_COLS}})
    return pd.DataFrame(rows, columns=MODEL_COLS)


def vote_table(df, runs):
    """One vote per model (its base run), on the entities every base run of the language covers, at the v2 status."""
    rows, base = [], set(base_runs(runs).values())
    for lang, d in df[df.run.isin(base)].groupby("lang"):
        common = set.intersection(*(set(g.qid) for _, g in d.groupby("run")))
        d = d[d.qid.isin(common)]
        v = d[d.status_v2.isin(ANSWERED)].assign(matched_gold=lambda x: x.matched_gold_h)
        if v.empty:
            continue
        v["support"] = support(v)
        for s, g in v[v.status_v2.isin(["correct", "incorrect"])].groupby("support"):
            rows.append({"lang": lang, "entities": len(common), "table": "accuracy by agreeing models",
                         "label": f"{s} models agree", "n": len(g), "accuracy": acc(g.status_v2), "coverage": None})
        v["key"] = v.matched_gold.where(v.matched_gold.astype(str).str.startswith("Q"), v.answer.map(norm))
        union = v.sort_values("support", ascending=False, kind="stable").drop_duplicates(["qid", "field", "key"])
        graphs = [("gpt-5-mini alone", v[v.model == "gpt-5-mini"]), ("union of all models", union)] + [
            (f"{k}+ models agree", union[union.support >= k]) for k in range(2, d.run.nunique() + 1)]
        everything = d[d.status != "none"]
        for name, g in graphs:
            if len(g):  # precision at v2; coverage at h (Wikipedia-only corrects are not Wikidata facts)
                p, c = quality(name, g.assign(status=g.status_v2), everything), quality(name, g.assign(status=g.status_h), everything)
                rows.append({"lang": lang, "entities": len(common), "table": "graph", "label": name, "n": p["triples"],
                             "accuracy": p["precision"], "coverage": c["coverage"]})
    return pd.DataFrame(rows, columns=VOTE_COLS)


LANG_COLS = ["model", "name", "effort", "check", "run_en", "run_ar", "region", "level", "entities", "fields",
             *[f"{k}_{l}" for l in ("en", "ar") for k in OUTCOMES], "gap_right", "gap_lo", "gap_hi",
             *[f"en_right_ar_{k}" for k in OUTCOMES], "both_fields", "acc_both_en", "acc_both_ar"]


def language_table(df, runs):
    """English vs Arabic run of the same model, effort and prompt, on the entities both cover; an empty answer is a
    miss. An Arabic both run (English name given) is paired with the English native run."""
    en, ar = runs[runs.lang == "en"], runs[runs.lang == "ar"]
    pairs = ar.assign(pair=ar.name.replace("both", "native")).merge(
        en, left_on=["model", "pair", "effort", "check"], right_on=["model", "name", "effort", "check"], suffixes=("_ar", "_en"))
    rows = []
    for p in pairs.itertuples():
        both = set(df.qid[df.run == p.run_en]) & set(df.qid[df.run == p.run_ar])
        for region, d in regions(df[df.qid.isin(both) & df.run.isin([p.run_en, p.run_ar])]) if both else []:
            ents = sorted(set(d.qid))
            for lv in ("v1", "v2"):
                o = pd.concat({l: field_outcome(d[d.run == r], LEVELS[lv]) for l, r in (("en", p.run_en), ("ar", p.run_ar))},
                              axis=1)
                e = {l: pd.DataFrame({"c": o[l] == "right", "i": o[l] != "right"}).groupby(level="qid").sum()
                     .reindex(ents, fill_value=0) for l in ("en", "ar")}
                gap, lo, hi = ci(e["en"], e["ar"])
                ok, ans = o[o.en == "right"], o[(o.en != "empty") & (o.ar != "empty")]
                rows.append({"model": p.model, "name": p.name_ar, "effort": p.effort, "check": p.check, "run_en": p.run_en,
                             "run_ar": p.run_ar, "region": region, "level": lv, "entities": len(ents), "fields": len(o),
                             **{f"{k}_{l}": share(o[l], k) for l in ("en", "ar") for k in OUTCOMES},
                             "gap_right": gap, "gap_lo": lo, "gap_hi": hi,
                             **{f"en_right_ar_{k}": share(ok.ar, k) for k in OUTCOMES}, "both_fields": len(ans),
                             "acc_both_en": share(ans.en, "right"), "acc_both_ar": share(ans.ar, "right")})
    return pd.DataFrame(rows, columns=LANG_COLS)


def fixed_by(df, rs, col):
    d = df[df.run.isin(rs) & (df[col] == "correct")]
    return set(zip(d.qid, d.field))


def attribute(df, runs, leaks, model="gpt-5-mini"):
    """Every (entity, field, lang) with a Wikidata value in the model's base run: baseline outcome and the first
    step that makes a not-correct one correct."""
    base, info, out = base_runs(runs), runs.set_index("run"), []
    for lang in ("en", "ar"):
        b = base.get((model, lang))
        if not b:
            continue
        mine = runs[(runs.model == model) & (runs.lang == lang) & ~runs.check.astype(bool)]
        higher = mine.run[(mine.name == "native") & (mine.effort.map(EFFORT.index) > EFFORT.index(info.effort[b]))]
        steps = [("hierarchy", [b], "status_h"), ("wikipedia", [b], "status_v2")] + (
            [("english name", list(mine.run[mine.name == "both"]), "status_v2")] if lang == "ar" else []) + [
            ("description", list(mine.run[mine.name == "desc"]), "status_v2"),
            ("more reasoning", list(higher), "status_v2"),
            ("stronger or other model", [r for (m, l), r in base.items() if l == lang and m != model], "status_v2")]
        fixes = [(name, fixed_by(df, rs, col)) for name, rs, col in steps]
        for (q, f, region), v in field_outcome(df[df.run == b], "status").items():
            bucket = "already correct" if v == "right" else next((n for n, s in fixes if (q, f) in s), "none")
            if bucket == "description" and (q, f) in leaks:
                bucket = "description (leaked field)"
            out.append({"lang": lang, "region": region, "qid": q, "field": f, "bucket": bucket,
                        "baseline": {"right": "correct", "empty": "abstain", "wrong": "incorrect"}[v]})
    return pd.DataFrame(out, columns=["lang", "region", "qid", "field", "baseline", "bucket"])


def waterfall(df, runs, leaks):
    """Counts per lang x region x baseline outcome x bucket; total = all not-correct pairs of the lang x region."""
    a = attribute(df, runs, leaks)
    allp = a.groupby(["lang", "region"]).size()
    wrong = a[a.baseline != "correct"].groupby(["lang", "region"]).size().reindex(allp.index, fill_value=0)
    t = pd.concat([a.groupby(["lang", "region", "baseline", "bucket"]).size().reset_index(name="pairs"),
                   wrong.reset_index(name="pairs").assign(baseline="incorrect+abstain", bucket="total")])
    keys = list(zip(t.lang, t.region))
    t["share_of_pairs"] = (t.pairs / allp.reindex(keys).values).round(3)
    t["share_of_wrong"] = (t.pairs / wrong.reindex(keys).clip(lower=1).values).round(3).where(t.baseline != "correct")
    t["bucket"] = pd.Categorical(t.bucket, BUCKETS)
    return t.sort_values(["lang", "region", "bucket", "baseline"], ascending=[False, True, True, True]).reset_index(drop=True)


def gold_labels(gold, labels, q, f):
    lab = lambda v: (labels.get(v, {}).get("en") or [v])[0] if isinstance(v, str) else v.get("amount") if isinstance(v, dict) else v
    return " | ".join(str(lab(v)) for v in gold[q][f])


def audit_judge(df, runs, gold, labels, ents, path):
    """Judge-accepted answers of gpt-5-mini's base runs: 60 per language, 30 per region where available."""
    if path.exists():
        print(f"{path.name} exists, not overwritten"); return
    base = [r for (m, _), r in base_runs(runs).items() if m == "gpt-5-mini"]
    j = df[df.run.isin(base) & (df.status == "correct") & df.by_judge.eq(True)].sample(frac=1, random_state=0)
    j = j.assign(k=j.groupby(["lang", "region"]).cumcount()).sort_values("k", kind="stable").groupby("lang").head(60)
    pd.DataFrame([{"qid": r.qid, "entity": ents[r.qid]["label_en"], "region": r.region, "lang": r.lang, "field": r.field,
                   "answer": r.answer, "wikidata_values": gold_labels(gold, labels, r.qid, r.field), "human": "", "note": ""}
                  for r in j.itertuples()],
                 columns=["qid", "entity", "region", "lang", "field", "answer", "wikidata_values", "human", "note"]
                 ).to_csv(path, index=False)
    print(f"wrote {path.name}: {len(j)} judge-accepted answers of gpt-5-mini")


def audit_sample(df, runs, gold, labels, ents, hj, path):
    if path.exists():
        print(f"{path.name} exists, not overwritten"); return
    base = [r for (m, _), r in base_runs(runs).items() if m == "gpt-5-mini"]
    ch = df[df.run.isin(base) & (df.status != df.status_v2)].sample(frac=1, random_state=0)
    ch = ch.assign(k=ch.groupby(["reason", "lang", "region"]).cumcount()).sort_values("k", kind="stable").head(100)

    def evidence(r):
        if r.reason == "wikipedia":
            return r.wp_quote
        hit = hier._find(r.answer, r.field, gold[r.qid][r.field], hj)
        return (hj["names"].get(hit[1]) or [hit[1]])[0] if hit else ""

    pd.DataFrame([{"qid": r.qid, "entity": ents[r.qid]["label_en"], "region": r.region, "lang": r.lang, "field": r.field,
                   "answer": r.answer, "wikidata_values": gold_labels(gold, labels, r.qid, r.field),
                   "reason": r.reason, "evidence": evidence(r), "human": "", "note": ""} for r in ch.itertuples()],
                 columns=["qid", "entity", "region", "lang", "field", "answer", "wikidata_values", "reason", "evidence",
                          "human", "note"]).to_csv(path, index=False)
    print(f"wrote {path.name}: {len(ch)} changed verdicts of gpt-5-mini")


# ---------- pipeline ----------
def checks(df, n):
    abort(len(df) == n, f"{n} rows scored, {len(df)} after the hierarchy and Wikipedia passes")
    for a, b in (("status", "status_h"), ("status_h", "status_v2")):
        ch = df[a] != df[b]
        abort(((df[a][ch] == "incorrect") & (df[b][ch] == "correct")).all(), f"{a} -> {b} is not only incorrect -> correct")
    other = df[["status", "status_h", "status_v2"]].isin(["abstain", "none", "unverifiable"]).any(axis=1)
    abort(((df.status == df.status_h) & (df.status_h == df.status_v2))[other].all(), "abstain/none/unverifiable rows changed")
    b = df[df.run.isin(BASELINE)]
    if len(b):
        got = summarize(b, None, BY).set_index(BY).accuracy
        ref = pd.read_csv(RES / "summary_region.csv").set_index(BY).accuracy
        abort((got == ref.reindex(got.index)).all(), f"baseline accuracy not reproduced:\n{pd.concat([got, ref], axis=1)}")


def pipeline(files=None, verify=False, audit=False, out=RES):
    files = sorted(RAW.glob("*.jsonl")) if files is None else list(map(Path, files))
    runs = discover(files)
    print(f"{len(runs)} runs:\n{runs.to_string(index=False)}\n")
    df, gold = evaluate.score([p for p in files if p.stem in set(runs.run)])
    df["model"] = df.model.str.split("/").str[-1]
    check_judged(df)
    n = len(df)
    hj = load_json(HIER, {"up": {}, "names": {}}, "no hierarchy pass (acc_h = acc_v1)")
    df = hier.apply_hier(df, gold, hj)
    abort(len(df) == n, "the hierarchy pass changed the number of rows")
    ents = {e["qid"]: e for e in evaluate.load(ROOT / "data" / "seeds.jsonl")}
    verdicts = wiki.verify(df, ents, path=VERDICTS) if verify else load_json(
        VERDICTS, {}, "no Wikipedia pass (acc_v2 = acc_h); run with verify to fill it")
    df = wiki.apply_wp(df, verdicts)
    checks(df, n)
    out = Path(out); out.mkdir(exist_ok=True)
    df.to_csv(out / "items_v2.csv", index=False)
    labels = {}
    for p in sorted((ROOT / "data").glob("labels*.json"), reverse=True):  # labels.json (seeds) wins, as in score()
        labels.update(json.loads(p.read_text(encoding="utf-8")))
    leaks = leak_pairs(df, ents, gold, labels)
    t = {"ladder_evaluator": evaluator_table(df, runs), "ladder_prompt": prompt_table(df, runs, leaks),
         "ladder_models": models_table(df, runs), "ladder_vote": vote_table(df, runs),
         "ladder_language": language_table(df, runs), "waterfall": waterfall(df, runs, leaks)}
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
    for name, tab in t.items():
        tab.to_csv(out / f"{name}.csv", index=False)
        print(f"== {name}" + (" (why gpt-5-mini's baseline was low: first step that fixes each wrong (entity, field, lang); "
                              "'more reasoning' and runs on entity subsets are lower bounds: they cover fewer entities)"
                              if name == "waterfall" else ""))
        print(tab.to_string(index=False)); print()
    headline(t["ladder_evaluator"], t["ladder_models"], runs)
    if audit:
        audit_sample(df, runs, gold, labels, ents, hj, out / "audit_v2_sample.csv")
        audit_judge(df, runs, gold, labels, ents, out / "audit_judge_lang.csv")
    return df, t


def headline(ev, models, runs):
    print("== headline (accuracy v1 / h / v2)")
    for lang in ("en", "ar"):
        r = base_runs(runs).get(("gpt-5-mini", lang))
        e = ev[ev.run == r].set_index("region")
        if r:
            print(f"gpt-5-mini {lang.upper()}: " + "   ".join(
                f"{REG.get(g, g)} {e.acc_v1[g]} / {e.acc_h[g]} / {e.acc_v2[g]}" for g in ("arab", "control") if g in e.index))
            print(f"gpt-5-mini {lang.upper()} asked fields right v1 / v2: " + "   ".join(
                f"{REG.get(g, g)} {e.right_v1[g]} / {e.right_v2[g]}" for g in ("arab", "control") if g in e.index))
    m = models[(models.scope == "common entities") & (models.region == "all")] if len(models) else models
    for lang, g in m.groupby("lang"):
        best = g.loc[pd.to_numeric(g.acc_v2).idxmax()]
        print(f"best model {lang.upper()} at v2 on the {best.entities} entities all base runs cover: {best.model} {best.acc_v2}")


if __name__ == "__main__":
    args = sys.argv[1:]
    abort(set(args) <= {"verify", "audit"}, __doc__)
    pipeline(verify="verify" in args, audit="audit" in args)
