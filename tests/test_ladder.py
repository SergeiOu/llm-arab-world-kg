"""Evaluator ladder: run names, base runs, leak rule, paired bootstrap, coverage, waterfall order, judge check, and the
whole pipeline on the four baseline files (offline)."""
import json
import numpy as np
import pandas as pd
import pytest
import evaluate, ladder, wiki
from conftest import BASELINE_RAW
from stats import boot_paired


class NoNetwork:
    def __init__(self, *a, **k):
        raise AssertionError("the ladder must run from the caches without API calls")


def test_parse_run():
    for m in ("gpt-5-mini", "gpt-5-nano"):
        for l in ("en", "ar"):
            assert ladder.parse_run(f"{m}_{l}") == {"lang": l, "name": "native", "effort": "default", "check": False}
    assert ladder.parse_run("openai_gpt-5-mini_ar_both") == {"lang": "ar", "name": "both", "effort": "default", "check": False}
    assert ladder.parse_run("anthropic_claude-haiku-5.5_en_eff-none") == {"lang": "en", "name": "native", "effort": "none",
                                                                          "check": False}
    assert ladder.parse_run("openai_gpt-5-mini_en_desc_eff-low") == {"lang": "en", "name": "desc", "effort": "low",
                                                                     "check": False}
    assert ladder.parse_run("openai_gpt-5-mini_en_provcheck") == {"lang": "en", "name": "native", "effort": "default",
                                                                  "check": True}
    for bad in ("gpt-5-mini_en_s5", "gpt-5-mini_ar_hop1", "gpt-5-mini_en_rag"):
        assert not ladder.parse_run(bad)


def runs_table(rows):
    return pd.DataFrame(rows, columns=["run", "model", "lang", "name", "effort", "check", "entities"])


def test_base_runs():
    runs = runs_table([("a_en", "a", "en", "native", "default", False, 100),
                       ("a_en_provcheck", "a", "en", "native", "default", True, 1090),  # check run: never the base
                       ("a_ar_eff-minimal", "a", "ar", "native", "minimal", False, 1000),
                       ("a_ar_eff-none", "a", "ar", "native", "none", False, 50),  # lower effort wins over entities
                       ("a_ar_both", "a", "ar", "both", "default", False, 1090),
                       ("b_en", "b", "en", "native", "default", False, 300),
                       ("x_b_en", "b", "en", "native", "default", False, 1090),  # tie on effort: most entities
                       ("c_en_desc", "c", "en", "desc", "default", False, 1090)])
    assert ladder.base_runs(runs) == {("a", "en"): "a_en", ("a", "ar"): "a_ar_eff-none", ("b", "en"): "x_b_en"}


def test_leaked():
    e = {"type": "person", "description_en": "Lebanese poet, born in Beirut (1923-2019)"}
    labels = {"Q3820": {"en": ["Beirut"], "ar": ["بيروت"]}, "Q90": {"en": ["Paris"], "ar": ["باريس"]},
              "Q5": {"en": ["Ur"], "ar": []}}
    assert ladder.leaked(e, "occupation", "entity", ["Q90"], labels)
    assert ladder.leaked(e, "country_of_citizenship", "entity", [], labels)
    assert ladder.leaked({"type": "city"}, "located_in_administrative_unit", "entity", [], labels)
    assert ladder.leaked({"type": "org"}, "industry", "entity", [], labels)
    assert ladder.leaked(e, "place_of_birth", "entity", ["Q3820"], labels)
    assert ladder.leaked(e, "date_of_birth", "year", [1923], labels)
    assert ladder.leaked(e, "date_of_death", "year", [2019], labels)
    assert not ladder.leaked(e, "date_of_birth", "year", [1924], labels)
    assert not ladder.leaked(e, "place_of_death", "entity", ["Q90"], labels)
    assert not ladder.leaked({"type": "person", "description_en": "born in Ur"}, "place_of_birth", "entity", ["Q5"], labels)
    ar = {"type": "person", "description_en": "شاعر لبناني ولد في بَيروت"}
    assert ladder.leaked(ar, "place_of_birth", "entity", ["Q3820"], labels)
    assert not ladder.leaked({"type": "org", "description_en": "Beirutian bank"}, "headquarters_location", "entity",
                             ["Q3820"], labels)


def test_boot_paired():
    rng = np.random.default_rng(1)
    a = pd.DataFrame({"c": rng.integers(0, 6, 80), "i": rng.integers(0, 6, 80)}, index=[f"Q{k}" for k in range(80)])
    assert boot_paired(a, a.copy()) == (0, 0, 0)
    better = a.assign(c=a.c + a.i, i=0)
    d, lo, hi = boot_paired(better, a)
    assert d > 0 and lo > 0 and hi >= d >= lo
    assert boot_paired(better, a, seed=3) == boot_paired(better, a, seed=3)


def item(run="r", qid="Q1", field="f", lang="en", region="arab", status="incorrect", status_h=None, status_v2=None, **kw):
    h = status_h or status
    return {"run": run, "qid": qid, "field": field, "lang": lang, "region": region, "model": run.split("_")[0],
            "kind": "entity", "n_gold": 1, "status": status, "status_h": h, "status_v2": status_v2 or h, **kw}


def test_coverage_not_inflated_by_wikipedia():
    df = pd.DataFrame([item(field="f1", status="correct", matched_gold="Q9", matched_gold_h="Q9", reason=""),
                       item(field="f2", status_v2="correct", matched_gold="", matched_gold_h="", reason="wikipedia"),
                       item(field="f3", status_h="correct", matched_gold="", matched_gold_h="Q7", reason="place_ancestor")])
    df["status_ext"] = df.status_v2
    runs = runs_table([("r", "r", "en", "native", "default", False, 1)])
    t = ladder.evaluator_table(df, runs).set_index("region").loc["all"]
    assert (t.acc_v1, t.acc_h, t.acc_v2) == (0.333, 0.667, 1.0)
    assert (t.cov_v1, t.cov_h) == (0.333, 0.667) and not any(c.startswith("cov_v2") for c in t.index)
    assert (t.flips_wikipedia, t.flips_place_ancestor) == (1, 1)


def test_waterfall_order():
    runs = runs_table([("m_en", "gpt-5-mini", "en", "native", "default", False, 3),
                       ("m_ar", "gpt-5-mini", "ar", "native", "default", False, 3),
                       ("m_ar_both", "gpt-5-mini", "ar", "both", "default", False, 3),
                       ("m_en_desc", "gpt-5-mini", "en", "desc", "default", False, 3),
                       ("m_en_eff-high", "gpt-5-mini", "en", "native", "high", False, 1),
                       ("big_en", "big", "en", "native", "none", False, 3)])
    df = pd.DataFrame([
        item("m_en", "Q1", "place_of_birth", status_h="correct"), item("big_en", "Q1", "place_of_birth", status="correct"),
        item("m_ar", "Q2", "place_of_birth", lang="ar"), item("m_ar_both", "Q2", "place_of_birth", lang="ar", status="correct"),
        item("m_en", "Q2", "occupation", status="abstain"), item("m_en_desc", "Q2", "occupation", status="correct"),
        item("m_en", "Q3", "date_of_birth"), item("m_en_eff-high", "Q1", "date_of_birth", status="correct"),
        item("m_en", "Q3", "inception", status="correct"), item("m_en", "Q3", "population", status="none", n_gold=0)])
    a = ladder.attribute(df, runs, leaks={("Q2", "occupation")}).set_index(["lang", "qid", "field"])
    assert a.bucket.to_dict() == {("en", "Q1", "place_of_birth"): "hierarchy",
                                  ("en", "Q2", "occupation"): "description (leaked field)",
                                  ("en", "Q3", "date_of_birth"): "none",  # the high-effort run does not cover Q3
                                  ("en", "Q3", "inception"): "already correct",
                                  ("ar", "Q2", "place_of_birth"): "english name"}
    assert a.baseline[("en", "Q2", "occupation")] == "abstain"
    w = ladder.waterfall(df, runs, {("Q2", "occupation")})
    tot = w[(w.lang == "en") & (w.bucket == "total")].iloc[0]
    assert (tot.pairs, tot.share_of_pairs, tot.share_of_wrong) == (3, 0.75, 1.0)


def test_prompt_table_by_region():
    runs = runs_table([("m_en", "gpt-5-mini", "en", "native", "default", False, 3),
                       ("m_en_desc", "gpt-5-mini", "en", "desc", "default", False, 2)])
    df = pd.DataFrame([item("m_en", "Q1", "place_of_birth"), item("m_en_desc", "Q1", "place_of_birth", status="correct"),
                       item("m_en", "Q2", "place_of_birth", region="control", status="correct"),
                       item("m_en_desc", "Q2", "place_of_birth", region="control", status="correct"),
                       item("m_en", "Q2", "occupation", region="control"),
                       item("m_en_desc", "Q2", "occupation", region="control", status="correct"),
                       item("m_en", "Q3", "place_of_birth", status="correct")])  # not covered by the desc run
    t = ladder.prompt_table(df, runs, leaks={("Q2", "occupation")}).set_index(["scope", "region"])
    assert list(t.columns) == ladder.PROMPT_COLS[:7] + ladder.PROMPT_COLS[9:] and len(t) == 6
    assert t.entities.to_dict() == {(s, r): n for s in ("all fields", "leak-safe fields")
                                    for r, n in (("arab", 1), ("control", 1), ("all", 2))}
    assert (t.acc_v1_base[("all fields", "arab")], t.acc_v1_run[("all fields", "arab")]) == (0.0, 1.0)
    assert (t.acc_v1_base[("all fields", "control")], t.acc_v1_base[("leak-safe fields", "control")]) == (0.5, 1.0)
    assert t.d_v2[("all fields", "all")] == 0.667


def test_field_outcome():
    df = pd.DataFrame([item(field="f1", status="correct"), item(field="f1"), item(field="f2", status="abstain"),
                       item(field="f3", status_v2="correct"), item(field="f4", status="none", n_gold=0),
                       item(field="f5", status="unverifiable", n_gold=0)])
    o = ladder.field_outcome(df, "status").droplevel("region")
    assert o.to_dict() == {("Q1", "f1"): "right", ("Q1", "f2"): "empty", ("Q1", "f3"): "wrong"}
    s = ladder.level_stats(df.assign(status_ext=df.status_v2, matched_gold="", matched_gold_h=""))
    assert (s["right_v1"], s["wrong_v1"], s["empty_v1"]) == (0.333, 0.333, 0.333)
    assert (s["right_v2"], s["wrong_v2"], s["empty_v2"]) == (0.667, 0.0, 0.333)
    for lv in ("v1", "v2"):
        assert abs(sum(s[f"{k}_{lv}"] for k in ("right", "wrong", "empty")) - 1) <= 0.002


def test_language_table():
    runs = runs_table([("m_en", "gpt-5-mini", "en", "native", "default", False, 3),
                       ("m_ar", "gpt-5-mini", "ar", "native", "default", False, 2),
                       ("m_ar_both", "gpt-5-mini", "ar", "both", "default", False, 2),
                       ("m_en_desc", "gpt-5-mini", "en", "desc", "default", False, 1)])  # no Arabic desc run: no row
    df = pd.DataFrame([item("m_en", "Q1", "f1", status="correct"), item("m_en", "Q1", "f2", status="correct"),
                       item("m_en", "Q2", "f1", region="control", status="correct"),
                       item("m_en", "Q3", "f1"),  # not covered by the Arabic runs
                       item("m_ar", "Q1", "f1", "ar", status="correct"), item("m_ar", "Q1", "f2", "ar", status="abstain"),
                       item("m_ar", "Q2", "f1", "ar", region="control"),
                       *[item("m_ar_both", q, f, "ar", r, status="correct")
                         for q, f, r in (("Q1", "f1", "arab"), ("Q1", "f2", "arab"), ("Q2", "f1", "control"))],
                       item("m_en_desc", "Q1", "f1", status="correct")])
    t = ladder.language_table(df, runs)
    assert list(t.columns) == ladder.LANG_COLS
    t = t.set_index(["run_ar", "region", "level"])
    assert set(t.run_en) == {"m_en"} and set(t.index.get_level_values(0)) == {"m_ar", "m_ar_both"} and len(t) == 12
    assert set(t.name[t.index.get_level_values(0) == "m_ar_both"]) == {"both"}
    n = t.loc[("m_ar", "all", "v1")]
    assert (n.entities, n.fields, n.right_en, n.right_ar, n.wrong_ar, n.empty_ar) == (2, 3, 1.0, 0.333, 0.333, 0.333)
    assert n.gap_right > 0 and (n.en_right_ar_right, n.en_right_ar_wrong, n.en_right_ar_empty) == (0.333, 0.333, 0.333)
    assert (n.both_fields, n.acc_both_en, n.acc_both_ar) == (2, 1.0, 0.5)
    b = t.loc[("m_ar_both", "all", "v1")]
    assert (b.right_ar, b.gap_right) == (1.0, 0)
    no_empty = ladder.language_table(df[~((df.qid == "Q1") & (df.field == "f2"))], runs).set_index(["run_ar", "region",
                                                                                                    "level"])
    m = no_empty.loc[("m_ar", "all", "v1")]
    assert (m.right_ar, m.acc_both_ar) == (0.5, 0.5)  # the empty answer lowers right_ar, not accuracy on answered fields


def test_empty_tables_keep_headers(tmp_path):
    df = pd.DataFrame(columns=[*item(), "status_ext", "matched_gold", "matched_gold_h", "reason"])
    runs = runs_table([])
    for f in (ladder.evaluator_table, ladder.models_table, ladder.vote_table, lambda d, r: ladder.prompt_table(d, r, set()),
              lambda d, r: ladder.waterfall(d, r, set()), ladder.language_table):
        f(df, runs).to_csv(tmp_path / "t.csv", index=False)
        assert len(pd.read_csv(tmp_path / "t.csv").columns) > 3


def test_check_judged(tmp_path):
    p = tmp_path / "judge.json"
    df = pd.DataFrame({"judge_key": ["a", None, "b"]})
    p.write_text(json.dumps({"a": 0}), encoding="utf-8")
    with pytest.raises(SystemExit):
        ladder.check_judged(df, p)
    p.write_text(json.dumps({"a": 0, "b": -1}), encoding="utf-8")
    ladder.check_judged(df, p)


@pytest.mark.parametrize("caches", ["repo", "absent"])
def test_pipeline_on_baseline(monkeypatch, tmp_path, caches):
    monkeypatch.setattr(evaluate, "AsyncOpenAI", NoNetwork)
    monkeypatch.setattr(wiki, "AsyncOpenAI", NoNetwork)
    if caches == "absent":
        monkeypatch.setattr(ladder, "HIER", tmp_path / "hier.json")
        monkeypatch.setattr(ladder, "VERDICTS", tmp_path / "wp_verdicts.json")
    out = tmp_path / "out"
    df, t = ladder.pipeline(BASELINE_RAW, audit=True, out=out)  # the abort checks raise SystemExit on failure
    ev = t["ladder_evaluator"].set_index(["run", "region"])
    assert [ev.acc_v1[(f"gpt-5-mini_{l}", r)] for l in ("en", "ar") for r in ("arab", "control")] == [0.668, 0.657, 0.632, 0.511]
    assert (ev.acc_h >= ev.acc_v1).all() and (ev.acc_v2 >= ev.acc_h).all() and (ev.cov_h >= ev.cov_v1).all()
    for name in ("items_v2", "ladder_evaluator", "ladder_prompt", "ladder_models", "ladder_vote", "ladder_language",
                 "waterfall", "audit_v2_sample", "audit_judge_lang"):
        assert (out / f"{name}.csv").exists()
    if caches == "absent":
        assert (df.status_v2 == df.status).all() and (df.status_h == df.status).all()
