"""Wikipedia verifier: quote check, claim selection, verifier loop with a fake client, status update, calibration claims."""
import asyncio, json, random, re
from types import SimpleNamespace as NS
import pandas as pd
import wiki

EN = "Chucrallah Boutros Harb (May 5, 1923 – December 31, 2019) was a Lebanese Hierarch of the Maronite Church."
AR = "كاظم وعل لاعب كرة قدم عراقي، وُلِدَ في بَغْدَاد."


def test_quote_ok():
    assert wiki.quote_ok("was a Lebanese Hierarch", EN)
    assert wiki.quote_ok('"WAS a   lebanese\nhierarch"', EN)
    assert wiki.quote_ok("Chucrallah Boutros Harb ... Lebanese Hierarch", EN)
    assert wiki.quote_ok("Chucrallah Boutros Harb … Maronite Church", EN)
    assert not wiki.quote_ok("was a Syrian bishop", EN)
    assert not wiki.quote_ok("", EN) and not wiki.quote_ok(None, EN)
    assert wiki.quote_ok("لاعب كرة قدم عراقي، ولد في بغداد", AR)
    assert wiki.quote_ok("وُلِدَ في بَغْدَاد", "ولد في بغداد")


def row(qid="Q1", field="place_of_birth", answer="Beirut", status="incorrect", kind="entity", model="m1", **kw):
    return {"qid": qid, "type": "person", "region": "arab", "model": model, "lang": "en", "field": field,
            "kind": kind, "answer": answer, "status": status, **kw}


def test_pending_claims():
    df = pd.DataFrame([row(), row(model="m2", answer="beirut"), row(field="coordinates", kind="coord", answer="[1, 2]"),
                       row(field="occupation", status="correct", answer="Bishop"),
                       row(field="occupation", status="abstain", answer=None), row(field="educated_at", status="none", answer=None),
                       row(field="date_of_birth", kind="year", status="unverifiable", answer="1923"),
                       row(field="population", kind="quantity", answer="  ")])
    c = wiki.pending_claims(df)
    assert c == {"Q1|place_of_birth|beirut": ("Q1", "place_of_birth", "Beirut"),
                 "Q1|date_of_birth|1923": ("Q1", "date_of_birth", "1923")}
    df["status_h"] = ["correct"] + ["incorrect"] * 7  # the hand-corrected status wins
    assert set(wiki.pending_claims(df)) == {"Q1|place_of_birth|beirut", "Q1|occupation|bishop", "Q1|date_of_birth|1923"}


class FakeClient:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []
        self.chat = NS(completions=NS(create=self.create))

    async def create(self, **kw):
        self.calls.append(kw)
        if self.replies:
            txt = self.replies.pop(0)
        else:  # no scripted reply: answer "n" for every claim in the request
            n = len(re.findall(r"^\d+\. ", kw["messages"][0]["content"].split("=== Claims")[-1], re.M))
            txt = json.dumps({"verdicts": [{"id": i, "v": "n"} for i in range(1, n + 1)]})
        return NS(choices=[NS(message=NS(content=txt))],
                  usage=NS(prompt_tokens=100, completion_tokens=10, cost=0.001,
                           completion_tokens_details=NS(reasoning_tokens=7)))


def setup(monkeypatch, replies, articles=None):
    fake = FakeClient(replies)
    monkeypatch.setattr(wiki, "AsyncOpenAI", lambda: fake)
    arts = {"Q1": {"en": EN, "ar": AR, "rev": {}}} if articles is None else articles
    monkeypatch.setattr(wiki, "article", lambda q: arts.get(q, {"en": "", "ar": "", "rev": {}}))
    return fake


DF = pd.DataFrame([row(field="date_of_birth", kind="year", answer="1923"), row(field="occupation", answer="Bishop"),
                   row(field="country_of_citizenship", answer="Syria")])
ENTS = {"Q1": {"qid": "Q1", "label_en": "Chucrallah Harb", "label_ar": "شكرالله حرب"}}


def test_verify(monkeypatch, tmp_path):
    p = tmp_path / "v.json"
    reply = json.dumps({"verdicts": [{"id": 1, "v": "s", "q": "May 5, 1923"}, {"id": 2, "v": "s", "q": "he was a bishop"},
                                     {"id": 3, "v": "c"}]})
    fake = setup(monkeypatch, [reply])
    v = wiki.verify(DF, ENTS, model="test-model", path=p)
    assert v["Q1|date_of_birth|1923"] == {"v": "s", "q": "May 5, 1923", "model": "test-model", "downgraded": False}
    assert v["Q1|occupation|bishop"]["v"] == "n" and v["Q1|occupation|bishop"]["downgraded"]
    assert v["Q1|country_of_citizenship|syria"]["v"] == "c"
    assert json.loads(p.read_text(encoding="utf-8")) == v
    kw = fake.calls[0]
    assert len(fake.calls) == 1 and "temperature" not in kw and "reasoning_effort" not in kw
    assert kw["max_tokens"] == 4000
    msg = kw["messages"][0]["content"]
    assert "Chucrallah Harb" in msg and EN in msg and AR in msg and "2. occupation: Bishop" in msg
    assert wiki.verify(DF, ENTS, model="test-model", path=p) == v and len(fake.calls) == 1  # all cached: no call


def test_verify_bad_output(monkeypatch, tmp_path):
    p = tmp_path / "v.json"
    fake = setup(monkeypatch, ["not json", json.dumps({"verdicts": [{"id": 9, "v": "s"}, {"id": 1, "v": "x"},
                                                                    {"id": "2", "v": "n"}, {"v": "c"}]})])
    assert wiki.verify(DF, ENTS, path=p) == {}
    assert wiki.verify(DF, ENTS, path=p) == {"Q1|occupation|bishop": {"v": "n", "q": "", "downgraded": False,
                                                                      "model": wiki.os.environ.get("VERIFIER_MODEL", "anthropic/claude-haiku-5.5")}}
    assert len(fake.calls) == 2 and len(fake.calls[1]["messages"][0]["content"]) > 0


def test_verify_chunks_claims(monkeypatch, tmp_path):
    p = tmp_path / "v.json"
    df = pd.DataFrame([row(field="occupation", answer=f"Job {i}") for i in range(85)])
    fake = setup(monkeypatch, [])
    cache, st = asyncio.run(wiki._run(wiki.pending_claims(df), ENTS, "m", p))
    assert len(fake.calls) == st["planned"] == st["calls"] == 3 and len(cache) == 85
    assert st["tok_reasoning"] == 21 and abs(st["cost"] - 0.003) < 1e-9
    assert sorted(len(re.findall(r"^\d+\. occupation", c["messages"][0]["content"], re.M)) for c in fake.calls) == [5, 40, 40]
    assert all(EN in c["messages"][0]["content"] for c in fake.calls)
    assert wiki.verify(df, ENTS, model="m", path=p) == cache and len(fake.calls) == 3  # second run: 0 calls


def test_verify_skips_entity_without_article(monkeypatch, tmp_path):
    fake = setup(monkeypatch, [], articles={})
    assert wiki.verify(DF, ENTS, path=tmp_path / "v.json") == {} and fake.calls == []


def test_apply_wp():
    df = pd.DataFrame([row(answer="Beirut"), row(answer="Tyre"), row(answer="Sidon"),
                       row(field="occupation", status="unverifiable", answer="Poet"),
                       row(field="occupation", status="unverifiable", answer="Painter"),
                       row(field="country_of_citizenship", status="correct", answer="Lebanon"),
                       row(field="date_of_death", kind="year", status="abstain", answer=None),
                       row(field="educated_at", status="none", answer=None)])
    v = {"Q1|place_of_birth|beirut": {"v": "s", "q": "born in Beirut"}, "Q1|place_of_birth|tyre": {"v": "c", "q": ""},
         "Q1|place_of_birth|sidon": {"v": "n", "q": ""}, "Q1|occupation|poet": {"v": "s", "q": "a poet"},
         "Q1|occupation|painter": {"v": "c", "q": ""}, "Q1|country_of_citizenship|lebanon": {"v": "c", "q": ""}}
    out = wiki.apply_wp(df, v)
    assert list(out.status) == list(df.status) and len(out) == len(df)
    assert list(out.status_v2) == ["correct", "incorrect", "incorrect", "unverifiable", "unverifiable", "correct",
                                   "abstain", "none"]
    assert list(out.status_ext) == ["correct", "incorrect", "incorrect", "correct", "incorrect", "correct", "abstain", "none"]
    assert list(out.reason) == ["wikipedia", "", "", "wikipedia_new", "wikipedia_contra", "", "", ""]
    assert out.wp_quote[0] == "born in Beirut" and out.wp_quote[5] == ""


def test_calibration_negative_matching_gold_is_excluded():
    items = pd.DataFrame([row(qid="Q1", answer="Beirut", status="correct"), row(qid="Q2", answer="بيروت", status="correct"),
                          row(qid="Q1", field="date_of_birth", kind="year", answer="1923", status="correct"),
                          row(qid="Q2", field="date_of_birth", kind="year", answer="1950", status="correct")])
    gold = {"Q1": {"place_of_birth": ["Q3820"], "date_of_birth": [1923]}}
    labels = {"Q3820": {"en": ["Beirut"], "ar": ["بيروت"], "parents": []}}
    rows = wiki.make_claims([{"qid": "Q1", "type": "person", "label_en": "X"}], items, gold, labels, random.Random(0))
    assert [(r["field"], r["claim"], r["expected"]) for r in rows] == [
        ("place_of_birth", "Beirut", "s"), ("date_of_birth", "1923", "s"), ("date_of_birth", "1950", "n|c")]
