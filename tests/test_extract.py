"""extract.py offline: call parameters, output file names, answer parsing with a fake client, the --max-cost stop."""
import asyncio, json
from argparse import Namespace
from types import SimpleNamespace
import pytest
from openai.types import CompletionUsage
import extract
from conftest import ROOT

ENT = json.loads(open(ROOT / "data" / "seeds.jsonl", encoding="utf-8").readline())


class FakeClient:
    def __init__(self, content, cost=None, finish="stop"):
        self.content, self.finish, self.calls, self.kw = content, finish, 0, None
        self.usage = CompletionUsage.model_validate(
            {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120,
             **({"cost": cost, "completion_tokens_details": {"reasoning_tokens": 7}} if cost is not None else {})})
        self.chat = SimpleNamespace(completions=self)

    async def create(self, **kw):
        self.calls += 1; self.kw = kw
        choice = SimpleNamespace(message=SimpleNamespace(content=self.content))
        if self.finish:
            choice.finish_reason = self.finish
        return SimpleNamespace(choices=[choice], usage=self.usage)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setattr(extract.requests, "get", lambda *a, **k: (_ for _ in ()).throw(AssertionError("network")))


def test_call_params():
    assert extract.call_params("gpt-5-mini") == {"reasoning_effort": "minimal"}
    assert extract.call_params("openai/gpt-5-mini", "low") == {"extra_body": {"reasoning": {"effort": "low"}}}
    assert extract.call_params("anthropic/claude-opus-4.8", None, ["reasoning", "response_format"]) == {}
    assert extract.call_params("anthropic/claude-sonnet-4.6", None, ["reasoning", "temperature"]) == {"temperature": 0}
    assert extract.call_params("some/unknown-model", None, None) == {"temperature": 0}
    assert extract.call_params("anthropic/claude-opus-4.8", "high", ["reasoning"]) == {"extra_body": {"reasoning": {"effort": "high"}}}
    assert extract.call_params("gpt-5-mini", max_tokens=0) == {"reasoning_effort": "minimal"}  # 0: not sent
    assert extract.call_params("gpt-5-mini", max_tokens=4000) == {"reasoning_effort": "minimal", "max_tokens": 4000}
    assert extract.call_params("anthropic/claude-opus-4.8", "low", ["reasoning"], 2000) == {
        "extra_body": {"reasoning": {"effort": "low"}}, "max_tokens": 2000}


def test_supported_params_only_on_openrouter():
    assert extract.supported_params("anthropic/claude-opus-4.8") is None  # no OPENAI_BASE_URL: no catalog request


def test_out_path():
    def name(**kw):
        a = {"model": "openai/gpt-5-mini", "lang": "ar", "samples": 1, "name": "native", "effort": None, "tag": "", **kw}
        return extract.out_path(Namespace(**a)).name
    assert name() == "openai_gpt-5-mini_ar.jsonl"
    assert name(name="both") == "openai_gpt-5-mini_ar_both.jsonl"
    assert name(name="desc", effort="low") == "openai_gpt-5-mini_ar_desc_eff-low.jsonl"
    assert name(effort="none") == "openai_gpt-5-mini_ar_eff-none.jsonl"
    assert name(samples=5, name="both", tag="_rag") == "openai_gpt-5-mini_ar_s5_both_rag.jsonl"
    assert name(tag="_hop1") == "openai_gpt-5-mini_ar_hop1.jsonl"


def ask(client, **kw):
    return asyncio.run(extract.ask(client, "gpt-5-mini", ENT, "en", 0, **kw))


def test_ask_valid_and_fenced_json():
    for txt in ('{"date_of_birth": 1923}', 'Here:\n```json\n{"date_of_birth": 1923}\n```'):
        c = FakeClient(txt)
        r = ask(c)
        assert r["answer"] == {"date_of_birth": 1923} and r["raw"] == txt and c.calls == 1
        assert r["usage"] == {"in": 100, "out": 20, "cost": None, "reasoning": None}
        assert r["name"] == "native" and r["effort"] is None and c.kw["reasoning_effort"] == "minimal"
        assert r["finish"] == "stop" and "max_tokens" not in c.kw


def test_ask_empty_content_is_not_retried():
    for txt in (None, ""):
        c = FakeClient(txt, finish="length")
        r = ask(c, name="desc", effort="low", max_tokens=500)
        assert c.calls == 1 and r["answer"] is None and r["raw"] == "" and r["finish"] == "length"
        assert r["name"] == "desc" and r["effort"] == "low" and "reasoning_effort" not in c.kw
        assert c.kw["max_tokens"] == 500


def test_ask_missing_finish_reason():
    assert ask(FakeClient("{}", finish=None))["finish"] is None


def test_ask_records_cost():
    r = ask(FakeClient("{}", cost=0.0012))
    assert r["usage"]["cost"] == 0.0012 and r["usage"]["reasoning"] == 7


def test_max_cost_stops_new_calls(tmp_path, monkeypatch, capsys):
    seeds = tmp_path / "seeds.jsonl"
    seeds.write_text("".join(l for l, _ in zip(open(ROOT / "data" / "seeds.jsonl", encoding="utf-8"), range(5))), encoding="utf-8")
    fake = FakeClient("{}", cost=0.4, finish="length")
    monkeypatch.setattr(extract, "ROOT", tmp_path)
    monkeypatch.setattr(extract, "AsyncOpenAI", lambda: fake)
    args = Namespace(model="gpt-5-mini", lang="en", input=str(seeds), limit=0, samples=1, concurrency=1,
                     only_region="", tag="", name="native", effort=None, max_cost=1.0, max_tokens=300)
    asyncio.run(extract.run(args))
    assert fake.calls == 3 and fake.kw["max_tokens"] == 300  # 0.4, 0.8, 1.2 -> cap reached, the other 2 are not launched
    recs = [json.loads(l) for l in open(tmp_path / "data" / "raw" / "gpt-5-mini_en.jsonl", encoding="utf-8")]
    assert len(recs) == 3 and all(r["finish"] == "length" for r in recs)
    out = capsys.readouterr().out
    assert "2 calls skipped" in out and "3 cut off at max tokens" in out
