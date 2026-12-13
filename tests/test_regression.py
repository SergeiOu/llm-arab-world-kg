"""The baseline numbers of the progress report must be reproduced exactly, offline, by the current code."""
import pandas as pd
import evaluate
from conftest import ROOT, BASELINE_RAW

BY = ["model", "lang", "region"]


class NoNetwork:
    def __init__(self, *a, **k):
        raise AssertionError("the baseline must be scored from data/judge_cache.json without API calls")


def test_baseline_summary_is_reproduced(monkeypatch):
    monkeypatch.setattr(evaluate, "AsyncOpenAI", NoNetwork)
    df, gold = evaluate.score(BASELINE_RAW)
    got = evaluate.summarize(df, gold, BY).set_index(BY)
    ref = pd.read_csv(ROOT / "results" / "summary_region.csv").set_index(BY)
    assert len(got) == len(ref) == 8
    for col in ("entities", "answered", "accuracy", "coverage", "abstain_rate", "unverifiable"):
        assert (got[col] == ref[col].reindex(got.index)).all(), (col, got[col], ref[col])
    # the four numbers printed in the progress report (gpt-5-mini: EN Arab, EN USA, AR Arab, AR USA)
    acc = got.accuracy
    assert [acc[("gpt-5-mini", l, r)] for l in ("en", "ar") for r in ("arab", "control")] == [0.668, 0.657, 0.632, 0.511]
