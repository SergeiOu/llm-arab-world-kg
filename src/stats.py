"""Bootstrap confidence intervals (resampling entities) for the main gaps, and accuracy on non-trivial relations
(excluding country/citizenship, which the majority baseline already gets right half of the time)."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
rng = np.random.default_rng(0)
TRIVIAL = {"country", "country_of_citizenship"}


def per_entity(d):
    """Per entity: #correct, #incorrect, #abstain, #checkable (for rate computations under resampling)."""
    g = d.groupby("qid").status
    return pd.DataFrame({"c": g.apply(lambda s: (s == "correct").sum()), "i": g.apply(lambda s: (s == "incorrect").sum()),
                         "a": g.apply(lambda s: (s == "abstain").sum()),
                         "n": g.apply(lambda s: s.isin(["correct", "incorrect", "abstain"]).sum())})


def metric(e, name):
    if name == "accuracy":
        return e.c.sum() / max(e.c.sum() + e.i.sum(), 1)
    return e.a.sum() / max(e.n.sum(), 1)


def boot_diff(a, b, name, B=2000):
    """Difference metric(a) - metric(b) with a 95% bootstrap CI over entities."""
    diffs = []
    av, bv = a.values, b.values
    for _ in range(B):
        sa = pd.DataFrame(av[rng.integers(0, len(av), len(av))], columns=a.columns)
        sb = pd.DataFrame(bv[rng.integers(0, len(bv), len(bv))], columns=b.columns)
        diffs.append(metric(sa, name) - metric(sb, name))
    return metric(a, name) - metric(b, name), np.percentile(diffs, 2.5), np.percentile(diffs, 97.5)


def boot_paired(a, b, B=1000, seed=0):
    """Paired accuracy(a) - accuracy(b) with a 95% CI: a and b are per-entity tables (columns c, i) on the same
    entity index; every replicate resamples entities once and applies the same draw to both."""
    assert a.index.equals(b.index)
    A, Bt = a[["c", "i"]].to_numpy(float), b[["c", "i"]].to_numpy(float)
    if not len(A):
        return np.nan, np.nan, np.nan
    acc = lambda s: s[..., 0] / np.maximum(s[..., 0] + s[..., 1], 1)
    idx = np.random.default_rng(seed).integers(0, len(A), (B, len(A)))
    d = acc(A[idx].sum(1)) - acc(Bt[idx].sum(1))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(acc(A.sum(0)) - acc(Bt.sum(0))), float(lo), float(hi)


def main():
    df = pd.read_csv(ROOT / "results" / "items.csv")
    df = df[df.model == "gpt-5-mini"]
    rows = []
    for lang in ["en", "ar"]:
        for b in ["low", "mid", "high", "all"]:
            d = df[(df.lang == lang) & ((df.bin == b) | (b == "all"))]
            A, U = per_entity(d[d.region == "arab"]), per_entity(d[d.region == "control"])
            for m in ["accuracy", "abstain"]:
                est, lo, hi = boot_diff(A, U, m)
                rows.append({"comparison": "Arab - USA", "lang": lang, "bin": b, "metric": m,
                             "diff": round(est, 3), "ci_low": round(lo, 3), "ci_high": round(hi, 3)})
    for region in ["arab", "control"]:
        d = df[df.region == region]
        E, Ar = per_entity(d[d.lang == "en"]), per_entity(d[d.lang == "ar"])
        for m in ["accuracy", "abstain"]:
            est, lo, hi = boot_diff(E, Ar, m)
            rows.append({"comparison": "English - Arabic", "lang": "", "bin": region, "metric": m,
                         "diff": round(est, 3), "ci_low": round(lo, 3), "ci_high": round(hi, 3)})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "bootstrap.csv", index=False)
    print(out.to_string(index=False))
    nt = df[~df.field.isin(TRIVIAL) & df.status.isin(["correct", "incorrect"])]
    t = nt.groupby(["lang", "region"]).status.apply(lambda s: round((s == "correct").mean(), 3))
    print("\naccuracy on non-trivial relations (gpt-5-mini):\n", t)


if __name__ == "__main__":
    main()
