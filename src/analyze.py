"""Step 6: tables and figures for the report. Run after evaluate.py has written results/items.csv."""
import json, sys
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
from evaluate import summarize
from matching import as_list, string_match, to_int, to_coord, km

ROOT = Path(__file__).parent.parent
RES, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
REG = {"arab": "Arab world", "control": "USA"}
BINS = ["low", "mid", "high"]


def tables(df):
    out = {}
    for name, by in {"overall": ["model", "lang"], "region": ["model", "lang", "region"],
                     "region_bin": ["model", "lang", "region", "bin"], "region_type": ["model", "lang", "region", "type"],
                     "subregion": ["model", "lang", "subregion"], "field": ["model", "lang", "region", "type", "field"]}.items():
        t = summarize(df, None, by)
        t.to_csv(RES / f"summary_{name}.csv", index=False)
        out[name] = t
    return out


def fig_popularity(t):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, metric in zip(axes, ["accuracy", "coverage"]):
        for (model, lang, region), d in t.groupby(["model", "lang", "region"]):
            if model != "gpt-5-mini":
                continue
            d = d.set_index("bin").reindex(BINS)
            ax.plot(BINS, d[metric], marker="o", linestyle="-" if region == "arab" else "--",
                    label=f"{REG[region]}, {'English' if lang == 'en' else 'Arabic'} prompt")
        ax.set_title(metric.capitalize()); ax.set_xlabel("Popularity (Wikipedia sitelinks)"); ax.set_ylim(0, 1)
    axes[0].legend(fontsize=9, frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "popularity.png", dpi=200); plt.close(fig)


def fig_bars(t, key, fname, title, order=None):
    d = t[t.model == "gpt-5-mini"].copy()
    piv = d.pivot_table(index=key, columns="lang", values="accuracy")
    if order:
        piv = piv.reindex([o for o in order if o in piv.index])
    ax = piv.rename(columns={"en": "English prompt", "ar": "Arabic prompt"}).plot.bar(figsize=(7, 3.6), rot=0)
    ax.set_ylabel("Accuracy"); ax.set_ylim(0, 1); ax.set_title(title); ax.set_xlabel("")
    plt.tight_layout(); plt.savefig(FIG / fname, dpi=200); plt.close()


def agree(kind, a, b):
    if kind == "year":
        return to_int(a) is not None and to_int(a) == to_int(b)
    if kind == "quantity":
        x, y = to_int(a), to_int(b)
        return bool(x and y and abs(x - y) / max(x, y) <= 0.2)
    if kind == "coord":
        x, y = to_coord(a), to_coord(b)
        return bool(x and y and km(x, y) <= 25)
    return string_match(str(a), [str(b)])


def consistency(df):
    """Self-consistency: for each answer of gpt-5-mini (English), the share of 5 extra samples that agree with it."""
    p = ROOT / "data" / "raw" / "gpt-5-mini_en_s5.jsonl"
    if not p.exists():
        return None
    samples = {}
    for r in map(json.loads, open(p, encoding="utf-8")):
        if isinstance(r["answer"], dict):
            samples.setdefault(r["qid"], []).append(r["answer"])
    d = df[(df.model == "gpt-5-mini") & (df.lang == "en") & df.status.isin(["correct", "incorrect"])].copy()

    def conf(row):
        ss = samples.get(row.qid, [])
        if not ss:
            return None
        hits = 0
        for s in ss:
            v = s.get(row.field)
            items = [v] if row.kind == "coord" else as_list(v)
            hits += any(agree(row.kind, row.answer, it) for it in items)
        return hits / len(ss)

    d["consistency"] = d.apply(conf, axis=1)
    d = d.dropna(subset=["consistency"])
    d["bucket"] = (d.consistency * 5).round().astype(int).astype(str) + "/5"
    cal = d.groupby("bucket", observed=True).apply(lambda g: pd.Series({"n": len(g), "accuracy": (g.status == "correct").mean()}))
    cal.to_csv(RES / "consistency_calibration.csv")
    ax = cal.accuracy.plot.bar(figsize=(5, 3.4), rot=0, color="#4a7ab7")
    for i, (n, a) in enumerate(zip(cal.n, cal.accuracy)):
        ax.text(i, a + 0.02, f"n={int(n)}", ha="center", fontsize=8)
    ax.set_xlabel("Resamples (out of 5) that repeat the answer"); ax.set_ylabel("Accuracy"); ax.set_ylim(0, 1.05)
    plt.tight_layout(); plt.savefig(FIG / "consistency.png", dpi=200); plt.close()
    d.to_csv(RES / "items_with_consistency.csv", index=False)
    return cal


if __name__ == "__main__":
    df = pd.read_csv(RES / "items.csv")
    t = tables(df)
    fig_popularity(t["region_bin"])
    fig_bars(t["region"].assign(region=t["region"].region.map(REG)), "region", "region_lang.png", "Accuracy by region and prompt language (gpt-5-mini)")
    sub = t["subregion"]
    fig_bars(sub, "subregion", "subregion.png", "Accuracy by sub-region (gpt-5-mini)",
             ["Levant+Iraq", "Gulf+Yemen", "Egypt+Sudan", "Maghreb", "USA"])
    cal = consistency(df)
    pd.set_option("display.width", 220)
    for k in ["overall", "region", "region_bin", "region_type", "subregion"]:
        print(f"== {k}"); print(t[k].to_string(index=False))
    if cal is not None:
        print("== consistency"); print(cal)
