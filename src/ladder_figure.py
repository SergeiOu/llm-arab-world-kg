"""English vs Arabic prompt figure for the report. Reads results/ladder_language.csv (region all, level v2, no check)
and writes figures/language_gap.png plus the same PNG into the report template's figures folder."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).parent.parent
OUT = [ROOT / "figures", ROOT / "report/template/CMPS364-Report-Template/figures"]
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
EFF = ["default", "none", "minimal", "low", "medium", "high"]
EN, AR, INK = "#257de0", "#f47230", "#191919"
SEG = [("right", "#00b894", "white"), ("wrong", "#ec4647", "white"), ("empty", "#d9d9d9", INK)]

d = pd.read_csv(ROOT / "results/ladder_language.csv")
d = d[(d.region == "all") & (d.level == "v2") & ~d.check.astype(bool)]
d = d.assign(rank=d.effort.map(EFF.index))

base = d[d.name == "native"].sort_values("rank").groupby("model").head(1).sort_values("right_en")
assert len(base) == 11, f"expected 11 base rows, got {len(base)}"

ROWS = [("name only · EN", "native", "default", "en"), ("name only · AR", "native", "default", "ar"), None,
        ("+ English name · AR", "both", "default", "ar"), None,
        ("+ description · EN", "desc", "default", "en"), ("+ description · AR", "desc", "default", "ar"), None,
        ("reasoning low · EN", "native", "low", "en"), ("reasoning low · AR", "native", "low", "ar"), None,
        ("low + description · EN (300)", "desc", "low", "en"), ("low + description · AR (300)", "desc", "low", "ar")]
g = d[d.model == "gpt-5-mini"].set_index(["name", "effort"])
bars, y = [], 0.0
for r in ROWS:
    if r is None:
        y += 0.45; continue
    label, name, eff, lang = r
    assert (name, eff) in g.index, f"missing gpt-5-mini {name}/{eff}"
    bars.append((y, label, *(g.loc[(name, eff), f"{k}_{lang}"] for k, _, _ in SEG))); y += 1
assert len(bars) == 9

fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.4), gridspec_kw={"width_ratios": [1, 1.05]}, facecolor="white")
for i, r in enumerate(base.itertuples()):
    lo, hi = sorted([r.right_ar, r.right_en])
    a.plot([lo, hi], [i, i], color="#c8c8c8", lw=2, zorder=1)
    for v, c in [(r.right_en, EN), (r.right_ar, AR)]:
        a.plot(v, i, "o", ms=7, color=c, mec="white", mew=1.5, zorder=2)
    a.text(lo - 0.018, i, f"{lo:.2f}", ha="right", va="center", fontsize=8, color=INK)
    a.text(hi + 0.018, i, f"{hi:.2f}", ha="left", va="center", fontsize=8, color=INK)
a.set_yticks(range(len(base)), [m + (" (300)" if n == 300 else "") for m, n in zip(base.model, base.entities)], fontsize=9)
a.set_xlim(0.2, 1.0); a.set_ylim(-0.6, len(base) - 0.4); a.tick_params(axis="y", length=0, pad=22); a.tick_params(axis="x", labelsize=9)
a.grid(axis="x", color="#e6e6e6"); a.set_axisbelow(True); a.spines["left"].set_visible(False)
a.set_xlabel("share of asked fields answered right", fontsize=10)
a.set_title("(a) Asked fields answered right, name-only prompt", fontsize=10.5)
a.legend([Line2D([], [], ls="", marker="o", ms=7, color=c, mec="white", mew=1.5) for c in (EN, AR)],
         ["English prompt", "Arabic prompt"], loc="upper left", fontsize=8.5, frameon=False)

ys = [r[0] for r in bars]
left = [0.0] * len(bars)
for j, (k, c, tc) in enumerate(SEG):
    w = [r[2 + j] for r in bars]
    b.barh(ys, w, left=left, height=0.62, color=c, edgecolor="white", lw=1.5, label="empty (no answer)" if k == "empty" else k)
    for yy, x0, v in zip(ys, left, w):
        if k == "right" or v > 0.07:
            b.text(x0 + 0.015, yy, f"{v:.2f}", ha="left", va="center", fontsize=8, color=tc, fontweight="bold" if k == "right" else None)
    left = [x0 + v for x0, v in zip(left, w)]
b.set_yticks(ys, [r[1] for r in bars], fontsize=9); b.invert_yaxis(); b.tick_params(axis="y", length=0)
b.set_xlim(0, 1); b.tick_params(axis="x", labelsize=9); b.spines["left"].set_visible(False)
b.set_xlabel("share of asked fields", fontsize=10)
b.set_title("(b) gpt-5-mini: right / wrong / empty", fontsize=10.5, pad=22)
b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=8.5, handlelength=1.2)

fig.tight_layout()
for o in OUT:
    o.mkdir(parents=True, exist_ok=True); fig.savefig(o / "language_gap.png", dpi=200, facecolor="white")
print(base[["model", "right_en", "right_ar"]].iloc[::-1].to_string(index=False))
print("\n".join(f"{l}: {r:.3f} {w:.3f} {e:.3f}" for _, l, r, w, e in bars))
