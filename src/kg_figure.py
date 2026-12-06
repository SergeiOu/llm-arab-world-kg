"""Draw a small example of the extracted knowledge graph (Omar M. Yaghi, English prompt, gpt-5-mini) with each edge
coloured by its verification status, plus the hop-1 entity Amman. Values are read from results/kg_triples.csv.
Usage: python src/kg_figure.py [font_scale] [out.png]"""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).parent.parent
COL = {"correct": "#1a9850", "incorrect": "#d73027", "unverifiable": "#878787"}
SHORT = {"University of Illinois at Urbana–Champaign (Ph.D.)": "Univ. of Illinois\nUrbana-Champaign",
         "University of Jordan (B.S.)": "University of\nJordan", "University of Illinois at Chicago (M.S.)": "Univ. of Illinois\nChicago",
         "Professor of Chemistry, University of California, Berkeley": "Professor of Chemistry,\nUC Berkeley",
         "Amman, Jordan": "Amman", "Amman Governorate": "Amman\nGovernorate"}


def main(scale=1.0, out=ROOT / "figures" / "kg_example.png"):
    kg = pd.read_csv(ROOT / "results" / "kg_triples.csv", low_memory=False)
    en = kg[kg.lang == "en"]
    def get(subj, rel, obj):
        r = en[(en.subject == subj) & (en.relation == rel) & (en.object.astype(str) == obj)].iloc[0]
        k = "" if pd.isna(r.consistency) else f" ({int(round(r.consistency * 5))}/5)"
        return r.status, k
    seed = "Omar M. Yaghi"
    edges = [  # (relation label, object, x, y)
        ("country_of_citizenship", "Jordan", -2.6, 1.7), ("country_of_citizenship", "United States", 0.1, 2.4),
        ("date_of_birth", "1965", 1.6, 2.0), ("occupation", "Chemist", 2.9, 0.9),
        ("educated_at", "University of Illinois at Urbana–Champaign (Ph.D.)", 2.7, -0.9),
        ("educated_at", "University of Jordan (B.S.)", 1.5, -1.9), ("educated_at", "University of Illinois at Chicago (M.S.)", -0.4, -2.3),
        ("position_held", "Professor of Chemistry, University of California, Berkeley", -2.7, -1.5),
        ("place_of_birth", "Amman, Jordan", -3.2, 0.0)]
    fs = 9 * scale
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.set_xlim(-6.6, 4.0); ax.set_ylim(-2.9, 2.9); ax.axis("off")
    def node(x, y, text, fc, bold=False):
        ax.text(x, y, text, ha="center", va="center", fontsize=fs * (1.1 if bold else 1), fontweight="bold" if bold else "normal",
                bbox=dict(boxstyle="round,pad=0.35", fc=fc, ec="#555555", lw=0.8), zorder=3)
    def edge(x0, y0, x1, y1, rel, status, k):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=COL[status], lw=2.0 * scale ** 0.5,
                    linestyle="--" if status == "unverifiable" else "-", shrinkA=14, shrinkB=16), zorder=1)
        ax.text(x0 + 0.55 * (x1 - x0), y0 + 0.55 * (y1 - y0), rel.replace("_", " ") + k, fontsize=fs * 0.78, color=COL[status], ha="center",
                va="center", bbox=dict(fc="white", ec="none", pad=0.6), zorder=2)
    node(0, 0, seed, "#c6dbef", bold=True)
    for rel, obj, x, y in edges:
        status, k = get(seed, rel, obj)
        node(x, y, SHORT.get(obj, obj), "#f7f7f7")
        edge(0, 0, x, y, rel, status, k)
    # hop-1 entity: Amman, with its own triples
    ax_ = -3.2
    for rel, obj, x, y, lab in [("country", "Jordan", -2.6, 1.7, None), ("located_in_administrative_unit", "Amman Governorate", -5.4, 1.3, None),
                                ("population", "4000000", -5.6, -0.6, "4,000,000"), ("inception", "1100", -5.0, -2.2, None)]:
        status = en[(en.subject == "Amman") & (en.relation == rel) & (en.object.astype(str) == obj)].iloc[0].status
        if obj != "Jordan":
            node(x, y, lab or SHORT.get(obj, obj), "#f7f7f7")
        edge(ax_, 0, x, y, rel if rel != "located_in_administrative_unit" else "admin. unit", status, "")
    node(ax_, 0, "Amman\n(hop 1)", "#fdd0a2", bold=True)
    handles = [plt.Line2D([], [], color=c, lw=2.5, linestyle="--" if s == "unverifiable" else "-") for s, c in COL.items()]
    ax.legend(handles, ["correct", "incorrect", "not in Wikidata"], loc="lower right", fontsize=fs * 0.85, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 1.0, Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "figures" / "kg_example.png")
