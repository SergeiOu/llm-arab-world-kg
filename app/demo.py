"""Live demo: type an entity, see what the LLM says about it next to what Wikidata says.
Run: streamlit run app/demo.py   (needs OPENAI_API_KEY in the environment)"""
import json, sys
from pathlib import Path
import streamlit as st
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from openai import OpenAI
from config import RELATIONS
from prompts import build_prompt
from wd import search, get_entities
from gold import values
from matching import as_list, string_match, to_int, to_coord, km

st.set_page_config(page_title="What do LLMs know about the Arab world?", layout="wide")
import pandas as pd

ROOT = Path(__file__).parent.parent
COLORS = {"correct": "#38a169", "match": "#38a169", "incorrect": "#e53e3e", "mismatch": "#e53e3e"}


def draw(center, rows, key_ans, key_res):
    try:
        from pyvis.network import Network
    except ImportError:
        return
    net = Network(height="420px", width="100%", directed=True)
    net.add_node(center, color="#2b6cb0")
    for r in rows:
        if r[key_ans] not in ("null", "", None):
            node = str(r[key_ans])[:40]
            net.add_node(node, color=COLORS.get(r[key_res], "#a0aec0"))
            net.add_edge(center, node, title=r["relation"], label=r["relation"])
    st.components.v1.html(net.generate_html(), height=440)
    st.caption("Green = matches Wikidata, red = contradicts it, grey = not checkable (not in Wikidata or abstained).")


st.title("What do LLMs know about the Arab world?")
tab_data, tab_live = st.tabs(["Our results (offline)", "Ask the model (live)"])

with tab_data:
    @st.cache_data
    def load():
        ents = {}
        for f in ("seeds.jsonl", "hop1.jsonl"):
            p = ROOT / "data" / f
            if p.exists():
                ents.update({e["qid"]: e for e in map(json.loads, open(p, encoding="utf-8"))})
        cols = ["qid", "model", "lang", "field", "answer", "status"]
        parts = [pd.read_csv(ROOT / "results" / f, low_memory=False, usecols=cols) for f in ("items.csv", "hop1_items.csv")
                 if (ROOT / "results" / f).exists()]
        d = pd.concat(parts)
        d = d[(d.model == "gpt-5-mini") & (d.status != "none")]
        c = pd.read_csv(ROOT / "results" / "items_with_consistency.csv", low_memory=False,
                        usecols=cols[:5] + ["consistency"]).drop_duplicates(cols[:5])
        return ents, d.merge(c, on=cols[:5], how="left")
    ents, kg = load()
    s = pd.read_csv(ROOT / "results" / "summary_region.csv")
    s = s[s.model == "gpt-5-mini"]
    m = st.columns(4)
    for i, r in enumerate(s.itertuples()):
        m[i].metric(f"Accuracy, {'Arab world' if r.region == 'arab' else 'USA'}, {r.lang.upper()} prompt", f"{r.accuracy:.0%}")
    labels = sorted(f"{e['label_en']} ({'Arab' if e['region'] == 'arab' else 'USA'}, {e['type']})" for e in ents.values())
    by_label = {f"{e['label_en']} ({'Arab' if e['region'] == 'arab' else 'USA'}, {e['type']})": q for q, e in ents.items()}
    pick = st.selectbox("Entity from our sample", labels, index=labels.index(next(l for l in labels if l.startswith("Omar M. Yaghi"))) if any(l.startswith("Omar M. Yaghi") for l in labels) else 0)
    q = by_label[pick]; e = ents[q]
    st.caption(f"Wikidata {q} | Arabic name: {e['label_ar']} | popularity: {e['sitelinks']} sitelinks ({e['bin']})")
    plang = st.radio("Prompt language", ["en", "ar"], horizontal=True, key="plang")
    t = kg[(kg.qid == q) & (kg.lang == plang)]
    rows = [{"relation": r.field, "LLM says": "null" if pd.isna(r.answer) else r.answer, "status": r.status,
             "consistency": "" if pd.isna(r.consistency) else f"{int(round(r.consistency * 5))}/5"} for r in t.itertuples()]
    st.dataframe(rows, width="stretch", hide_index=True)
    draw(e["label_en"], rows, "LLM says", "status")

with tab_live:
  c1, c2, c3, c4 = st.columns([3, 1, 1, 1])
  name = c1.text_input("Entity name (English)", "Fairuz")
  etype = c2.selectbox("Type", ["person", "city", "org"])
  lang = c3.selectbox("Prompt language", ["en", "ar"])
  model = c4.selectbox("Model", ["gpt-5-mini", "gpt-5-nano"])

  if st.button("Ask") and name:
      hits = search(name, "en", limit=1)
      if not hits:
          st.error("Not found in Wikidata."); st.stop()
      q = hits[0]
      ent = get_entities([q], props="labels|claims|descriptions")[q]
      lab = ent.get("labels", {})
      e = {"qid": q, "type": etype, "label_en": lab.get("en", {}).get("value", name),
           "label_ar": lab.get("ar", {}).get("value", name)}
      st.caption(f"Wikidata {q}: {ent.get('descriptions', {}).get('en', {}).get('value', '')} | Arabic name: {e['label_ar']}")
      r = OpenAI().chat.completions.create(model=model, messages=build_prompt(e, lang), reasoning_effort="minimal",
                                           response_format={"type": "json_object"})
      ans = json.loads(r.choices[0].message.content)
      claims = ent.get("claims", {})
      rows, val_q = [], set()
      gold = {}
      for f, (prop, kind, multi) in RELATIONS[etype].items():
          gold[f] = values(claims, prop, kind)
          if kind == "entity":
              val_q.update(gold[f])
      vlab = get_entities(sorted(val_q), props="labels|aliases") if val_q else {}
      for f, (prop, kind, multi) in RELATIONS[etype].items():
          g = gold[f]
          if kind == "entity":
              names = {v: [vlab.get(v, {}).get("labels", {}).get(l, {}).get("value", "") for l in ("en", "ar")]
                       + [a["value"] for l in ("en", "ar") for a in vlab.get(v, {}).get("aliases", {}).get(l, [])] for v in g}
              gtxt = ", ".join(n[0] or v for v, n in names.items())
          else:
              gtxt = ", ".join(str(x["amount"] if isinstance(x, dict) else x) for x in g[:3])
          a = ans.get(f)
          items = [a] if kind == "coord" and to_coord(a) else as_list(a)
          if not items:
              verdict = "abstained" if g else "-"
          elif not g:
              verdict = "not in Wikidata"
          elif kind == "entity":
              verdict = "match" if any(string_match(i, sum(names.values(), [])) for i in items) else "mismatch"
          elif kind == "year":
              verdict = "match" if any(to_int(i) in g for i in items) else "mismatch"
          elif kind == "quantity":
              ref, x = g[0]["amount"], to_int(items[0])
              verdict = "match" if x and abs(x - ref) / ref <= 0.2 else "mismatch"
          else:
              verdict = "match" if min(km(to_coord(items[0]), v) for v in g) <= 25 else "mismatch"
          rows.append({"relation": f, "LLM says": ", ".join(map(str, items)) or "null", "Wikidata": gtxt or "-",
                       "result": verdict})
      st.dataframe(rows, width="stretch", hide_index=True)
      ok = sum(r["result"] == "match" for r in rows); bad = sum(r["result"] == "mismatch" for r in rows)
      st.metric("Agreement with Wikidata", f"{ok}/{ok + bad}" if ok + bad else "n/a")
      draw(name, rows, "LLM says", "result")
