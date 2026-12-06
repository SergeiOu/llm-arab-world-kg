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
st.title("What does the LLM know about...")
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
    st.dataframe(rows, use_container_width=True, hide_index=True)
    ok = sum(r["result"] == "match" for r in rows); bad = sum(r["result"] == "mismatch" for r in rows)
    st.metric("Agreement with Wikidata", f"{ok}/{ok + bad}" if ok + bad else "n/a")
    try:
        from pyvis.network import Network
        net = Network(height="420px", width="100%", directed=True)
        net.add_node(name, color="#2b6cb0")
        for r in rows:
            if r["LLM says"] != "null":
                node = r["LLM says"][:40]
                net.add_node(node, color={"match": "#38a169", "mismatch": "#e53e3e"}.get(r["result"], "#a0aec0"))
                net.add_edge(name, node, title=r["relation"], label=r["relation"])
        st.components.v1.html(net.generate_html(), height=440)
        st.caption("Graph of the LLM's answers: green = matches Wikidata, red = contradicts it, grey = not checkable.")
    except ImportError:
        pass
