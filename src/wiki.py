"""Wikipedia as a second source of evidence: an LLM verifier reads the article of the entity (English + Arabic)
and says, per claim, whether the article supports it (s), contradicts it (c) or does not say (n), with a verbatim
quote for s that is checked mechanically (a failed quote downgrades s to n).
Articles are cached in data/cache/ (through wd.py), verdicts in data/wp_verdicts.json, calibration in data/wp_calibration.json.
Usage: python src/wiki.py fetch [limit]                       - fetch English/Arabic articles of the seeds
       python src/wiki.py calibrate [n_entities=40] [model]   - known-true vs copied claims, prints PASS/FAIL
       python src/wiki.py verify results/items.csv [limit_entities]  - verify incorrect/unverifiable answers (cache only)
Model: VERIFIER_MODEL (default anthropic/claude-haiku-5.5) through an OpenAI-compatible API (e.g. OpenRouter)."""
import asyncio, json, os, random, re, sys, unicodedata
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import wd
from evaluate import names_of, PLACE_FIELDS
from matching import norm, string_match, to_int, TASHKEEL
from openai import AsyncOpenAI

ROOT = Path(__file__).parent.parent
VCACHE = ROOT / "data" / "wp_verdicts.json"
CCACHE = ROOT / "data" / "wp_calibration.json"
KINDS = {"entity", "year", "quantity"}  # not coord: plain-text extracts have no coordinates
EN_MAX, AR_MAX = 16000, 8000
CHUNK = 40  # claims per verifier call


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


# ---------- fetch ----------
def titles(qid, ent=None):
    """{"en": title or None, "ar": title or None} from Wikidata sitelinks (cached per entity)."""
    def get():
        s = (ent or wd.get_entities([qid], props="sitelinks").get(qid, {})).get("sitelinks", {})
        return {l: s.get(f"{l}wiki", {}).get("title") for l in ("en", "ar")}
    return wd._cached(f"wptitles:{qid}", get)


def page(lang, title):
    """(plain text, revision id) of one Wikipedia article; ("", None) if missing."""
    d = wd._cached(f"wp:{lang}:{title}", lambda: wd._get(f"https://{lang}.wikipedia.org/w/api.php", {
        "action": "query", "prop": "extracts|revisions", "explaintext": 1, "exsectionformat": "plain", "rvprop": "ids",
        "redirects": 1, "formatversion": 2, "titles": title, "format": "json"}, 60))
    p = (d.get("query", {}).get("pages") or [{}])[0]
    if p.get("missing") or p.get("invalid"):
        return "", None
    return p.get("extract") or "", (p.get("revisions") or [{}])[0].get("revid")


def article(qid):
    out = {"en": "", "ar": "", "rev": {"en": None, "ar": None}}
    for lang, t in titles(qid).items():
        if t:
            out[lang], out["rev"][lang] = page(lang, t)
    return out


def fetch(limit=None):
    seeds = load(ROOT / "data" / "seeds.jsonl")[:limit]
    links = wd.get_entities([s["qid"] for s in seeds], props="sitelinks")
    n = {"en": 0, "ar": 0, "neither": 0}
    for i, s in enumerate(seeds, 1):
        try:
            titles(s["qid"], links.get(s["qid"], {}))
            a = article(s["qid"])
        except RuntimeError as e:  # not cached: a rerun retries it
            print(f"  {s['qid']}: {e}", flush=True); continue
        n["en"] += bool(a["en"]); n["ar"] += bool(a["ar"]); n["neither"] += not (a["en"] or a["ar"])
        if limit or i % 50 == 0 or i == len(seeds):
            print(f"  {i}/{len(seeds)} {s['qid']} {s['label_en']}: en {len(a['en'])} chars, ar {len(a['ar'])} chars", flush=True)
    print(f"seeds {len(seeds)}: English article {n['en']}, Arabic article {n['ar']}, neither {n['neither']}")


# ---------- claims, verifier, quote check ----------
def _status(df):
    return df["status_h"] if "status_h" in df else df["status"]


def key(qid, field, answer):
    return f"{qid}|{field}|{norm(answer)}"


def pending_claims(df):
    """{key: (qid, field, answer as written)} for incorrect/unverifiable entity/year/quantity answers."""
    d = df[_status(df).isin(["incorrect", "unverifiable"]) & df["kind"].isin(KINDS) & df["answer"].notna()]
    out = {}
    for q, f, a in zip(d["qid"], d["field"], d["answer"]):
        if norm(a):
            out.setdefault(key(q, f, a), (q, f, str(a)))
    return out


def _qnorm(s):
    s = TASHKEEL.sub("", unicodedata.normalize("NFKC", str(s)).casefold())
    return re.sub(r"\s+", " ", s).strip(" \"'“”‘’«»„")


def quote_ok(quote, text):
    frags = [f for f in (_qnorm(x) for x in re.split(r"\.\.\.+|…", _qnorm(quote or ""))) if len(f) >= 3]
    t = _qnorm(text)
    return bool(frags) and all(f in t for f in frags)


def prompt(ent, items, en, ar):
    parts = [f'The text below is the Wikipedia article about "{ent.get("label_en", "")}" / "{ent.get("label_ar", "")}".']
    if en:
        parts.append(f"=== English Wikipedia article ===\n{en}")
    if ar:
        parts.append(f"=== Arabic Wikipedia article ===\n{ar}")
    claims = "\n".join(f"{i}. {f.replace('_', ' ')}: {a}" for i, (_, f, a) in enumerate(items, 1))
    parts.append(
        f"=== Claims about this entity ===\n{claims}\n\n"
        "For each claim decide, using ONLY the article text above and no outside knowledge:\n"
        '- "s": the article states the claim, or states something that directly entails it. A translation or '
        "transliteration of the article's wording counts. For a list-type relation (e.g. occupation, educated at, "
        "position held) the claim is one value; it is supported if the article shows it is one of the true values.\n"
        '- "c": the article states something incompatible with the claim (e.g. a different birth year or birthplace).\n'
        '- "n": the article does not mention it, or you cannot tell.\n'
        'For "s" also give "q": a short verbatim quote (at most 25 words) copied exactly from the article, in the '
        "article's language, that shows it.\n"
        'Reply with one JSON object, one entry per claim: {"verdicts": [{"id": 1, "v": "s", "q": "..."}, {"id": 2, "v": "n"}]}')
    return "\n\n".join(parts)


def parse(txt, n):
    """{claim index (1..n): (verdict, quote)}; bad output gives fewer entries (those claims stay uncached)."""
    try:
        d = json.loads(txt)
    except (json.JSONDecodeError, TypeError):
        m = re.search(r"\{.*\}", txt or "", re.S)
        try:
            d = json.loads(m.group()) if m else {}
        except json.JSONDecodeError:
            d = {}
    out = {}
    for v in (d.get("verdicts") if isinstance(d, dict) else None) or []:
        try:
            i, x = int(v["id"]), str(v["v"]).strip().lower()
        except (KeyError, TypeError, ValueError):
            continue
        if 1 <= i <= n and x in ("s", "c", "n") and i not in out:
            out[i] = (x, str(v.get("q") or ""))
    return out


async def _run(claims, ents, model=None, path=None, limit=None):
    """claims {key: (qid, field, answer)} -> (cache {key: verdict}, stats). Only uncached claims are sent."""
    model = model or os.environ.get("VERIFIER_MODEL", "anthropic/claude-haiku-5.5")
    path = Path(path or VCACHE)
    cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    by_ent = {}
    for k, c in claims.items():
        if k not in cache:
            by_ent.setdefault(c[0], []).append((k, c[1], c[2]))
    todo = list(by_ent.items())[:limit]
    st = {"planned": 0, "calls": 0, "cost": 0.0, "tok_in": 0, "tok_out": 0, "tok_reasoning": 0, "downgraded": 0,
          "skipped": 0, "failed": 0}
    jobs = []  # (qid, up to CHUNK claims, en, ar): one call each, same article text for all chunks of an entity
    for qid, items in todo:
        a = article(qid)  # synchronous on purpose: keeps wd's 1 request/second pacing on a cache miss
        en, ar = a["en"][:EN_MAX], a["ar"][:AR_MAX]
        if not (en or ar):
            st["skipped"] += 1; continue
        jobs += [(qid, items[i:i + CHUNK], en, ar) for i in range(0, len(items), CHUNK)]
    st["planned"] = len(jobs)
    if not jobs:
        return cache, st
    client, sem = AsyncOpenAI(), asyncio.Semaphore(12)

    async def one(qid, items, en, ar):
        msg = prompt(ents.get(qid, {}), items, en, ar)
        async with sem:
            for attempt in range(5):
                try:
                    # max_tokens: OpenRouter reserves each in-flight call's maximum output cost (HTTP 402 without it)
                    r = await client.chat.completions.create(model=model, response_format={"type": "json_object"},
                                                             max_tokens=4000, messages=[{"role": "user", "content": msg}])
                    break
                except Exception as e:
                    if attempt == 4:
                        print(f"  {qid}: failed: {str(e)[:120]}", flush=True)
                    else:
                        await asyncio.sleep(2 ** attempt)
            else:
                st["failed"] += 1; return {}
        st["calls"] += 1
        u = getattr(r, "usage", None)
        try:
            st["cost"] += float(getattr(u, "cost", 0) or 0)
            st["tok_in"] += u.prompt_tokens or 0; st["tok_out"] += u.completion_tokens or 0
        except (AttributeError, TypeError, ValueError):
            pass
        try:
            st["tok_reasoning"] += int(u.completion_tokens_details.reasoning_tokens or 0)
        except (AttributeError, TypeError, ValueError):
            pass
        try:
            got = parse(r.choices[0].message.content, len(items))
        except (AttributeError, IndexError, TypeError):
            got = {}
        out = {}
        for i, (v, q) in got.items():
            down = v == "s" and not quote_ok(q, en + "\n" + ar)
            st["downgraded"] += down
            out[items[i - 1][0]] = {"v": "n" if down else v, "q": q if v == "s" else "", "model": model, "downgraded": down}
        return out

    save = lambda: path.write_text(json.dumps(cache, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"  verifying {sum(len(j[1]) for j in jobs)} claims of {len(todo) - st['skipped']} entities "
          f"in {len(jobs)} calls with {model}", flush=True)
    for i, coro in enumerate(asyncio.as_completed([one(*j) for j in jobs]), 1):
        cache.update(await coro)
        if i % 100 == 0 or i == len(jobs):
            save(); print(f"  {i}/{len(jobs)} calls", flush=True)
    print(f"  calls {st['calls']}/{st['planned']}, tokens in {st['tok_in']} out {st['tok_out']} "
          f"(reasoning {st['tok_reasoning']}), cost ${st['cost']:.4f}, downgraded {st['downgraded']}, "
          f"skipped (no article) {st['skipped']}, failed calls {st['failed']}", flush=True)
    return cache, st


def verify(df, ents, model=None, path=None, limit=None):
    return asyncio.run(_run(pending_claims(df), ents, model, path, limit))[0]


def apply_wp(df, verdicts):
    """Adds status_v2 (incorrect -> correct when Wikipedia supports it), status_ext (also unverifiable -> correct /
    incorrect), wp_quote and reason. The headline status only ever changes incorrect -> correct."""
    out = df.copy()
    base = _status(out).copy()
    if "reason" not in out:
        out["reason"] = ""
    out["reason"] = out["reason"].astype(object)
    vd = [verdicts.get(key(q, f, a), {}) if pd.notna(a) and b in ("incorrect", "unverifiable") else {}
          for q, f, a, b in zip(out["qid"], out["field"], out["answer"] if "answer" in out else [None] * len(out), base)]
    v = pd.Series([d.get("v") for d in vd], index=out.index)
    out["wp_quote"] = [d.get("q", "") for d in vd]
    out["status_v2"] = base
    m = (base == "incorrect") & (v == "s")
    out.loc[m, "status_v2"] = "correct"; out.loc[m, "reason"] = "wikipedia"
    out["status_ext"] = out["status_v2"]
    for new, verdict, reason in (("correct", "s", "wikipedia_new"), ("incorrect", "c", "wikipedia_contra")):
        m = (base == "unverifiable") & (v == verdict)
        out.loc[m, "status_ext"] = new; out.loc[m, "reason"] = reason
    ch = out["status_v2"] != base
    assert len(out) == len(df) and (base[ch] == "incorrect").all() and (out.loc[ch, "status_v2"] == "correct").all()
    return out


# ---------- calibration ----------
def make_claims(picked, items, gold, labels, rng, per_entity=6):
    """Positives: the entity's correct entity/year answers (expected s). Negatives: the same field's correct answer of
    another entity of the same type, kept only if it does not match this entity's gold (expected n or c)."""
    ok = items[(items["status"] == "correct") & items["kind"].isin(["entity", "year"])]
    rows = []
    for e in picked:
        pos = ok[ok["qid"] == e["qid"]].drop_duplicates(["field", "answer"]).head(per_entity)
        for _, p in pos.iterrows():
            rows.append({"qid": e["qid"], "entity": e["label_en"], "field": p["field"], "claim": str(p["answer"]),
                         "expected": "s"})
            donors = ok[(ok["field"] == p["field"]) & (ok["type"] == e["type"]) & (ok["qid"] != e["qid"])]
            if donors.empty:
                continue
            claim = str(donors["answer"].iloc[rng.randrange(len(donors))])
            g = gold.get(e["qid"], {}).get(p["field"], [])
            if p["kind"] == "year":
                same = to_int(claim) in g
            else:
                same = string_match(claim, [n for q in g for n in names_of(q, labels, p["field"] in PLACE_FIELDS)])
            if not same:
                rows.append({"qid": e["qid"], "entity": e["label_en"], "field": p["field"], "claim": claim,
                             "expected": "n|c"})
    return rows


def calibrate(n=40, model=None):
    rng = random.Random(364)
    items = pd.read_csv(ROOT / "results" / "items.csv")
    items = items[(items["model"] == "gpt-5-mini") & (items["lang"] == "en")]
    gold = {g["qid"]: g["facts"] for g in load(ROOT / "data" / "gold.jsonl")}
    labels = json.loads((ROOT / "data" / "labels.json").read_text(encoding="utf-8"))
    seeds = [s for s in load(ROOT / "data" / "seeds.jsonl") if s["qid"] in set(items["qid"])]
    picked = []
    for arab, want in ((True, n // 2), (False, n - n // 2)):
        pool = [s for s in seeds if (s["region"] == "arab") == arab]
        rng.shuffle(pool)
        got = 0
        for s in pool:
            if got == want:
                break
            a = article(s["qid"])
            if a["en"] or a["ar"]:
                picked.append(s); got += 1
    rows = make_claims(picked, items, gold, labels, rng)
    claims = {key(r["qid"], r["field"], r["claim"]): (r["qid"], r["field"], r["claim"]) for r in rows}
    cache, st = asyncio.run(_run(claims, {s["qid"]: s for s in picked}, model, CCACHE))
    for r in rows:
        d = cache.get(key(r["qid"], r["field"], r["claim"]), {})
        r["verdict"] = "s" if d.get("downgraded") else d.get("v", "")
        r["quote"] = d.get("q", "")
        r["quote_ok"] = r["verdict"] == "s" and not d.get("downgraded")
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "wp_calibration.csv", index=False)
    j = df[df["verdict"] != ""]
    pos, neg, s = j[j["expected"] == "s"], j[j["expected"] != "s"], j[j["verdict"] == "s"]
    rec = pos["quote_ok"].mean() if len(pos) else float("nan")
    fs, fsn = (neg["quote_ok"].mean(), int(neg["quote_ok"].sum())) if len(neg) else (float("nan"), 0)
    qp = s["quote_ok"].mean() if len(s) else float("nan")
    print(f"entities {len(picked)}, claims {len(df)} (judged {len(j)})")
    print(f"recall on positives: {rec:.3f} ({int(pos['quote_ok'].sum())}/{len(pos)})")
    print(f"false support on negatives: {fs:.3f} ({fsn}/{len(neg)})")
    print(f"s verdicts passing the quote check: {qp:.3f} ({int(s['quote_ok'].sum())}/{len(s)})")
    print(f"cost ${st['cost']:.4f}")
    print("PASS" if fs <= 0.03 and qp >= 0.95 else "FAIL", "(false support <= 0.03, quote pass >= 0.95)")


# ---------- CLI ----------
if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "fetch":
        fetch(int(args[0]) if args else None)
    elif cmd == "calibrate":
        calibrate(int(args[0]) if args else 40, args[1] if len(args) > 1 else None)
    elif cmd == "verify":
        df = pd.read_csv(args[0])
        ents = {e["qid"]: e for f in ("hop1.jsonl", "seeds.jsonl") for e in load(ROOT / "data" / f)}
        v = verify(df, ents, limit=int(args[1]) if len(args) > 1 else None)
        out = apply_wp(df, v)
        base = _status(out)
        p = out[base.isin(["incorrect", "unverifiable"]) & out["kind"].isin(KINDS)]
        verd = [v.get(key(q, f, a), {}).get("v", "-") if pd.notna(a) else "-"
                for q, f, a in zip(p["qid"], p["field"], p["answer"])]
        pd.set_option("display.width", 200)
        print(pd.crosstab(_status(p), pd.Series(verd, index=p.index, name="verdict")).to_string()); print()
        ch = out[out["status_v2"] != base]
        print("incorrect -> correct (rows) by model x lang x region:")
        print(ch.groupby(["model", "lang", "region"]).size().to_string() if len(ch) else "  none")
