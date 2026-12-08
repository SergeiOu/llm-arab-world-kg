"""Step 2: ask an LLM about each entity and store its JSON answers.
Usage: python src/extract.py --model gpt-5-mini --lang en [--limit 50] [--samples 1] [--input data/seeds.jsonl]
Other providers: set OPENAI_BASE_URL (e.g. https://openrouter.ai/api/v1) and use that service's model name.
Results are cached in data/raw/<model>_<lang>[_s<k>].jsonl; re-running skips entities already done."""
import argparse, asyncio, json, os, random, re, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from openai import AsyncOpenAI
from prompts import build_prompt

ROOT = Path(__file__).parent.parent


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if Path(p).exists() else []


async def ask(client, model, entity, lang, sem, sample, both=False):
    msgs = build_prompt(entity, lang, entity.get("context"), both)
    kw = {"reasoning_effort": "minimal"} if "gpt-5" in model else {"temperature": 0}
    async with sem:
        for attempt in range(6):
            try:
                t = time.time()
                r = await client.chat.completions.create(model=model, messages=msgs,
                                                         response_format={"type": "json_object"}, **kw)
                txt = r.choices[0].message.content
                try:
                    ans = json.loads(txt)
                except json.JSONDecodeError:
                    m = re.search(r"\{.*\}", txt, re.S)  # JSON wrapped in code fences or extra text
                    try:
                        ans = json.loads(m.group()) if m else None
                    except json.JSONDecodeError:
                        ans = None
                return {"qid": entity["qid"], "model": model, "lang": lang, "sample": sample, "answer": ans,
                        "raw": txt, "usage": {"in": r.usage.prompt_tokens, "out": r.usage.completion_tokens},
                        "latency": round(time.time() - t, 2)}
            except Exception as e:
                wait = 2 ** attempt + random.random()
                print(f"  {entity['qid']}: {type(e).__name__} {str(e)[:120]} -> retry in {wait:.0f}s", flush=True)
                await asyncio.sleep(wait)
    return None


async def run(args):
    ents = load_jsonl(args.input)
    if args.only_region:
        ents = [e for e in ents if e["region"] == args.only_region]
    if args.limit:
        random.Random(0).shuffle(ents)
        ents = ents[:args.limit]
    out = ROOT / "data" / "raw" / f"{args.model.replace('/', '_')}_{args.lang}{'' if args.samples == 1 else f'_s{args.samples}'}{args.tag}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(d["qid"], d["sample"]) for d in load_jsonl(out)}
    jobs = [(e, s) for e in ents for s in range(args.samples) if (e["qid"], s) not in done]
    print(f"{args.model} {args.lang}: {len(jobs)} calls to make ({len(done)} cached)", flush=True)
    client = AsyncOpenAI()
    sem = asyncio.Semaphore(args.concurrency)
    tasks = [ask(client, args.model, e, args.lang, sem, s, args.name == "both") for e, s in jobs]
    n, tok_in, tok_out = 0, 0, 0
    with open(out, "a", encoding="utf-8") as f:
        for coro in asyncio.as_completed(tasks):
            res = await coro
            if res is None:
                continue
            f.write(json.dumps(res, ensure_ascii=False) + "\n"); f.flush()
            n += 1; tok_in += res["usage"]["in"]; tok_out += res["usage"]["out"]
            if n % 100 == 0:
                print(f"  {n}/{len(jobs)} done, tokens in={tok_in} out={tok_out}", flush=True)
    print(f"finished {n} calls, tokens in={tok_in} out={tok_out}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-5-mini")
    ap.add_argument("--lang", default="en", choices=["en", "ar"])
    ap.add_argument("--input", default=str(ROOT / "data" / "seeds.jsonl"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--only-region", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--name", default="native", choices=["native", "both"],
                    help="both: the Arabic prompt also gives the English name in brackets")
    asyncio.run(run(ap.parse_args()))
