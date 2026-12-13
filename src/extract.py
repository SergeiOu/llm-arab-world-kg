"""Step 2: ask an LLM about each entity and store its JSON answers.
Usage: python src/extract.py --model gpt-5-mini --lang en [--limit 50] [--samples 1] [--input data/seeds.jsonl]
       [--name native|both|desc] [--effort none|minimal|low|medium|high] [--max-cost 2.0] [--max-tokens 4000]
Other providers: set OPENAI_BASE_URL (e.g. https://openrouter.ai/api/v1) and use that service's model name.
Results are cached in data/raw/<model>_<lang>[_s<k>][_both|_desc][_eff-<level>]<tag>.jsonl; re-running skips entities already done."""
import argparse, asyncio, json, os, random, re, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import requests
from openai import AsyncOpenAI
from prompts import build_prompt

ROOT = Path(__file__).parent.parent


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if Path(p).exists() else []


def supported_params(model):
    """The model's supported_parameters from the OpenRouter catalog, or None if not on OpenRouter / not found."""
    if "openrouter" not in os.environ.get("OPENAI_BASE_URL", ""):
        return None
    try:
        cat = requests.get("https://openrouter.ai/api/v1/models", timeout=30).json()["data"]
    except Exception as e:
        print(f"model catalog not available ({type(e).__name__}); using default parameters", flush=True)
        return None
    return next((m.get("supported_parameters") for m in cat if m.get("id") == model), None)


def call_params(model, effort=None, supported=None, max_tokens=0):
    """Extra arguments for the chat call. effort: OpenRouter's unified reasoning effort; supported: catalog list or None;
    max_tokens > 0 caps the output (OpenRouter reserves the worst-case cost of each in-flight call without it)."""
    kw = {"extra_body": {"reasoning": {"effort": effort}}} if effort else {"reasoning_effort": "minimal"} if "gpt-5" in model else {}
    if "gpt-5" not in model and (supported is None or "temperature" in supported):
        kw["temperature"] = 0
    if max_tokens > 0:
        kw["max_tokens"] = max_tokens
    return kw


def out_path(a):
    suffix = ("" if a.samples == 1 else f"_s{a.samples}") + ("" if a.name == "native" else f"_{a.name}") \
        + (f"_eff-{a.effort}" if a.effort else "")
    return ROOT / "data" / "raw" / f"{a.model.replace('/', '_')}_{a.lang}{suffix}{a.tag}.jsonl"


def parse(txt):
    try:
        return json.loads(txt)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", txt, re.S)  # JSON wrapped in code fences or extra text
        try:
            return json.loads(m.group()) if m else None
        except json.JSONDecodeError:
            return None


async def ask(client, model, entity, lang, sample, name="native", effort=None, supported=None, max_tokens=0):
    msgs = build_prompt(entity, lang, entity.get("context"), name)
    kw = call_params(model, effort, supported, max_tokens)
    for attempt in range(6):
        try:
            t = time.time()
            r = await client.chat.completions.create(model=model, messages=msgs,
                                                     response_format={"type": "json_object"}, **kw)
            txt = r.choices[0].message.content or ""  # reasoning models may return nothing (finish_reason "length")
            u = r.usage
            details = getattr(u, "completion_tokens_details", None)
            return {"qid": entity["qid"], "model": model, "lang": lang, "sample": sample,
                    "answer": parse(txt) if txt else None, "raw": txt,
                    "usage": {"in": u.prompt_tokens, "out": u.completion_tokens, "cost": getattr(u, "cost", None),
                              "reasoning": getattr(details, "reasoning_tokens", None)},
                    "latency": round(time.time() - t, 2), "name": name, "effort": effort,
                    "finish": getattr(r.choices[0], "finish_reason", None)}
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
    out = out_path(args)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(d["qid"], d["sample"]) for d in load_jsonl(out)}
    jobs = [(e, s) for e in ents for s in range(args.samples) if (e["qid"], s) not in done]
    print(f"{args.model} {args.lang}: {len(jobs)} calls to make ({len(done)} cached) -> {out.name}", flush=True)
    client = AsyncOpenAI()
    supported = supported_params(args.model) if jobs else None
    sem = asyncio.Semaphore(args.concurrency)
    cost = 0.0

    async def job(e, s):
        nonlocal cost
        async with sem:
            if args.max_cost and cost >= args.max_cost:
                return "skipped"
            res = await ask(client, args.model, e, args.lang, s, args.name, args.effort, supported, args.max_tokens)
            if res:
                cost += res["usage"]["cost"] or 0
            return res

    n = unparsed = truncated = failed = skipped = tok_in = tok_out = tok_r = 0
    with open(out, "a", encoding="utf-8") as f:
        for coro in asyncio.as_completed([job(e, s) for e, s in jobs]):
            res = await coro
            if res is None or res == "skipped":
                failed += res is None; skipped += res == "skipped"
                continue
            f.write(json.dumps(res, ensure_ascii=False) + "\n"); f.flush()
            u = res["usage"]
            n += 1; unparsed += res["answer"] is None; truncated += res["finish"] == "length"
            tok_in += u["in"]; tok_out += u["out"]; tok_r += u["reasoning"] or 0
            if n % 100 == 0:
                print(f"  {n}/{len(jobs)} done, tokens in={tok_in} out={tok_out}, cost=${cost:.4f}", flush=True)
    print(f"finished {n} calls ({unparsed} answers did not parse, {truncated} cut off at max tokens), {failed} failed after all retries, "
          f"tokens in={tok_in} out={tok_out} reasoning={tok_r}, cost=${cost:.4f}", flush=True)
    if skipped:
        print(f"--max-cost {args.max_cost} reached: {skipped} calls skipped (re-run to continue)", flush=True)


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
    ap.add_argument("--name", default="native", choices=["native", "both", "desc"],
                    help="both: the Arabic prompt also gives the English name in brackets; "
                         "desc: the prompt also gives the Wikidata description (and the English name in Arabic)")
    ap.add_argument("--effort", choices=["none", "minimal", "low", "medium", "high"],
                    help="reasoning effort, sent as OpenRouter's reasoning.effort (default: gpt-5 models get minimal)")
    ap.add_argument("--max-cost", type=float, default=0, help="stop launching calls once this run cost this many USD")
    ap.add_argument("--max-tokens", type=int, default=0,
                    help="cap output tokens per call (0: not sent); keeps OpenRouter's in-flight credit reservation low")
    asyncio.run(run(ap.parse_args()))
