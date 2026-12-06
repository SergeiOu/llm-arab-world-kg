# What Do LLMs Know About the Arab World?

CMPS 364 (AUB) course project, Project 11. We extract what a large language model "knows" about people,
cities and organizations from the Arab world, turn its answers into knowledge-graph triples, and compare them
with Wikidata. The same is done for a US control set, in English and in Arabic, for two models
(GPT-5 mini and GPT-5 nano), so we can measure how coverage, accuracy and hallucination depend on region,
prompt language, entity popularity and model size.

## Pipeline

| Step | Script | Output |
|---|---|---|
| 1. Sample seed entities from Wikidata (stratified by sub-region and popularity) | `src/seeds.py` | `data/seeds.jsonl` |
| 2. Ask the LLM about each entity (JSON answers, English and Arabic prompts) | `src/extract.py` | `data/raw/<model>_<lang>.jsonl` |
| 3. Fetch the Wikidata facts and value labels (gold standard) | `src/gold.py` | `data/gold.jsonl`, `data/labels.json` |
| 4. Score the answers (string matching + LLM name judge) | `src/evaluate.py` | `results/items.csv` |
| 5. One step of graph expansion to entities mentioned in the answers | `src/expand.py` | `data/hop1.jsonl` |
| 6. Tables and figures, self-consistency confidence | `src/analyze.py` | `results/`, `figures/` |
| Demo | `app/demo.py` | Streamlit app |

Relations asked (Wikidata property in brackets):
- people: citizenship (P27), birth year (P569), birthplace (P19), death year (P570), place of death (P20),
  occupation (P106), educated at (P69), positions held (P39)
- cities: country (P17), administrative unit (P131), population (P1082), coordinates (P625), inception (P571)
- organizations: country (P17), headquarters (P159), inception (P571), founded by (P112), industry (P452), type (P31)

## Reproducing the results

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=...            # about $2 of API usage for everything below

python src/seeds.py                  # ~30 min: Wikidata rate-limits requests (results are cached in data/cache)
python src/gold.py
for m in gpt-5-mini gpt-5-nano; do for l in en ar; do python src/extract.py --model $m --lang $l; done; done
python src/extract.py --model gpt-5-mini --lang en --samples 5      # self-consistency samples
python src/evaluate.py data/raw/gpt-5-mini_en.jsonl data/raw/gpt-5-mini_ar.jsonl data/raw/gpt-5-nano_en.jsonl data/raw/gpt-5-nano_ar.jsonl
python src/analyze.py
python src/expand.py data/raw/gpt-5-mini_en.jsonl 150             # one-hop expansion
python src/extract.py --model gpt-5-mini --lang en --input data/hop1.jsonl --tag _hop1
python src/extract.py --model gpt-5-mini --lang ar --input data/hop1.jsonl --tag _hop1

streamlit run app/demo.py            # live demo
```

The seed list, raw model answers and Wikidata snapshot used in the report are committed in `data/`,
so steps 4 and 6 can be re-run without any API calls.
