# What Do LLMs Know About the Arab World?

Code for the CMPS 364 report. Repository: https://github.com/SergeiOu/llm-arab-world-kg.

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
| 3. Fetch the Wikidata facts and value labels (gold standard) | `src/gold.py` | `data/gold*.jsonl`, `data/labels*.json` |
| 4. Score the answers (normalization, fuzzy match, tolerances, LLM name judge) | `src/evaluate.py` | `results/items.csv` |
| 5. Tables, figures, self-consistency confidence | `src/analyze.py` | `results/summary_*.csv`, `figures/` |
| 6. Majority baseline, bootstrap CIs, cross-lingual consistency | `src/baseline.py`, `src/stats.py`, `src/crossling.py` | `results/` |
| 7. Retrieval upper bound (Wikidata facts in the prompt) | `src/rag_subset.py`, `src/rag_eval.py` | `results/rag.csv` |
| 8. Arabic Wikidata gaps and candidate new facts | `src/gaps.py` | `results/candidate_*.csv` |
| 9. One-hop graph expansion and its evaluation | `src/expand.py`, `src/hop1_eval.py` | `data/hop1.jsonl`, `results/hop1.csv` |
| 10. Evaluator audit sample (100 hand-labelled decisions) | `src/audit.py` | `results/audit_sample.csv` |
| 11. Export the knowledge graph, example figure | `src/build_kg.py`, `src/kg_figure.py` | `results/kg_triples.csv`, `figures/kg_example.png` |
| 12. More models, bilingual-name prompt, voted graph | `src/models_eval.py` | `results/models_*.csv`, `results/ensemble_*.csv`, `results/kg_ensemble.csv` |
| 13. Coarser true answers from the Wikidata hierarchy (place ancestors, superclasses, parent schools) | `src/hier.py` | `data/hier.json` |
| 14. Wikipedia as second evidence (article text, one verdict and quote per claim) | `src/wiki.py` | `data/wp_verdicts.json`, `results/wp_calibration.csv` |
| 15. All runs at three evaluator levels; prompt, reasoning, model, vote and English-vs-Arabic comparisons (empty answers counted as misses); attribution of the baseline's misses | `src/ladder.py` | `results/ladder_*.csv`, `results/waterfall.csv`, `results/audit_v2_*.csv`, `results/audit_judge_lang.csv` |
| 16. Numbers quoted in the report that are not a column of a result table; the English-vs-Arabic figure | `src/report_numbers.py`, `src/ladder_figure.py` | `results/report_numbers.txt`, `figures/language_gap.png` |
| Demo | `app/demo.py` | Streamlit app |

Why the baseline scores were low and what raised them, with every experiment, cost and caveat: [docs/IMPROVEMENT_LOG.md](docs/IMPROVEMENT_LOG.md).

Relations asked (Wikidata property in brackets):
- people: citizenship (P27), birth year (P569), birthplace (P19), death year (P570), place of death (P20),
  occupation (P106), educated at (P69), positions held (P39)
- cities: country (P17), administrative unit (P131), population (P1082), coordinates (P625), inception (P571)
- organizations: country (P17), headquarters (P159), inception (P571), founded by (P112), industry (P452), type (P31)

## Reproducing the report from saved runs

Use Python 3.13. The repository includes the model answers, Wikidata facts, and cached evaluator decisions. After installing the dependencies, these commands use those files without model API credentials:

```bash
python -m pip install -r requirements.txt
python src/ladder.py
python src/report_numbers.py
python src/ladder_figure.py
```

The commands regenerate the follow-up tables in `results/`, the numbers in `results/report_numbers.txt`, and the language comparison figure in `figures/`.

## Regenerating data and running additional experiments

```bash
pip install -r requirements.txt
cp .env.example .env                 # configure locally for fresh API calls; never commit your key

# data and model answers (already in data/, re-run only to regenerate)
python src/seeds.py                  # slow: Wikidata rate limits (cached in data/cache)
python src/gold.py
for m in gpt-5-mini gpt-5-nano; do for l in en ar; do python src/extract.py --model $m --lang $l; done; done
python src/extract.py --model gpt-5-mini --lang en --samples 5      # self-consistency samples

# evaluation and analysis
python src/evaluate.py data/raw/gpt-5-mini_en.jsonl data/raw/gpt-5-mini_ar.jsonl data/raw/gpt-5-nano_en.jsonl data/raw/gpt-5-nano_ar.jsonl
python src/analyze.py
python src/baseline.py && python src/stats.py && python src/crossling.py
python src/rag_subset.py && python src/extract.py --model gpt-5-mini --lang en --input data/rag_subset.jsonl --tag _rag \
  && python src/extract.py --model gpt-5-mini --lang ar --input data/rag_subset.jsonl --tag _rag && python src/rag_eval.py
python src/gaps.py

# one-hop expansion
python src/expand.py mentions && python src/expand.py link && python src/expand.py build 100
python src/gold.py data/hop1.jsonl --suffix _hop1
for l in en ar; do python src/extract.py --model gpt-5-mini --lang $l --input data/hop1.jsonl --tag _hop1; done
python src/hop1_eval.py

python src/audit.py                  # writes the audit sample; python src/audit.py agree computes agreement
python src/build_kg.py && python src/kg_figure.py

# more models through OpenRouter (one key for Claude, Gemini, GPT; set a credit limit on the key)
# in .env: OPENAI_API_KEY=<openrouter key> and uncomment the OPENAI_BASE_URL and JUDGE_MODEL lines
python src/extract.py --model openai/gpt-5-mini --lang ar --name both   # Arabic prompt that also gives the English name (writes ..._ar_both.jsonl)
for l in en ar; do python src/extract.py --model <name from openrouter.ai/api/v1/models> --lang $l --limit 20; done   # pilot: check the cost, then
                                     # rerun without --limit (small models) or with --limit 300 (large models); finished calls are cached
python src/models_eval.py            # scores every data/raw/<model>_<lang>.jsonl; works offline for the committed runs

# score improvement (docs/IMPROVEMENT_LOG.md); the first two commands are offline
python -m pytest tests -q            # baseline reproduces, frozen files unchanged, unit tests
python src/ladder.py                 # scores every run in data/raw at three evaluator levels, writes results/ladder_*.csv and waterfall.csv
python src/report_numbers.py         # offline: writes results/report_numbers.txt (needs results/items_v2.csv from the line above)
python src/ladder_figure.py          # offline: draws figures/language_gap.png
python src/extract.py --model openai/gpt-5-mini --lang en --name desc --effort low --max-tokens 6000   # new options: description prompt, reasoning effort, token and cost caps
python src/hier.py build             # Wikidata ancestors of the gold values (slow, cached)
python src/wiki.py fetch && python src/wiki.py calibrate 40   # Wikipedia articles, then the verifier's calibration (must pass before use)
python src/ladder.py verify          # judge and verify whatever is new (API cost), then the same tables
python src/budget.py "note"          # OpenRouter key usage, appended to docs/budget_log.csv

streamlit run app/demo.py            # demo: "Our results" tab works offline, "Ask the model" tab needs the API key and internet
```

The report source is in `report/template/CMPS364-Report-Template/` (compile `main.tex` with pdfLaTeX + BibTeX).
