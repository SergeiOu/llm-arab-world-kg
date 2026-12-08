# Team briefing: Project 11

What the project is, what is done, what each of us still has to do, and what to say when the instructor questions us one by one.

## Deadlines

| Date | What | Who |
|---|---|---|
| Dec 7 | Submit `report/progress_update.pdf` on Moodle (one member) | Sergay |
| Dec 8 | Check-in meeting, all three attend, each explains his part | All |
| Dec 13 | Final report PDF (`report/template/CMPS364-Report-Template/main.pdf`) + this repo link | All |
| Dec 15, 9:30 | A1 portrait poster PDF (title ≥60 pt, headings ≥32 pt, body ≥20 pt, figure/table text ≥18 pt) | Boghos |
| Dec 15, 10:00 | Poster session with live demo, individual questions | All |

## The project in five sentences

1. We asked GPT-5 mini and GPT-5 nano for facts about 1,091 entities sampled from Wikidata: 549 people, cities and organizations from 19 Arab countries and 542 from the USA as a control, balanced by popularity (number of Wikipedia sitelinks).
2. Each entity is given by name and type only, in English and in Arabic, and the model answers in JSON; each answer becomes a triple (entity, relation, value), 16,226 triples in total.
3. Every triple is checked against Wikidata: names matched in both languages (normalization, fuzzy matching, place hierarchy, an LLM judge for leftovers), years exact, population within 20%, coordinates within 25 km.
4. Each triple is labelled correct, incorrect, abstain (model said null but Wikidata has a value) or unverifiable (Wikidata has nothing).
5. We report accuracy = correct / (correct + incorrect), coverage = share of Wikidata facts recovered, and abstention, by region, sub-region, type, popularity, language and model.

## Main findings (numbers to remember)

- **English: no accuracy gap.** gpt-5-mini is 66.8% accurate on Arab entities vs 65.7% on US entities (difference +1.1 points, 95% CI [-1.6, 3.8]). But it abstains more on obscure Arab entities (+14 points in the low-popularity bin). It knows less about them but admits it, instead of making more mistakes.
- **Arabic prompts hurt, mostly for US entities.** Accuracy 63.2% (Arab) vs 51.1% (US). Of the years the model gets right in English, only 37% of US ones come back right in Arabic. It fails to recognize an American from the Arabic spelling of the name and answers about someone else. Demo example: in Arabic it abstains on everything about Omar Yaghi (2025 Nobel chemist), whom it knows well in English.
- **Popularity matters most.** English accuracy on Arab entities goes from 57.5% (low) to 72.8% (high).
- **Baselines.** Majority answer (most common value, no knowledge of the entity): 20.6%. Smaller model gpt-5-nano: 10 points worse in English, much worse in Arabic (30.4% on US entities). Retrieval upper bound (Wikidata facts in the prompt): 97-100%.
- **Confidence.** Answers repeated in all 5 resamples are 87% correct, answers repeated in none 29%.
- **Expansion.** About 84% of places, schools and founders the model names link to real Wikidata entities; 150 new (hop-1) entities were added and scored.
- **Evaluator audit.** 86% agreement with hand labels on 100 decisions; it errs mostly toward marking right answers wrong (10 vs 3), so our accuracies are slightly pessimistic.
- **Cost.** About US$3 of API usage in total.

## What each of us has to do

**Sergay**: submit the progress update, keep the report numbers in sync if anything is re-run, final pass on the report.

**Kevork** (before Dec 8, about 30 min): open `results/audit_sample.csv`. Column `human` has a first-pass label (correct / incorrect / unsure) and `note` explains changes. Check every row against your own judgment (use Wikipedia if needed) and fix any label you disagree with. Then run `python src/audit.py agree` and give the new agreement number to Sergay if it changed from 0.860. Read Related Work, Limitations and Ethics in the report and be ready to explain them.

**Boghos**: run the demo on your laptop (below) and practise it; build the A1 poster from the report figures (`figures/`); check that a fresh clone reproduces the results by following the README.

## Running the demo

```bash
pip install -r requirements.txt
streamlit run app/demo.py
```

- Tab "Our results (offline)": pick any entity from the sample, switch English/Arabic, see the answers, their status and consistency, and a graph. Needs no internet or key. Use this as the safe default at the poster session.
- Tab "Ask the model (live)": type any name, it asks GPT-5 and compares with Wikidata live. Needs `OPENAI_API_KEY` in a `.env` file (copy `.env.example`; ask Sergay; never commit it) and internet.
- Good examples: Omar M. Yaghi (EN vs AR), Fairuz (live: model says born 1934, Wikidata says 1935), Beirut.

## Likely questions and short answers

- *Why Wikidata as ground truth?* It is the largest open multilingual knowledge base with English and Arabic labels and stable IDs. It is incomplete, which is why we have the "unverifiable" status and the audit.
- *Why the USA as control?* Best-covered country on the web, so it shows what "easy" looks like. A second control region is future work.
- *Why sitelinks for popularity?* A free, language-neutral proxy for how much is written about an entity. It reflects Wikipedia, not the model's training data.
- *How do you know an answer is a hallucination and not a Wikidata gap?* Only answers that contradict a Wikidata value count as incorrect; answers with no Wikidata value are "unverifiable". The audit found some "incorrect" answers are true facts missing from Wikidata.
- *Why an LLM judge, and isn't it biased?* Only for deciding whether two names are the same entity (e.g. "UC Berkeley" vs "University of California, Berkeley"), after string matching fails. It is from the same model family, which is a stated limitation; the audit checks it.
- *Why no training / split?* We evaluate existing models, so the whole sample is a test set. Evaluator rules were fixed on a few development entities before the main runs.
- *Why name and type only?* To measure what the model knows from the name. The cost is ambiguity (e.g. two people named Joseph Aoun), discussed in the error analysis.
- *Statistical significance?* Bootstrap 95% CIs over entities (1,000 resamples), Table 2 of the report.

## Where things are

- `report/template/CMPS364-Report-Template/main.tex`: final report source (compile with pdfLaTeX + BibTeX).
- `report/progress_update.pdf`: Dec 7 submission.
- `results/`: all tables (`summary_*.csv`, `bootstrap.csv`, `rag.csv`, `hop1.csv`, `crosslingual.csv`), the graph (`kg_triples.csv`) and the audit sheet.
- `figures/`: all figures for the report and poster.
- `README.md`: pipeline and exact commands to reproduce everything.
