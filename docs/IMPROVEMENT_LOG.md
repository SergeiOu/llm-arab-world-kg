# Improvement log: why the scores were low and what raised them

Started 13 December 2026 on branch `score-improvement`. Baseline = commit `dc70198`, the numbers in `report/progress_update.pdf`.
Every experiment below has: the hypothesis, the exact command, the API cost, the result and a verdict.
The baseline answers, gold facts and tables are never modified (`tests/test_frozen.py`); new numbers are always shown next to the old ones.

## 0. Baseline (frozen)

Accuracy = correct / (correct + incorrect), name-only prompt, `reasoning_effort="minimal"`, 1,090 entities.

| Model | Prompt | Arab world | USA |
|---|---|---|---|
| gpt-5-mini | English | 0.668 | 0.657 |
| gpt-5-mini | Arabic | 0.632 | 0.511 |
| gpt-5-nano | English | 0.559 | 0.563 |
| gpt-5-nano | Arabic | 0.524 | 0.304 |

Reproduced offline by `tests/test_regression.py` (re-scores the four raw files with the judge cache, no API call).

## 1. Diagnosis: four separate causes

Found by analysing the 38,555 scored items in `results/items.csv`, the 100-item hand audit and samples of wrong answers.

### Cause 1: the evaluator marks true answers wrong
- Hand audit (`results/audit_sample.csv`): of 51 answers the evaluator called incorrect, 10 were correct and 6 unsure, so 20% to 31% of "incorrect" verdicts on names are wrong. Only 3 of 49 "correct" verdicts were wrong.
- Reasons in the audit: true but missing from Wikidata (Ashraf Fayadh: "Curator"; Charles M. Dale: "Mayor of Portsmouth"), a different level of a hierarchy (Mundiapolis University: "university" vs gold "private university"; Jayrud: "Rif Dimashq Governorate" vs "Jirud Subdistrict"), a wrong Wikidata value (Carthage University: industry "health care").
- 62% of gpt-5-mini's English errors are in list-valued fields (occupation, education, positions, industry, type, founders, admin units). There the scorer assumes Wikidata lists every true value, which it does not. On single-valued fields English accuracy is 0.74 (Arab) and 0.73 (USA); on list fields 0.62 and 0.62.
- Only 31% of gold place values have any parent stored, and only one level, so "Alaska" fails for "Yukon-Koyukuk Census Area" (its parent is "Unorganized Borough").

### Cause 2: a name alone is ambiguous
- The US city sample is mostly small towns that share a famous name: Trenton (pop. 662, Missouri) is answered as Trenton NJ (83,749), Elbing (Kansas) as Elbląg in Poland, Rutland (North Dakota) as Rutland in Vermont, Lancaster (Kansas) as Lancashire. US city accuracy is 0.571 in English against 0.708 for Arab cities.
- People too: Joseph Aoun (the Lebanese president) is answered as the Lebanese-American university president.

### Cause 3: Arabic names are not recognised
- With the Arabic prompt the model gives no answer at all for 28% of Arab and 26% of US entities (14% and 9% in English).
- Of the birth and founding years gpt-5-mini gets right in English, only 46% (Arab) and 38% (USA) are right in Arabic; 24% and 33% become a different, wrong year, which means it answered about someone else.
- 7% of the gold values of US entities have no Arabic label (1.5% for Arab entities), so some correct Arabic answers can only be matched by the LLM judge.

### Cause 4: weak model settings
- Only two small models were run, both with reasoning switched to "minimal".

What remains after these four is the real knowledge gap.

## 2. Budget

OpenRouter key with a hard limit of $25. Spending is read from the key itself (`python src/budget.py`) and logged in `docs/budget_log.csv`.

## 3. Experiments

