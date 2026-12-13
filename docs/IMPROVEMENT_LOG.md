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
- 71% of gpt-5-mini's English errors (60% of its Arabic errors) are in list-valued fields (citizenship, occupation, education, positions, industry, type, founders, admin units). There the scorer assumes Wikidata lists every true value, which it does not. On single-valued fields English accuracy is 0.74 (Arab) and 0.73 (USA); on list fields 0.62 and 0.62.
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

### 3.1 Pilots: 20 entities per model, to fix settings and cost before the full runs

Command: `python src/extract.py --model <id> --lang <en|ar> --limit 20 [--effort <level>] --max-tokens 1500`. Cost of all pilots: about $0.60.

The baseline was run with reasoning at "minimal", so every model is run at the lowest reasoning setting it accepts ("recall without deliberation"). What the pilots showed:

| Model (OpenRouter id) | Lowest reasoning accepted | Reasoning tokens per call | Parse failures | Cost, 1,090 entities, EN+AR | Decision |
|---|---|---|---|---|---|
| `openai/gpt-5` | default = minimal | 0 | 0 | about $3.00 | full set |
| `openai/gpt-5-mini` | default = minimal | 0 | 0 | about $0.56 | variants on the full set |
| `anthropic/claude-haiku-5.5` | `none` (thinks by default: 380 tokens per call) | 0 | 0 | about $0.21 | full set |
| `anthropic/claude-sonnet-5.5` | `minimal` (`none` is refused: "Reasoning is mandatory") | 0 | 0 | about $5.30 | 300-entity subset |
| `google/gemini-3.8-flash` | `minimal` (`none` is refused) | 0 | 0 | about $1.30 | full set |
| `google/gemini-4-hydrogen` | `minimal` (`none` is refused) | about 385 | 0 | about $9.00 | 300-entity subset |
| `deepseek/deepseek-v4.1-flash` | `none` | 0 | 0 | about $0.13 | full set |
| `qwen/qwen3.8-flash` | `none` | 0 | 0 | about $0.17 | full set |
| `meta-llama/llama-4-maverick` | no reasoning | 0 | 0 | about $0.32 | full set |
| `mistralai/mistral-large-4-0` | none works: `none` is an error, `minimal` and default both spend about 1,400 reasoning tokens per call and 35 of 40 answers were cut off | 1,400 | 35 of 40 | about $7 | dropped |
| `mistralai/mistral-large-2512` | no reasoning | 0 | 0 | about $0.50 | full set, replaces Mistral Large 4 |

Other findings:
- OpenRouter returns the cost of each call in `usage.cost`; it is stored in every record and summed per run.
- Without `max_tokens`, OpenRouter reserves each open call's maximum possible output against the key's limit and parallel runs fail with HTTP 402. All runs now pass `--max-tokens`.
- Gemini 4 Hydrogen still reasons at "minimal", so it is not strictly "recall without deliberation". This is noted wherever it is compared.
- The pilot files of settings that were not kept are in `data/pilot/` and are not scored.

### 3.2 Extraction: 30 new runs

Command per run: `python src/extract.py --model <id> --lang <en|ar> [--name both|desc] [--effort <level>] [--limit 300] --max-tokens 1500` (3000 for Sonnet and Gemini 4 Hydrogen, 6000 for the reasoning ladder). Total cost $12.59 in the run files ($12.84 on the key including pilots).

| Runs | Entities | Cost |
|---|---|---|
| gpt-5-mini: Arabic + English name (`both`); English and Arabic + description (`desc`) | 1,090 | $0.97 |
| gpt-5-mini: reasoning `low` and `medium`, English and Arabic | 300 | $1.95 |
| gpt-5-mini through OpenRouter, baseline setting (provider check) | 100 | $0.05 |
| gpt-5, English and Arabic | 1,090 | $2.85 |
| claude-haiku-5.5: name only, `both`, `desc` | 1,090 | $0.55 |
| claude-sonnet-5.5, English and Arabic | 300 | $1.41 |
| gemini-3.8-flash, English and Arabic | 1,090 | $1.31 |
| gemini-4-hydrogen, English and Arabic | 300 | $2.42 |
| deepseek-v4.1-flash, qwen3.8-flash, llama-4-maverick, mistral-large-2512 | 1,090 | $1.08 |

Integrity check on every file: one record per entity, no entity failed after retries, at most 4 unparsed answers per file (0.4%), no answer cut off by the token cap.

### 3.3 Calibration of the Wikipedia verifier (before any verdict is used)

Hypothesis: an LLM that reads the entity's Wikipedia article can tell which answers the article supports, and a mechanical check of its quote keeps it honest.
Command: `python src/wiki.py calibrate 40` (verifier `anthropic/claude-haiku-5.5`, 32 calls, $0.03). Output: `results/wp_calibration.csv`.

| Test | Result | Threshold |
|---|---|---|
| Claims that Wikidata confirms come back supported (recall) | 129 of 145 = 0.89 | reported only |
| Claims copied from another entity come back supported (false support) | 3 of 133 = 0.023 | at most 0.03: pass |
| "Supported" verdicts whose quote is really in the article | 132 of 134 = 0.985 | at least 0.95: pass |

- Two of the three "false supports" are true statements that happened to be copied onto an entity they fit (Hashemite University and UC Davis are public universities). The one real error is "Division" for McNeese State University ("founded in 1939 as a division of Louisiana State University"). The real false-support rate is about 1 in 133.
- Recall is lower for Arab entities (0.83) than for US entities (0.94): their articles are shorter. The Wikipedia step can therefore confirm fewer true answers about Arab entities. This is a bias of the second source and is kept in mind when reading its effect by region.

Verdict: pass. Haiku 5.5 is used as the verifier.


### 3.4 Scoring the new runs (name judge)

Command: `python src/ladder.py` (scores every run file with the unchanged `evaluate.score`, then adds the new evaluator levels).

- The name judge (`openai/gpt-5-mini`, same prompt as the baseline) was asked about 27,122 new answer/gold name pairs (17,305 Arabic, 9,817 English). Cost: $1.95. The cache `data/judge_cache.json` grew from 10,111 to 37,233 verdicts. All later scoring is offline.
- `ladder.py` refuses to continue if any pair has no verdict (before this, a failed judge call silently counted as "incorrect"). One pair failed every time: the provider's content filter refuses the call for the answer "صناعة الأفلام" (film industry) against the gold values "electronics industry" and "television". I entered this one verdict by hand as "no match". It is the only hand-entered verdict in the cache: key `industry|صناعة الأفلام|electronics industry|television`.
- Provider check: gpt-5-mini asked through OpenRouter with the baseline settings on 100 entities agrees with the committed direct-OpenAI run. Difference in accuracy (new minus old, 95% interval): English Arab -0.003 (-0.049 to 0.046), English USA -0.018 (-0.055 to 0.017), Arabic Arab -0.063 (-0.131 to 0.006), Arabic USA +0.045 (-0.020 to 0.108). Every interval contains zero, so runs through OpenRouter are comparable with the baseline runs. The Arabic intervals are wide (55 and 45 entities).

### 3.5 Final extra runs (chosen after reading the first tables)

The first tables showed two things worth a full-set run: reasoning effort had by far the largest effect on gpt-5-mini (seen on 300 entities), and Gemini 3.8 Flash was the best model that could be afforded on all entities.

| Runs | Entities | Cost |
|---|---|---|
| gpt-5-mini, reasoning `low`, name only: extended from 300 to all entities, English and Arabic | 1,090 | $1.65 |
| gpt-5-mini, reasoning `low` + description, English and Arabic | 300 | $0.63 |
| gemini-3.8-flash + description, English and Arabic | 1,090 | $1.30 |

All six files: no failed entity, no unparsed answer, no answer cut off. Scoring them needed 1,933 more judge pairs ($0.13).
`openai/gpt-5.6-terra` was not run: the rule was "only if at least $5 remains at the end", and $3.20 remained.

### 3.6 Wikipedia verifier pass

Command: `python src/ladder.py verify` (three passes: all runs, then the six final runs, then 18 calls that had failed with HTTP 402).

- 50,082 distinct claims (answers that were "incorrect" or "unverifiable" after the hierarchy step) were checked against the entity's own English and Arabic Wikipedia articles: 2,472 calls, $3.25.
- Verdicts: 11,579 supported with a quote found in the article (23%), 13,128 contradicted, 25,375 not mentioned. 142 "supported" verdicts were downgraded to "not mentioned" because their quote was not in the article.
- Two entities have no Wikipedia article in either language and were skipped.
- Verdicts are stored in `data/wp_verdicts.json`; scoring is offline from here on.

### 3.7 Round 2: reasoning on Gemini 3.8 Flash (not completed)

Hypothesis: reasoning, the largest effect on gpt-5-mini, also helps the best affordable model. Pilots on 20 entities:

| Setting | Reasoning tokens per call | Cost per call | Result |
|---|---|---|---|
| `low` | 0 | $0.0006 | identical to `minimal`: the model does not reason, so the setting tests nothing |
| `medium` | about 410 | $0.0021 | works; projected $1.30 for 300 entities in two languages |
| `high` | about 670 | $0.0031 | 7 of 20 calls failed |

The `medium` run was started on 300 entities and stopped at 53 (English only): every further call was refused with HTTP 402. The key had $3.01 of its $25 limit left, but the OpenRouter account as a whole had no credit left (`/api/v1/credits`: usage above total credits). The pilot files and the 53 answers are in `data/pilot/` and are not scored. Cost of round 2: $0.19.

Verdict: open. The experiment needs credit on the account; the command is `python src/extract.py --model google/gemini-3.8-flash --lang <en|ar> --effort medium --limit 300 --max-tokens 3000 --concurrency 6`, then `python src/ladder.py verify`.

## 4. Results

38 run files, 291,899 scored items (`results/items_v2.csv`, rebuilt by `python src/ladder.py`, not committed because of its size).
Three evaluator levels are always shown: **old** (the frozen baseline rules), **+hierarchy** (Wikidata ancestors), **+Wikipedia** (also correct if the entity's Wikipedia article supports the answer). Only "incorrect" can become "correct"; `ladder.py` aborts if anything else changes.

### 4.1 Evaluator: the same answers, scored better

Hypothesis: part of the low score is the evaluator's fault (cause 1). Forecast: +2 to 4 points from the hierarchy, +4 to 8 more from Wikipedia.

| Baseline run | Region | Old | + hierarchy | + Wikipedia | Change (95% interval of the Wikipedia step) |
|---|---|---|---|---|---|
| gpt-5-mini, English | Arab | 0.668 | 0.682 | 0.775 | +0.093 (0.082 to 0.104) |
| gpt-5-mini, English | USA | 0.657 | 0.672 | 0.765 | +0.094 (0.082 to 0.105) |
| gpt-5-mini, Arabic | Arab | 0.632 | 0.637 | 0.697 | +0.060 (0.048 to 0.071) |
| gpt-5-mini, Arabic | USA | 0.511 | 0.515 | 0.560 | +0.045 (0.037 to 0.054) |
| gpt-5-nano, English | Arab | 0.559 | 0.574 | 0.643 | +0.069 (0.058 to 0.080) |
| gpt-5-nano, English | USA | 0.563 | 0.579 | 0.653 | +0.074 (0.064 to 0.085) |
| gpt-5-nano, Arabic | Arab | 0.524 | 0.528 | 0.572 | +0.044 (0.033 to 0.054) |
| gpt-5-nano, Arabic | USA | 0.304 | 0.312 | 0.336 | +0.024 (0.017 to 0.031) |

Hierarchy step (no API cost, `src/hier.py`):
- 249 verdicts changed in the four baseline runs: 185 superclass ("university" for "private university"), 50 place ancestor ("Alaska" for "Yukon-Koyukuk Census Area"), 14 parent school ("Harvard University" for "Harvard Law School").
- Gain +0.4 to +1.6 points, below the forecast of +2 to 4. The first version of the rules gave 337 changes, but a review found false matches ("New York City" matching the state, "University of California, Berkeley" matching the UC system, generic superclasses) and the rules were tightened.
- Diagnostic promised in the plan: the old rule that accepts an answer when a trailing comma segment matches the gold parent ("…, California") accounts for only 59 of about 2,900 English name matches of gpt-5-mini (2%). It was left unchanged.

Wikipedia step (`src/wiki.py`):
- 1,474 verdicts changed from incorrect to correct in the four baseline runs. For gpt-5-mini the gain is above the forecast in English (+9 points) and inside it in Arabic (+4.5 to 6).
- The changes are concentrated where Wikidata lists are incomplete. For gpt-5-mini: 72% of "incorrect" organization types became correct, 62% of industries, 36% of positions, 30% of occupations; but only 4% of schools, 3% of birthplaces, 3% of birth years and 0% of death years.
- The step lifts English more than Arabic answers, and by region about equally in English. The verifier's recall is lower for Arab entities (calibration: 0.83 against 0.94) because their articles are shorter (median English article of a low-popularity entity: about 1,000 characters for Arab, 3,500 for US entities).
- Extended accuracy (`acc_ext`, never the headline): of the baseline answers that Wikidata cannot check at all, Wikipedia supports 1,767 and contradicts 208. Counting them moves accuracy by +1.4 to +2.6 points more.

Hand audit of the changed verdicts (labelled by Claude; a teammate should confirm): `results/audit_v2_sample.csv` (100 changes of gpt-5-mini, balanced over reasons) and `results/audit_v2_wikipedia_extra.csv` (64 more Wikipedia changes). `y` = the new "correct" verdict is right, `u` = arguable, `n` = wrong.

| Reason for the change | Checked | Right | Arguable | Wrong |
|---|---|---|---|---|
| Place ancestor | 26 | 26 | 0 | 0 |
| Superclass | 31 | 29 | 1 | 1 |
| Parent school | 7 | 6 | 0 | 1 |
| Wikipedia, English answers | 50 | 44 | 4 | 2 |
| Wikipedia, Arabic answers | 50 | 34 | 14 | 2 |

- Wrong Wikipedia changes (4 of 100): a country given for a place of birth or death (twice), "Indiana County" accepted for "Indian River County", "Engineering" as the industry of Autodesk.
- Arguable ones (18 of 100) are statements the article supports but that stretch the field: "research" as the industry of a university, a side activity as an occupation ("writer" for a musician who wrote columns, "military" for a historian with brief navy service), "billionaire" as an occupation.
- Reading: the "+ Wikipedia" column is an upper reading. Counting only the clearly right changes (88% in English, 68% in Arabic) gives a lower reading for gpt-5-mini of 0.764 / 0.754 (English, Arab / USA) and 0.678 / 0.546 (Arabic). The truth for this evaluator level lies between the two.

Verdict: cause 1 is confirmed. About 10 to 11 points of the English baseline gap and 4 to 6 points of the Arabic one were the evaluator, almost all of it from incomplete Wikidata lists, not from the place hierarchy.

### 4.2 Prompt: what the name alone hides

Hypotheses: Arabic names are not recognised (cause 3), and a name alone is ambiguous (cause 2).
Differences are paired over entities (same entities, same model, bootstrap 95% interval), at the "+ Wikipedia" level. "Safe fields" excludes every field the description gives away (citizenship and occupation for people; country and administrative unit for cities; country, type and industry for organizations; plus any field whose gold value or year appears in the description).

| gpt-5-mini, change against its name-only run | Arab, all fields | USA, all fields | Arab, safe fields | USA, safe fields |
|---|---|---|---|---|
| Arabic + English name | +0.095 (0.068 to 0.123) | +0.170 (0.140 to 0.198) | +0.096 (0.050 to 0.136) | +0.166 (0.125 to 0.202) |
| Arabic + English name + description | +0.113 (0.085 to 0.140) | +0.235 (0.208 to 0.266) | +0.065 (0.019 to 0.105) | +0.204 (0.168 to 0.242) |
| English + description | +0.032 (0.016 to 0.048) | +0.046 (0.030 to 0.065) | -0.020 (-0.047 to 0.007) | +0.025 (-0.001 to 0.053) |

- Arabic + English name: the share of fields left unanswered falls from 29% to 14% (Arab) and 25% to 9% (USA). Cause 3 is confirmed, and it hurts US entities most: their names are transliterations.
- English + description: on the safe fields the effect is zero for Arab entities and small for US entities. Most of the "all fields" gain is the description giving the answer away, so it is not counted as knowledge.
- The ambiguity is real but narrow: it is the US cities. gpt-5-mini's English accuracy on US cities rises from 0.571 to 0.873 with the description (old evaluator), and from 0.493 to 0.782 on population, coordinates and founding year, which the description does not contain. Arab cities do not move (0.708 to 0.712). For Gemini 3.8 Flash, US cities go from 0.650 to 0.971.
- The same pattern holds for the other two models tested: Claude Haiku 5.5 (Arabic + English name: +0.059 Arab, +0.200 USA) and Gemini 3.8 Flash (description, safe fields: +0.013 Arab and +0.069 USA in English, +0.035 and +0.138 in Arabic).

Verdict: cause 3 confirmed (large, mostly US entities in Arabic). Cause 2 confirmed only for US cities; elsewhere the description mostly leaks the answer.

### 4.3 Reasoning effort: the largest single effect

Hypothesis: `reasoning_effort="minimal"` holds the score down (cause 4). Forecast: "a few points". The forecast was wrong by a wide margin.

gpt-5-mini, name-only prompt, all 1,090 entities, old evaluator / + Wikipedia:

| Reasoning | English, Arab | English, USA | Arabic, Arab | Arabic, USA |
|---|---|---|---|---|
| minimal (baseline) | 0.668 / 0.775 | 0.657 / 0.765 | 0.632 / 0.697 | 0.511 / 0.560 |
| low | 0.800 / 0.936 | 0.775 / 0.913 | 0.856 / 0.954 | 0.822 / 0.903 |
| medium (300 entities) | 0.797 / 0.949 | 0.771 / 0.920 | 0.868 / 0.966 | 0.814 / 0.914 |

Paired change minimal → low at the "+ Wikipedia" level: English +0.161 (0.144 to 0.179) Arab and +0.148 (0.132 to 0.168) USA; Arabic +0.257 (0.229 to 0.285) Arab and +0.342 (0.309 to 0.377) USA. Medium adds nothing over low.

Why it rises (counts of scored answers, old evaluator, all entities):

| | Correct | Incorrect | Left empty |
|---|---|---|---|
| English, Arab: minimal → low | 2,023 → 1,935 | 1,005 → 485 | 437 → 900 |
| English, USA: minimal → low | 2,732 → 2,766 | 1,428 → 804 | 289 → 776 |
| Arabic, Arab: minimal → low | 1,293 → 1,430 | 754 → 240 | 1,006 → 1,314 |
| Arabic, USA: minimal → low | 1,409 → 2,182 | 1,350 → 473 | 1,058 → 1,188 |

- In English the model does not know more: the number of correct answers is unchanged. It stops guessing: about half of the wrong answers become empty answers. Accuracy rises, coverage does not (0.557 → 0.515 Arab, 0.547 → 0.544 USA).
- In Arabic it also knows more: correct answers about US entities rise by 55% (coverage 0.274 → 0.429). A little reasoning is enough to work out which entity a transliterated name refers to.
- So the baseline's low accuracy was largely guessing under "minimal" reasoning, not missing knowledge. This matters for the project's question: the number of facts the model can produce about the Arab world barely changes; the number of false ones halves.

Verdict: cause 4 confirmed and much larger than forecast.

### 4.4 Models

Name-only prompt, each model at its lowest reasoning setting. Old evaluator / + Wikipedia. Sonnet 5.5 and Gemini 4 Hydrogen were run on the first 300 entities only (cost); `results/ladder_models.csv` also has every model on those same 300.

| Model | Entities | English, Arab | English, USA | Arabic, Arab | Arabic, USA |
|---|---|---|---|---|---|
| gemini-4-hydrogen | 300 | 0.860 / 0.959 | 0.821 / 0.904 | 0.865 / 0.952 | 0.818 / 0.875 |
| gemini-3.8-flash | 1,090 | 0.819 / 0.920 | 0.809 / 0.900 | 0.826 / 0.904 | 0.801 / 0.849 |
| claude-sonnet-5.5 | 300 | 0.760 / 0.893 | 0.714 / 0.840 | 0.789 / 0.888 | 0.760 / 0.837 |
| gpt-5 | 1,090 | 0.744 / 0.872 | 0.756 / 0.879 | 0.751 / 0.853 | 0.736 / 0.811 |
| mistral-large-2512 | 1,090 | 0.747 / 0.846 | 0.768 / 0.873 | 0.635 / 0.702 | 0.673 / 0.736 |
| deepseek-v4.1-flash | 1,090 | 0.739 / 0.826 | 0.749 / 0.835 | 0.615 / 0.679 | 0.480 / 0.520 |
| llama-4-maverick | 1,090 | 0.744 / 0.808 | 0.764 / 0.836 | 0.645 / 0.686 | 0.598 / 0.633 |
| gpt-5-mini (baseline) | 1,090 | 0.668 / 0.775 | 0.657 / 0.765 | 0.632 / 0.697 | 0.511 / 0.560 |
| qwen3.8-flash | 1,090 | 0.648 / 0.731 | 0.653 / 0.737 | 0.621 / 0.692 | 0.500 / 0.544 |
| claude-haiku-5.5 | 1,090 | 0.637 / 0.715 | 0.675 / 0.766 | 0.632 / 0.698 | 0.514 / 0.562 |
| gpt-5-nano (baseline) | 1,090 | 0.559 / 0.643 | 0.563 / 0.653 | 0.524 / 0.572 | 0.304 / 0.336 |

- Model choice moves the score by 30 points in English and 50 in Arabic (US entities). gpt-5-nano is the weakest of the eleven and gpt-5-mini is among the weakest four.
- Coverage (share of Wikidata facts reproduced, + hierarchy level) for all entities: gemini-3.8-flash 0.75 / 0.72 in English and 0.74 / 0.66 in Arabic, against gpt-5-mini 0.56 / 0.55 and 0.35 / 0.27.
- Arab against USA, English prompt, old evaluator: the two columns are within 4 points of each other for every model except Sonnet and Gemini 4 Hydrogen, which score 4 to 5 points higher on Arab entities. No model shows a large deficit on Arab-world entities. The US sample contains many obscure small towns, so this is a statement about these two samples, not about the two regions.
- Arabic against English: seven models (gpt-5-nano, gpt-5-mini, Haiku, Qwen, DeepSeek, Llama, Mistral) lose 9 to 27 points on US entities when asked in Arabic. Both Geminis, Sonnet and gpt-5 lose at most 2.
- Gemini 4 Hydrogen still reasons at "minimal" (about 385 tokens per call), so it is not strictly comparable with models that do not reason.

Best measured configurations:

| Configuration | Entities | English, Arab | English, USA | Arabic, Arab | Arabic, USA |
|---|---|---|---|---|---|
| gemini-3.8-flash + description | 1,090 | 0.839 / 0.940 | 0.865 / 0.959 | 0.869 / 0.949 | 0.916 / 0.965 |
| gpt-5-mini, reasoning low + description | 300 | 0.814 / 0.952 | 0.832 / 0.952 | 0.875 / 0.970 | 0.858 / 0.961 |

The description gives some answers away (4.2), so these are best-case figures, not the fair comparison.

### 4.5 Voted graph (11 models, the 300 entities every model answered)

A triple is kept when at least k models give it. Precision / coverage at the "+ Wikipedia" level:

| Graph | English | Arabic |
|---|---|---|
| gpt-5-mini alone | 0.753 / 0.556 | 0.618 / 0.301 |
| 2 or more models agree | 0.780 / 0.786 | 0.752 / 0.746 |
| 3 or more | 0.843 / 0.740 | 0.849 / 0.664 |
| 5 or more | 0.901 / 0.655 | 0.916 / 0.519 |
| 8 or more | 0.941 / 0.502 | 0.969 / 0.307 |

Agreement between models is a usable confidence signal: a graph of triples that 3 models agree on is both more precise and more complete than gpt-5-mini's own graph, in both languages.

### 4.6 English against Arabic: accuracy hides the gap

Question raised after round 1: the English prompt should do much better than the Arabic one, yet the accuracy columns above are close, and at reasoning "low" Arabic is even ahead (0.954 against 0.936 for Arab entities).

Cause: accuracy is computed over answered fields only. In Arabic the models leave many more fields empty and answer mostly the entities they recognise, so Arabic accuracy is measured on an easier subset. The fix is a score in which an empty answer is a miss: for every asked field that has a Wikidata value, the answer is **right** (at least one correct value), **wrong**, or **empty** (`field_outcome` in `src/ladder.py`; table `results/ladder_language.csv`; no API cost).

Name-only prompt, same entities in both languages, "+ Wikipedia" evaluator, share of asked fields right:

| Model | Entities | English | Arabic | English minus Arabic (95% interval) |
|---|---|---|---|---|
| gpt-5-mini (baseline) | 1,090 | 0.702 | 0.399 | +0.303 (0.282 to 0.325) |
| gpt-5-nano (baseline) | 1,090 | 0.503 | 0.255 | +0.248 (0.224 to 0.270) |
| claude-haiku-5.5 | 1,090 | 0.619 | 0.393 | +0.226 (0.206 to 0.245) |
| deepseek-v4.1-flash | 1,090 | 0.758 | 0.534 | +0.224 (0.203 to 0.243) |
| qwen3.8-flash | 1,090 | 0.621 | 0.410 | +0.211 (0.189 to 0.231) |
| gpt-5-mini, reasoning low | 1,090 | 0.663 | 0.510 | +0.153 (0.133 to 0.172) |
| llama-4-maverick | 1,090 | 0.778 | 0.633 | +0.144 (0.126 to 0.163) |
| claude-sonnet-5.5 | 300 | 0.746 | 0.621 | +0.125 (0.089 to 0.161) |
| mistral-large-2512 | 1,090 | 0.807 | 0.687 | +0.120 (0.103 to 0.137) |
| gpt-5 | 1,090 | 0.786 | 0.675 | +0.110 (0.092 to 0.131) |
| gemini-4-hydrogen | 300 | 0.878 | 0.829 | +0.049 (0.026 to 0.074) |
| gemini-3.8-flash | 1,090 | 0.906 | 0.860 | +0.046 (0.034 to 0.059) |

- English is ahead for every model, by 11 to 30 points for nine of the eleven. The exception is Gemini: 5 points. The gap shrinks as the model gets stronger; it is a property of the model, not of Arabic as such.
- The gap is larger for US entities than for Arab entities in every model (gpt-5-mini: +35 against +25 points; Gemini 3.8 Flash: +7 against +2).
- It is not only empty answers. Of the fields gpt-5-mini gets right in English, the Arabic prompt gets 59% right, 16% wrong and leaves 25% empty for Arab entities (49%, 24%, 27% for US entities). On the fields it answers in both languages its accuracy is 0.898 in English against 0.737 in Arabic (Arab) and 0.857 against 0.590 (USA).
- The gap is mostly name recognition. When the Arabic prompt also gives the English name, gpt-5-mini's gap falls from 30 points to 6 (Haiku: 23 to 3). With the description as well, Gemini 3.8 Flash shows no gap (0.956 against 0.952).

Is the Arabic side over-credited? The LLM name judge decides 36% of gpt-5-mini's "correct" name answers in Arabic and 22% in English. Hand check of 60 judge-accepted answers per language (`results/audit_judge_lang.csv`, labelled by Claude, to be confirmed by a teammate):

| Language | Checked | Right | Arguable | Wrong |
|---|---|---|---|---|
| English | 60 | 58 | 1 | 1 |
| Arabic | 60 | 46 | 2 | 12 |

- The judge accepts wrong Arabic answers ten times as often (20%, the same in both regions; with 60 items the interval is roughly 12% to 32%). Examples: "rapper" accepted for a rai singer, "publishing company" for a pharmaceutical company, a wrong founder's name, a wrong village for a birthplace.
- Effect on gpt-5-mini if those are removed: Arabic accuracy falls by about 3.5 points (old evaluator: 0.632 → 0.599 Arab, 0.511 → 0.475 USA), the Arabic share of fields right by 1 to 1.5 points; English moves by 0.2. This bias was already in the progress report's numbers.
- No scoring rule was changed because of this audit. It is reported as a measured bias: every Arabic number in this log is slightly too high, and the true English–Arabic gap is a little larger than the table shows.

Verdict: the expectation is confirmed for nine of eleven models once empty answers count as misses, and it is not confirmed for the two Gemini models, where the gap is 5 points.

## 5. Why the scores were low, and why they went up

gpt-5-mini, all 1,090 entities (last row: 300). Old evaluator / + Wikipedia.

| Step | English, Arab | English, USA | Arabic, Arab | Arabic, USA |
|---|---|---|---|---|
| Baseline in the progress report | 0.668 | 0.657 | 0.632 | 0.511 |
| Same answers, evaluator fixed (4.1) | 0.775 | 0.765 | 0.697 | 0.560 |
| + English name in the Arabic prompt (4.2) | | | 0.706 / 0.791 | 0.658 / 0.730 |
| + description (4.2, partly leaked) | 0.697 / 0.807 | 0.709 / 0.812 | 0.731 / 0.810 | 0.718 / 0.796 |
| Reasoning "low" instead of "minimal", name only (4.3) | 0.800 / 0.936 | 0.775 / 0.913 | 0.856 / 0.954 | 0.822 / 0.903 |
| Reasoning "low" + description (300 entities) | 0.814 / 0.952 | 0.832 / 0.952 | 0.875 / 0.970 | 0.858 / 0.961 |

The same steps as shares of asked fields right / wrong / empty ("+ Wikipedia" evaluator), which is the fairer view because an empty answer counts as a miss:

| Step | English, Arab | English, USA | Arabic, Arab | Arabic, USA |
|---|---|---|---|---|
| Baseline answers | 0.68 / 0.15 / 0.17 | 0.72 / 0.18 / 0.10 | 0.44 / 0.17 / 0.40 | 0.37 / 0.28 / 0.36 |
| + English name in the Arabic prompt | | | 0.64 / 0.14 / 0.22 | 0.65 / 0.22 / 0.13 |
| + description (partly leaked) | 0.78 / 0.15 / 0.07 | 0.83 / 0.15 / 0.02 | 0.73 / 0.14 / 0.13 | 0.76 / 0.17 / 0.07 |
| Reasoning "low", name only | 0.62 / 0.02 / 0.36 | 0.70 / 0.04 / 0.26 | 0.46 / 0.02 / 0.52 | 0.55 / 0.05 / 0.40 |
| Reasoning "low" + description (300 entities) | 0.73 / 0.02 / 0.25 | 0.76 / 0.02 / 0.22 | 0.68 / 0.01 / 0.31 | 0.75 / 0.02 / 0.24 |
| For comparison: gemini-3.8-flash, name only | 0.91 / 0.05 / 0.04 | 0.90 / 0.08 / 0.02 | 0.89 / 0.08 / 0.03 | 0.84 / 0.14 / 0.02 |
| gemini-3.8-flash + description | 0.93 / 0.04 / 0.03 | 0.98 / 0.02 / 0.01 | 0.94 / 0.04 / 0.03 | 0.97 / 0.02 / 0.01 |

Read with the accuracy table above: reasoning "low" removes almost all wrong answers (15% → 2%) but does not add right ones in English (0.68 → 0.62 for Arab entities); it only adds right ones in Arabic. What raises the number of right answers is a prompt that identifies the entity and a stronger model.

Attribution (`results/waterfall.csv`). Every (entity, field) that gpt-5-mini's baseline did not get right, wrong or empty, is assigned to the first step in this order that makes it right: hierarchy, Wikipedia, English name (Arabic only), description, more reasoning, any other model. A field with several values counts as right if one value is right, which is why the evaluator steps look smaller here than in 4.1.

| First step that fixes it | English, Arab | English, USA | Arabic, Arab | Arabic, USA |
|---|---|---|---|---|
| Baseline pairs not right | 866 | 901 | 1,473 | 1,910 |
| Evaluator: hierarchy | 1% | 1% | 0.4% | 0.4% |
| Evaluator: Wikipedia | 6% | 7% | 3% | 2% |
| English name in the Arabic prompt | | | 39% | 47% |
| Description, field not given away | 15% | 23% | 8% | 11% |
| Description, field given away (not knowledge) | 25% | 25% | 13% | 10% |
| More reasoning | 5% | 7% | 2% | 6% |
| Another model gets it right | 39% | 29% | 27% | 14% |
| No model, no step | 10% | 9% | 8% | 9% |

In one paragraph: the scores were low because (1) the evaluator counted true answers as wrong wherever Wikidata's lists are incomplete (about 10 points in English); (2) the model was run with reasoning at "minimal", which makes it guess instead of leaving a field empty (12 to 31 points); (3) Arabic names, above all transliterated US names, were not recognised (10 to 17 points in Arabic); (4) US small towns share names with famous places (30 points on US cities, little elsewhere); and (5) the two models tested were among the weakest. What is left when all of this is removed, about 9% of the baseline's misses that no model and no step gets right, plus the 14 to 39% that only another model gets right, is the real knowledge gap of gpt-5-mini.

## 6. Limitations (read before quoting a number)

- "+ Wikipedia" depends on an LLM verifier. In the hand audit 78% of its changes are clearly right, 18% arguable and 4% wrong, and it is weaker on Arabic answers (68% clearly right). Section 4.1 gives a lower reading. The audit labels are Claude's and have not yet been confirmed by a second person.
- Wikipedia is not independent of the models (they were trained on it) or of Wikidata. "Supported by Wikipedia" means "the model repeats something its Wikipedia article says", which is the right test for an incomplete Wikidata list but not proof of truth (one sampled case: Arabic Wikipedia says Riyadh, English Wikipedia and Wikidata say Jeddah).
- Wikipedia evidence is richer for US entities and in English, so the Wikipedia step under-credits Arab entities and Arabic answers.
- Higher accuracy from reasoning is mostly fewer wrong answers, not more right ones (4.3). Always read accuracy with coverage or with the right / wrong / empty shares (4.6, 5).
- Accuracy must not be used to compare English with Arabic: it ignores empty answers (4.6).
- The name judge accepts about 20% wrong Arabic answers against 2% in English (4.6), so Arabic numbers are slightly too high (about 3.5 accuracy points for gpt-5-mini). Not corrected in the tables.
- The description prompt gives some answers away. Use the "safe fields" columns for claims about knowledge.
- Sonnet 5.5, Gemini 4 Hydrogen, reasoning "medium" and "low + description" cover 300 entities; their intervals are wider.
- Known leftovers in the hierarchy step: about 3% of its changes are wrong (2 of 64 sampled), for example a wrong campus of the right university.
- Not addressed: near-miss places (Los Angeles for Beverly Hills), years off by one, wrong values in Wikidata itself, coordinates (Wikipedia text has none).
- One judge verdict was entered by hand (3.4).
- No new seed entities were added: all gains are on the same 1,090 entities, so before and after are comparable.

## 7. Budget reconciliation

| Step | Cost |
|---|---|
| Pilots and 30 extraction runs (3.1, 3.2) | $12.84 |
| Verifier calibration (3.3) and name judge for those runs (3.4) | $1.98 |
| Refused judge call, retries | $0.02 |
| Six final runs (3.5) | $3.58 |
| Name judge for the six final runs | $0.13 |
| Wikipedia verifier, all passes (3.6) | $3.25 |
| Round 2: Gemini 3.8 Flash reasoning pilots and the stopped run (3.7) | $0.19 |
| **Total read from the key** | **$21.99 of $25.00** |

The plan estimated $20.80. `docs/budget_log.csv` has the key's usage after every step. The key shows $3.01 unused, but it cannot be spent: the OpenRouter account itself is out of credit (3.7).

## 8. Reproducing

Offline, no key needed (the raw answers, judge cache, hierarchy and verifier verdicts are committed):

```bash
python -m pytest tests -q     # 49 tests: baseline reproduces, frozen files unchanged, matching, prompts, hierarchy, verifier, ladder
python src/ladder.py          # rebuilds results/items_v2.csv, ladder_*.csv (incl. ladder_language.csv), waterfall.csv; aborts if the baseline does not reproduce
```

`python src/models_eval.py` still runs with the new files present. Its committed output tables (`results/models_*.csv`, `results/ensemble_*.csv`, `results/kg_ensemble.csv`) were left as in the progress report; the `ladder_*` tables replace them for the new runs.
