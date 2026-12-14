# OmniSQL: what the paper does and how we reproduced it

**Paper:** Haoyang Li et al., "OmniSQL: Synthesizing High-quality Text-to-SQL Data at Scale",
Proceedings of the VLDB Endowment 18(11), 2025. arXiv 2503.02240. Renmin University of China and ByteDance.

## 1. The problem

Text-to-SQL means turning a plain-English question ("which supplier had the most late deliveries last
month?") into a SQL query that answers it. Today there are two ways to do it, and both have a catch.
Prompting a large closed model such as GPT-4o works well, but every query costs money, the data leaves
your machine, and you cannot change the model. Fine-tuning a small open model on the public datasets
(Spider and BIRD) is cheap and private, but the model only learns those datasets: the authors show that
Qwen2.5-Coder-7B fine-tuned on Spider and BIRD reaches just 43.8% on ScienceBenchmark and 31.4% on the
medical EHRSQL benchmark, where GPT-4-Turbo gets 59.2% and 43.1% without any fine-tuning. The public
training data is too small and too narrow, and labelling more by hand is too slow.

## 2. What the authors built

Their answer is to have LLMs generate the training data automatically, in four small steps that
open-source models can each handle:

1. **Databases from web tables.** An LLM looks at a real table scraped from the web, invents a
   realistic business scenario behind it, and designs a full relational database (about 10 tables with
   primary and foreign keys). A second pass adds missing columns and keys.
2. **SQL at a chosen difficulty.** The LLM writes queries at one of four levels (simple, moderate,
   complex, highly complex). Queries that fail to run are thrown away, and near-duplicates are removed.
3. **Questions in different styles.** Each SQL query is translated back into English in one of nine
   styles (formal, colloquial, vague, metaphorical, multi-turn conversation, and so on), so the model
   later copes with how real people actually ask. Several candidate questions are generated and the most
   typical one is kept.
4. **Step-by-step reasoning.** For every question/SQL pair, the LLM writes a chain of thought that
   explains how to build the query. Eight candidates are generated, executed, and the answer most of
   them agree on wins. This step also fixes mistakes in the original SQL: when the two disagreed, GPT-4o
   preferred the reasoned version 94% of the time.

The result is **SynSQL-2.5M**: 2,544,390 examples over 16,583 databases, the first text-to-SQL dataset
with over a million examples. A human check of 1,000 samples found 86% fully correct. The authors then
fine-tuned Qwen2.5-Coder on it (plus Spider and BIRD) to get **OmniSQL**, in 7B, 14B and 32B sizes.

## 3. What the paper claims

Across nine benchmarks (standard, domain-specific and robustness tests), OmniSQL-7B averages 61.2%
accuracy with a single answer per question, ahead of GPT-4o (58.9%) and DeepSeek-V3 (59.9%) even though
it is about 100 times smaller than DeepSeek-V3. It wins clearly on the standard benchmarks (87.9% on the
Spider test set, 63.9% on BIRD dev) but is still behind GPT-4o on the hardest unfamiliar ones
(Spider2.0-SQLite and EHRSQL).

## 4. What we did

We had no GPU, so we implemented every part of the paper that does not need one, and replaced the one
part that does (training) with the model the authors released. Training is out of reach anyway: the
authors report 6 days on eight 80 GB A800 GPUs for the 7B model alone.

| Paper part | What we did | Where |
|---|---|---|
| **Data synthesis** (Section 3, the main contribution) | Ran the authors' four-step pipeline end to end with their prompts and filters, Claude as the language model: 30 web tables → 23 databases → 454 SQL queries → 454 questions → **453 finished samples** | `synthesis/pipeline.py` |
| **Dataset statistics** (Tables 2, 3) | Same statistics on our data, next to SynSQL-2.5M, Spider and BIRD | `synthesis_output/mini/DATASET.md` |
| **Quality check** (Section 4.5.1, Figure 3) | The authors' four GPT-4o judging prompts, with Claude Sonnet 5.5 as the judge, on 100 of our samples and 100 BIRD samples | `synthesis/judge.py` |
| **Training** | Not repeated (GPU). We use the trained OmniSQL models the authors released | — |
| **Main results** (Table 4) | Re-scored the answers OmniSQL-7B/14B/32B gave in the authors' own runs (they published every one) with the paper's own scoring scripts, on 8 of the 9 benchmarks | `scripts/import_released.py`, `rescore_released.sh` |
| **Comparison with a frontier model** | Claude Haiku 5.5 and Sonnet 5.5 answered the same 100 random questions per benchmark with the same prompt, scored the same way, next to OmniSQL's answers to those questions | `scripts/run_eval.py --backend claude` |
| **Demo** | A web app: benchmark questions with OmniSQL's and Claude's answers run live, your own questions, our synthetic data | `webapp/` |

We skipped **ScienceBenchmark** in the re-scoring: its database alone is a 4 GB download, too slow on our
connection in the time we had. Every average we report is therefore over the same 8 benchmarks for us and
for the paper.

For each benchmark question the model receives a prompt containing the database schema (as `CREATE TABLE`
statements with two example values per column) and the question, writes its reasoning, and ends with a SQL
query in a code block. The prompts are the pre-built ones the authors released, so Claude gets exactly the
text OmniSQL got.

## 5. How answers are scored

- **Execution accuracy (EX).** The model's query and the reference query are both run on the database.
  The answer counts as correct when they return the same set of rows. This is fairer than comparing the
  SQL text, because many different queries can be correct.
- **Test-suite accuracy (TS).** A stricter version used for three Spider benchmarks: the two queries
  must agree on many variants of the database, which catches queries that are right only by accident.
- **Greedy vs. majority of 8.** Greedy means one deterministic answer per question. Majority means
  generating eight answers with some randomness, running all of them, and keeping the result most of them
  agree on. The paper reports both.

## 6. Our results

Every table is in **`RESULTS_OVERVIEW.md`** (rebuilt from the result files by `scripts/overview.py`).
What they show:

1. **The paper's numbers hold up.** Re-scoring the answers from the authors' own runs with their own
   scripts gives the published Table 4 numbers to within a few tenths of a point (for example BIRD,
   OmniSQL-7B: 63.8 vs 63.9 greedy, 65.9 vs 66.1 majority; EHRSQL 7B greedy: 34.9 vs 34.9), and Spider
   dev, Spider test and Spider-Syn match exactly for all three sizes. We traced the small gaps question by question on
   EHRSQL: queries timing out on our slower 4-core laptop, and a few queries that compare against today's
   date. Spider2.0-SQLite, whose queries are the heaviest, loses 1 to 4 of its 135 questions, consistent
   with the same timeouts (not traced one by one).
2. **The synthesis pipeline works with Claude.** 30 web tables became 23 databases and 453 finished
   samples ($0.04 each), covering all 4 complexity levels and all 9 question styles. Claude builds bigger
   databases than the paper's models (21 tables and 344 columns per database vs 10 and 74) and writes more
   complex SQL (2.4 joins per query vs 1.75), because it follows the "enrich the schema" prompt very
   generously; 8 of 30 enrichment replies even hit the output limit.
3. **The quality finding reproduces.** With the authors' four judging prompts and Claude as the judge, our
   synthetic data is rated above BIRD on 13 of 16 criteria (the paper, with GPT-4o: 15 of 16). It loses on
   normalization (our schemas are huge), unambiguous phrasing (two of the nine styles are vague on purpose)
   and, narrowly, SQL efficiency.
4. **A 7B open model matches a small frontier model; a large one is ahead.** On the same 100 questions
   per benchmark (8 benchmarks), OmniSQL-7B averages 62.5, Claude Haiku 5.5 62.4 and Claude Sonnet 5.5
   71.0 (GPT-4o on the full benchmarks, from the paper: 59.3). OmniSQL-7B still wins Spider dev (85 vs 81
   for Sonnet) and Spider-DK, and beats Haiku clearly on the Spider robustness tests (Syn, Realistic).
   Sonnet's lead comes from the hardest, least familiar benchmarks: Spider2.0-SQLite (31 vs 10) and EHRSQL
   (69 vs 34). That fits the paper's own picture: OmniSQL is strongest on benchmarks like its training data
   and weakest on unfamiliar enterprise and medical databases, while being small enough to run privately on
   one GPU. With 100 questions the margin of error is about ±6-9 points, so only the larger gaps are
   conclusive.

## 7. Where our setup differs from the authors'

The scoring scripts, prompts and filters are the authors' own and unchanged. The differences:

- **Re-scoring, not re-generating.** The SQL we score is the SQL the authors' runs produced. This checks
  their numbers and their scoring, not the model generation itself (that needs a GPU; our code for it is
  ready, `run_all.sh`).
- **A slower computer runs the scorer.** The scorer runs 20 queries at once and counts any query slower
  than 10 seconds as wrong. On our 4-core laptop a few slow queries time out, which costs a few tenths of
  a point; we traced every such case on EHRSQL (see the README).
- **Synthesis with Claude** instead of the paper's open models (Qwen2.5, Llama-3.1, DeepSeek-Coder), at
  Claude's default temperature (1.0, the only one it accepts) instead of 0.8, and at small scale (30 web
  tables instead of 19,935; 20 SQL prompts per database instead of 300).
- **Question selector** uses the same all-mpnet-base-v2 model through ONNX instead of PyTorch.
- **Judge:** Claude Sonnet 5.5 instead of GPT-4o, 100 + 100 samples instead of 1,000 + 1,000, BIRD dev
  instead of BIRD train.
- **ScienceBenchmark** not re-scored (4 GB database).
- **Scored once at the end.** The authors score every benchmark twice and keep the second result (a warm-up,
  so slow first reads do not time out). To finish in time, our last runs (Spider dev, Spider-Syn,
  Spider-Realistic) were scored once; they still match the paper to within 0.2 points.

## 8. Limitations of the paper worth noting

- **SQLite only.** All training data and all benchmarks use the SQLite dialect. The authors say so
  themselves; performance on PostgreSQL or MySQL is untested.
- **Synthetic databases hold only two rows per table.** By design: the model writes the schema with "two
  example data rows" per table, and the builder inserts just those (in our run: 461 of 481 tables have 2
  rows, 19 are empty because the builder silently skips rows whose values do not match the columns). That
  is enough to teach schema-to-SQL translation, but it weakens the execution-based checks: on two rows,
  many different queries (right and wrong) return the same result, often an empty one, so the "same
  result" vote over chain-of-thought answers cannot always tell a correct query from a wrong one. Filling
  the tables with more generated rows would make those checks meaningful; that is a natural extension.
- **The training data is not perfect.** 86% of sampled examples were fully correct, so about one in seven
  teaches the model something slightly wrong.
- **One model, one step.** OmniSQL is compared only as a single model answering in one go. Multi-step
  systems that add schema linking, self-correction and answer selection score higher, and the paper
  leaves them out on purpose.
- **Commonsense questions.** On Spider-DK, which needs everyday knowledge, the 14B and 32B models do
  slightly worse than the models they were fine-tuned from.
- **Hard enterprise queries remain hard.** On Spider2.0-SQLite no model in the paper scores above
  15.6% (GPT-4o and DeepSeek-V3 with majority voting); OmniSQL-7B gets 10.4%.

## 9. Why this matters for our FYP

Our project's natural-language-to-SQL component is built on OmniSQL-7B: our prompt is the paper's
template, word for word. Reproducing the paper first gives us a trusted starting point. Once we know the
model performs as published on its home ground (SQLite), any drop we see on our own PostgreSQL database
can be attributed to the two known differences between our setting and the paper's, rather than to a
broken setup:

1. **Dialect.** The model learned SQLite only, and our database is PostgreSQL. Date functions, casts and
   string matching differ. Closing this gap is the purpose of our planned fine-tune, which can use the
   paper's own synthesis method on PostgreSQL.
2. **No example values in our prompt.** The paper shows the model two example values per column; our
   system deliberately leaves them out, because database rows could contain injected instructions
   (safety rule 9). That is a safety-for-accuracy trade-off we will measure, not assume.
