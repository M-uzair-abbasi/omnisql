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

Rebuilding the dataset and retraining the model is out of reach: the authors report 6 days on eight
80 GB A800 GPUs for the 7B model alone. A reproduction does not need that. The authors released the
trained models, the pre-built evaluation prompts and their scoring scripts, so we can check their main
claim (Table 4) directly: run the released **OmniSQL-7B** on the same nine benchmarks, with the same
prompts and the same decoding settings, and score the answers with their own scripts. If our numbers
match theirs, the published results hold up.

The model runs on one GPU through vLLM, an inference engine. For each benchmark question it receives a
prompt containing the database schema (as `CREATE TABLE` statements with two example values per column)
and the question, writes its reasoning, and ends with a SQL query in a code block.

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

*To be filled in after the GPU run, from `results/OmniSQL-7B/RESULTS.md`, which puts the paper's number
and ours side by side for every benchmark.*

## 7. Where our setup differs from the authors'

The scoring scripts and prompts are the authors' own and unchanged. The differences are in how the
model is run, and none of them changes what the model is asked:

- one GPU instead of two;
- a newer version of vLLM (the authors' version does not support current NVIDIA RTX 50-series cards);
- no 42 GB CPU memory reservation, which their script requests but our machine does not have.

Because of the different GPU and software versions, small differences of around one point are expected:
floating-point rounding can flip a handful of answers, and majority voting samples randomly.

## 8. Limitations of the paper worth noting

- **SQLite only.** All training data and all benchmarks use the SQLite dialect. The authors say so
  themselves; performance on PostgreSQL or MySQL is untested.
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
