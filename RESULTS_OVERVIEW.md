# OmniSQL (arXiv 2503.02240): everything we ran, in one page

FYP reproduction without a GPU. Details and how to rerun: `README.md`; plain-language explanation: `docs/EXPLANATION.md`. ScienceBenchmark is left out (its database is a 4 GB download), so averages are over the same 8 benchmarks for the paper and for us.

## 1. The paper's main results (Table 4), re-scored

The answers OmniSQL gave in the authors' own runs (they published all of them), scored again on our machine with the paper's own scripts. Cell: paper → **ours** (difference).

Each cell: paper → **ours** (Δ = ours − paper). Accuracy in %. TS (test-suite accuracy) for
Spider dev, Spider-Syn and Spider-Realistic, EX (execution accuracy) elsewhere, as in the paper.

- **OmniSQL-7B** (`OmniSQL-7B-released`): the authors' released SQL, re-scored by us with the official scripts
- **OmniSQL-14B** (`OmniSQL-14B-released`): the authors' released SQL, re-scored by us with the official scripts
- **OmniSQL-32B** (`OmniSQL-32B-released`): the authors' released SQL, re-scored by us with the official scripts

## Greedy

| Benchmark | Metric | OmniSQL-7B | OmniSQL-14B | OmniSQL-32B |
|---|---|---:|---:|---:|
| Spider (dev) | TS | 81.2 → **81.2** (+0.0) | 81.4 → **81.4** (+0.0) | 80.9 → **80.9** (+0.0) |
| Spider (test) | EX | 87.9 → **87.9** (+0.0) | 88.3 → **88.3** (+0.0) | 87.6 → **87.6** (+0.0) |
| BIRD (dev) | EX | 63.9 → **63.8** (-0.1) | 64.2 → **64.0** (-0.2) | 64.5 → **63.4** (-1.1) |
| Spider2.0-SQLite | EX | 10.4 → **9.6** (-0.8) | 10.4 → **8.2** (-2.2) | 11.9 → **11.1** (-0.8) |
| ScienceBenchmark | EX | 50.2 → — | 56.9 → — | 57.2 → — |
| EHRSQL | EX | 34.9 → **34.9** (+0.0) | 39.9 → **39.5** (-0.4) | 42.4 → **42.1** (-0.3) |
| Spider-DK | EX | 76.1 → **76.3** (+0.2) | 72.9 → **72.9** (+0.0) | 76.1 → **76.1** (+0.0) |
| Spider-Syn | TS | 69.7 → **69.7** (+0.0) | 69.0 → **69.0** (+0.0) | 69.7 → **69.7** (+0.0) |
| Spider-Realistic | TS | 76.2 → **76.2** (+0.0) | 76.4 → **76.4** (+0.0) | 78.1 → **78.1** (+0.0) |
| **Average (9)** | | 61.2 → — | 62.2 → — | 63.2 → — |
| **Average of the scored benchmarks** (paper over the same ones) | | 62.5 → **62.5** (-0.1) [8 scored] | 62.8 → **62.4** (-0.4) [8 scored] | 63.9 → **63.6** (-0.3) [8 scored] |

## Majority of 8

| Benchmark | Metric | OmniSQL-7B | OmniSQL-14B | OmniSQL-32B |
|---|---|---:|---:|---:|
| Spider (dev) | TS | 81.6 → **81.6** (+0.0) | 82.0 → **82.0** (+0.0) | 80.9 → **80.9** (+0.0) |
| Spider (test) | EX | 88.9 → **88.9** (+0.0) | 88.3 → **88.3** (+0.0) | 89.8 → **89.8** (+0.0) |
| BIRD (dev) | EX | 66.1 → **65.9** (-0.2) | 65.9 → **65.8** (-0.1) | 67.0 → **65.7** (-1.3) |
| Spider2.0-SQLite | EX | 10.4 → **8.2** (-2.2) | 13.3 → **11.8** (-1.5) | 13.3 → **10.4** (-2.9) |
| ScienceBenchmark | EX | 55.9 → — | 56.9 → — | 58.5 → — |
| EHRSQL | EX | 40.0 → **39.9** (-0.1) | 43.6 → **43.6** (+0.0) | 46.8 → **46.7** (-0.1) |
| Spider-DK | EX | 77.8 → **77.8** (+0.0) | 74.8 → **74.4** (-0.4) | 77.6 → **77.8** (+0.2) |
| Spider-Syn | TS | 69.6 → **69.6** (+0.0) | 72.0 → **72.0** (+0.0) | 72.1 → **72.1** (+0.0) |
| Spider-Realistic | TS | 78.0 → **78.1** (+0.1) | 78.5 → **78.5** (+0.0) | 77.2 → **77.4** (+0.2) |
| **Average (9)** | | 63.1 → — | 63.9 → — | 64.8 → — |
| **Average of the scored benchmarks** (paper over the same ones) | | 64.0 → **63.7** (-0.3) [8 scored] | 64.8 → **64.6** (-0.2) [8 scored] | 65.6 → **65.1** (-0.5) [8 scored] |

## 2. Same questions: OmniSQL vs Claude

100 random questions per benchmark (the same ones for every model), the same prompt, the same scoring.

Every column answers the same 100 random questions per benchmark (seed 42), and every answer is scored by the paper's own scripts. TS for Spider dev / Syn / Realistic, EX elsewhere, as in the paper. The ± is the 95% margin of error from sampling. The last column is GPT-4o on the *full* benchmark, from the paper, for reference.

| Benchmark | Metric | OmniSQL-7B (authors' answers) | OmniSQL-32B (authors' answers) | claude-haiku-5-5 | claude-sonnet-5-5 | GPT-4o (paper) |
|---|---|---:|---:|---:|---:|---:|
| Spider (dev) | TS | 85.0 ±6.7 | 84.0 ±6.8 | 76.0 ±8.0 | 81.0 ±7.3 | 70.9 |
| Spider (test) | EX | 89.0 ±6.0 | 89.0 ±6.0 | 88.0 ±6.2 | 92.0 ±5.2 | 83.2 |
| BIRD (dev) | EX | 61.0 ±9.2 | 65.0 ±9.0 | 66.0 ±9.0 | 68.0 ±8.8 | 61.9 |
| Spider2.0-SQLite | EX | 10.0 ±3.0 | 10.0 ±3.0 | 23.0 ±4.2 | 31.0 ±4.6 | 14.8 |
| ScienceBenchmark | EX | — | — | — | — | 55.5 |
| EHRSQL | EX | 34.0 ±8.8 | 39.0 ±9.1 | 51.0 ±9.3 | 69.0 ±8.6 | 44.9 |
| Spider-DK | EX | 77.0 ±7.4 | 74.0 ±7.8 | 71.0 ±8.0 | 75.0 ±7.7 | 72.9 |
| Spider-Syn | TS | 69.0 ±8.6 | 69.0 ±8.6 | 64.0 ±8.9 | 73.0 ±8.3 | 59.6 |
| Spider-Realistic | TS | 75.0 ±7.6 | 79.0 ±7.2 | 60.0 ±8.6 | 79.0 ±7.2 | 66.5 |
| **Average of the 8 benchmarks scored by all** | | **62.5** | **63.6** | **62.4** | **71.0** | 59.3 |

## 3. Our synthetic dataset (paper Section 3, Tables 2 and 3)

The paper's four-step pipeline with its own prompts and filters, Claude as the language model.

### What survived each step

| Step | Count |
|---|---:|
| web tables sampled from the authors' 19,935 | 30 |
| 1. schemas the model produced in the expected format | 30 |
| 1. schemas enriched with more columns | 24 |
| 1. SQLite databases the authors' builder created | 23 |
| 2. SQL prompts (complexity, values, functions, column count) | 460 |
| 2. replies with a SQL query | 460 |
| 2. ... that are SELECT queries | 460 |
| 2. ... that SQLite can plan (no syntax/schema error) | 455 |
| 2. ... that run within 2 seconds | 454 |
| 2. ... with a template not seen before | 454 |
| 3. candidate questions requested | 3,632 |
| 3. candidates in the expected format | 3,630 |
| 3. question/SQL pairs (one chosen per query) | 454 |
| 4. pairs dropped: fewer than 3 runnable chain-of-thought solutions | 1 |
| 4. pairs dropped: winning solution had no SQL | 0 |
| 4. **final samples** <database, question, SQL, chain of thought> | 453 |

### Databases (paper Table 2)

| Dataset | # DB | Tables/DB | Columns/DB | Primary keys/DB | Foreign keys/DB |
|---|---:|---:|---:|---:|---:|
| Spider (paper) | 200 | 5.11 | 26.82 | 4.70 | 4.79 |
| BIRD (train+dev) (paper) | 95 | 7.64 | 54.56 | 6.71 | 6.58 |
| SynSQL-2.5M, before enhancement (paper) | 16,583 | 9.15 | 44.47 | 9.15 | 8.56 |
| SynSQL-2.5M (paper) | 16,583 | 10.15 | 74.07 | 10.14 | 9.61 |
| **Ours, before enhancement** (schema JSON) | 30 | 9.70 | 119.07 | 9.70 | 14.73 |
| **Ours** (built databases) | 23 | 20.91 | 344.48 | 20.91 | 46.87 |

### SQL queries in the final samples (paper Table 3)

| Dataset | Tables per SQL | Joins per SQL | Functions per SQL | Tokens per SQL |
|---|---:|---:|---:|---:|
| Spider (paper) | 1.52 | 0.48 | 0.51 | 14.85 |
| BIRD (train+dev) (paper) | 1.98 | 0.94 | 0.67 | 24.75 |
| SynSQL-2.5M (paper) | 4.00 | 1.75 | 1.49 | 57.05 |
| **Ours** (453 queries) | 3.08 | 2.42 | 5.37 | 110.34 |

| Share of queries using... | SynSQL-2.5M (paper) | Ours |
|---|---:|---:|
| aggregation | 74.6% | 89.2% |
| set operator | 14.3% | 7.1% |
| subquery | 24.1% | 26.7% |
| window function | 1.3% | 42.6% |
| CTE (WITH) | 42.2% | 50.8% |
| distinct SQL functions | 83 | 46 |
| distinct query templates (values masked) | 2,190,988 skeletons | 453 |

Counts are pattern-based (see the note at the top of `synthesis/report.py`).

Examples, styles and complexity mix: `synthesis_output/mini/DATASET.md`.

## 4. Data quality judged by an LLM (paper Section 4.5.1, Figure 3)

Judge: `claude-sonnet-5-5` (the paper used GPT-4o). Samples: 100 of ours, 100 from BIRD dev (the paper: 1,000 SynSQL-2.5M and 1,000 BIRD). The four judging prompts are the authors' own (`GPT_evaluation/prompts`). Score = (1.0 x Excellent + 0.75 x Good + 0.5 x Average + 0.25 x Poor) / ratings.

| Aspect | Criterion | SynSQL-2.5M (paper, GPT-4o) | BIRD (paper, GPT-4o) | **Ours** (Claude judge) | BIRD dev (Claude judge) |
|---|---|---:|---:|---:|---:|
| database | Normalization Compliance | 0.737 | 0.696 | **0.578** | 0.645 |
| database | Field Definition | 0.681 | 0.633 | **0.713** | 0.627 |
| database | Relationships Between Tables | 0.831 | 0.765 | **0.792** | 0.725 |
| database | Schema Complexity | 0.730 | 0.698 | **0.853** | 0.787 |
| question | Unambiguous Phrasing | 0.940 | 0.707 | **0.655** | 0.677 |
| question | Consistency with Database Schema | 0.852 | 0.809 | **0.963** | 0.892 |
| question | Proper Grammar | 0.993 | 0.760 | **0.925** | 0.757 |
| question | Real-world Relevance | 0.878 | 0.793 | **0.900** | 0.775 |
| sql | SQL Correctness | 0.883 | 0.774 | **0.818** | 0.787 |
| sql | SQL Efficiency | 0.684 | 0.646 | **0.833** | 0.835 |
| sql | SQL Maintainability | 0.915 | 0.735 | **0.835** | 0.588 |
| sql | SQL Security | 0.780 | 0.813 | **1.000** | 0.968 |
| sample | Result Alignment | 0.913 | 0.854 | **0.968** | 0.910 |
| sample | Structural Alignment | 0.932 | 0.856 | **0.892** | 0.815 |
| sample | Efficiency of Solution | 0.872 | 0.862 | **0.900** | 0.877 |
| sample | Answer Adherence | 0.904 | 0.824 | **0.875** | 0.802 |

Synthetic data rated above BIRD on **13 of 16** criteria by our judge (the paper: 15 of 16 by GPT-4o).
Replies the judge left unparseable: 0. Judge cost: $10.64.

Read the comparison as the paper's experiment repeated at small scale with a different judge: the judge's own taste moves every number, so compare our two columns with each other (same judge), and the paper's two columns with each other.

![Quality: paper vs ours](quality.png)

## 5. Cost (Claude API, list prices)

| Part | Calls | Cost |
|---|---:|---:|
| Data synthesis (Sonnet 5.5 + Haiku 5.5) | 7,773 | $18.43 |
| Quality check (Sonnet 5.5 judge) | 634 | $10.64 |
| Claude Haiku 5.5 on the benchmarks | 885 | $0.42 |
| Claude Sonnet 5.5 on the benchmarks | 885 | $8.34 |
| **Total** | 10,177 | **$37.84** |

Re-scoring OmniSQL's released answers and the demo's benchmark tab cost nothing: they run locally on CPU.

## 6. Demo

```bash
.venv/bin/python -I webapp/server.py     # then open http://127.0.0.1:8765
```
