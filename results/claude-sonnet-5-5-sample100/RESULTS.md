# OmniSQL reproduction: `claude-sonnet-5-5-sample100` vs. the paper (OmniSQL-7B)

> **Claude, not OmniSQL.** `claude-sonnet-5-5` answered the same benchmark prompts OmniSQL was given, and the paper's own scripts scored it. Claude has no temperature setting, so *greedy* here means one answer at its default sampling, and *majority* votes over 8 such answers.

> **Mini run:** 100 questions per benchmark, chosen at random (seed 42), not the full benchmarks. The ± column is the 95% margin of error from sampling: a gap to the paper smaller than the margin is consistent with the paper. The 9-benchmark average mixes benchmarks of very different sizes, so read it as rough.

Accuracy in %. *Paper* = Table 4 of arXiv 2503.02240v2. *Ours* = `claude-sonnet-5-5` on the same prompts, scored with the paper's own evaluation scripts.
Δ = ours − paper. TS = test-suite accuracy, EX = execution accuracy.

## Greedy

| Benchmark | Metric | Questions | Paper | Ours | ± (95%) | Δ | GPT-4o (paper) |
|---|---|---:|---:|---:|---:|---:|---:|
| Spider (dev) | TS | 100 | 81.2 | **81.0** | ±7.3 | -0.2 | 70.9 |
| Spider (test) | EX | 100 | 87.9 | **92.0** | ±5.2 | +4.1 | 83.2 |
| BIRD (dev) | EX | 100 | 63.9 | **68.0** | ±8.8 | +4.1 | 61.9 |
| Spider2.0-SQLite | EX | 100 | 10.4 | **31.0** | ±4.6 | +20.6 | 14.8 |
| ScienceBenchmark | EX | — | 50.2 | **—** | — | — | 55.5 |
| EHRSQL | EX | 100 | 34.9 | **69.0** | ±8.6 | +34.1 | 44.9 |
| Spider-DK | EX | 100 | 76.1 | **75.0** | ±7.7 | -1.1 | 72.9 |
| Spider-Syn | TS | 100 | 69.7 | **73.0** | ±8.3 | +3.3 | 59.6 |
| Spider-Realistic | TS | 100 | 76.2 | **79.0** | ±7.2 | +2.8 | 66.5 |
| **Average (9)** | | | 61.2 | **—** | | — | 58.9 |
| **Average of the 8 scored** | | | 62.5 | **71.0** | | +8.5 | 59.3 |

Plain execution accuracy (EX) for the TS benchmarks: Spider (dev) 86.0, Spider-Syn 80.0, Spider-Realistic 83.0.

## How this run was made

- Model: `claude-sonnet-5-5` through the Claude API (answers served by: claude-sonnet-5-5); thinking switched off where the model allows it
- Prompts: the pre-built benchmark prompts the authors released (the exact text OmniSQL was given); the prediction is the last ```sql block of the answer, as for OmniSQL
- Scoring: the paper's official scripts (OmniSQL repo commit `a66d732010`)
- API calls: 885, cost $8.34 (list prices)

![Paper vs. ours](results.png)
