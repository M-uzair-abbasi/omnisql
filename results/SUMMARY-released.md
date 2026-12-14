# OmniSQL: the paper's Table 4 vs. our scores

Each cell: paper → **ours** (Δ = ours − paper). Accuracy in %. TS (test-suite accuracy) for
Spider dev, Spider-Syn and Spider-Realistic, EX (execution accuracy) elsewhere, as in the paper.

- **OmniSQL-7B** (`OmniSQL-7B-released`): the authors' released SQL, re-scored by us with the official scripts
- **OmniSQL-14B** (`OmniSQL-14B-released`): the authors' released SQL, re-scored by us with the official scripts
- **OmniSQL-32B** (`OmniSQL-32B-released`): the authors' released SQL, re-scored by us with the official scripts

## Greedy

| Benchmark | Metric | OmniSQL-7B | OmniSQL-14B | OmniSQL-32B |
|---|---|---:|---:|---:|
| Spider (dev) | TS | 81.2 → — | 81.4 → — | 80.9 → — |
| Spider (test) | EX | 87.9 → **87.9** (+0.0) | 88.3 → **88.3** (+0.0) | 87.6 → **87.6** (+0.0) |
| BIRD (dev) | EX | 63.9 → **63.8** (-0.1) | 64.2 → **64.0** (-0.2) | 64.5 → **63.4** (-1.1) |
| Spider2.0-SQLite | EX | 10.4 → **9.6** (-0.8) | 10.4 → **8.2** (-2.2) | 11.9 → **11.1** (-0.8) |
| ScienceBenchmark | EX | 50.2 → — | 56.9 → — | 57.2 → — |
| EHRSQL | EX | 34.9 → **34.9** (+0.0) | 39.9 → **39.5** (-0.4) | 42.4 → **42.1** (-0.3) |
| Spider-DK | EX | 76.1 → **76.3** (+0.2) | 72.9 → **72.9** (+0.0) | 76.1 → **76.1** (+0.0) |
| Spider-Syn | TS | 69.7 → — | 69.0 → — | 69.7 → — |
| Spider-Realistic | TS | 76.2 → — | 76.4 → — | 78.1 → — |
| **Average (9)** | | 61.2 → — | 62.2 → — | 63.2 → — |
| **Average of the 5 scored** (paper over the same benchmarks) | | 54.6 → **54.5** (-0.1) | 55.1 → **54.6** (-0.6) | 56.5 → **56.1** (-0.4) |

## Majority of 8

| Benchmark | Metric | OmniSQL-7B | OmniSQL-14B | OmniSQL-32B |
|---|---|---:|---:|---:|
| Spider (dev) | TS | 81.6 → — | 82.0 → — | 80.9 → — |
| Spider (test) | EX | 88.9 → **88.9** (+0.0) | 88.3 → — | 89.8 → — |
| BIRD (dev) | EX | 66.1 → **65.9** (-0.2) | 65.9 → **65.8** (-0.1) | 67.0 → **65.7** (-1.3) |
| Spider2.0-SQLite | EX | 10.4 → **8.2** (-2.2) | 13.3 → — | 13.3 → — |
| ScienceBenchmark | EX | 55.9 → — | 56.9 → — | 58.5 → — |
| EHRSQL | EX | 40.0 → **39.9** (-0.1) | 43.6 → **43.6** (+0.0) | 46.8 → **46.7** (-0.1) |
| Spider-DK | EX | 77.8 → **77.8** (+0.0) | 74.8 → — | 77.6 → — |
| Spider-Syn | TS | 69.6 → — | 72.0 → — | 72.1 → — |
| Spider-Realistic | TS | 78.0 → — | 78.5 → — | 77.2 → — |
| **Average (9)** | | 63.1 → — | 63.9 → — | 64.8 → — |
| **Average of the 5 scored** (paper over the same benchmarks) | | 56.6 → **56.1** (-0.5) | 54.8 → **54.7** (-0.0) | 56.9 → **56.2** (-0.7) |
