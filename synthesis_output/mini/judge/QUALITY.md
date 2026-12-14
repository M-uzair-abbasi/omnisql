# Data quality judged by an LLM (paper Section 4.5.1, Figure 3)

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
