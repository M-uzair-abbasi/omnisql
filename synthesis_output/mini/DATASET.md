# Synthetic text-to-SQL data: `mini`

Made with OmniSQL's four-step synthesis pipeline (arXiv 2503.02240, Section 3): the authors' prompts and filters, with Claude as the language model. Models: databases `claude-sonnet-5-5`, SQL `claude-haiku-5-5`, questions `claude-haiku-5-5`, chains of thought `claude-haiku-5-5`. Scale: 30 web tables, 20 SQL prompts per database, 8 candidates per question and per chain of thought (paper: 19,935 tables, 300 per database, 8 candidates). Seed 42.

## What survived each step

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

## Databases (paper Table 2)

| Dataset | # DB | Tables/DB | Columns/DB | Primary keys/DB | Foreign keys/DB |
|---|---:|---:|---:|---:|---:|
| Spider (paper) | 200 | 5.11 | 26.82 | 4.70 | 4.79 |
| BIRD (train+dev) (paper) | 95 | 7.64 | 54.56 | 6.71 | 6.58 |
| SynSQL-2.5M, before enhancement (paper) | 16,583 | 9.15 | 44.47 | 9.15 | 8.56 |
| SynSQL-2.5M (paper) | 16,583 | 10.15 | 74.07 | 10.14 | 9.61 |
| **Ours, before enhancement** (schema JSON) | 30 | 9.70 | 119.07 | 9.70 | 14.73 |
| **Ours** (built databases) | 23 | 20.91 | 344.48 | 20.91 | 46.87 |

## SQL queries in the final samples (paper Table 3)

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

## Complexity and question style

| SQL complexity | SQL queries kept (step 2) | Final samples |
|---|---:|---:|
| Simple | 112 | 112 |
| Moderate | 112 | 112 |
| Complex | 116 | 116 |
| Highly Complex | 114 | 113 |

| Question style | Final samples |
|---|---:|
| Colloquial | 61 |
| Metaphorical | 58 |
| Concise | 55 |
| Formal | 52 |
| Multi-turn Dialogue | 51 |
| Imperative | 48 |
| Interrogative | 47 |
| Descriptive | 42 |
| Vague | 39 |

## Cost (Claude API list prices)

| Step | Calls | Model(s) | Input tokens | Cached input | Output tokens | Declined | Cut off | Cost |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 1a_schema | 30 | claude-sonnet-5-5 | 259,821 | 0 | 239,771 | 0 | 0 | $3.05 |
| 1b_enhance | 30 | claude-sonnet-5-5 | 274,878 | 0 | 801,470 | 0 | 8 | $8.70 |
| 2_sql | 460 | claude-haiku-5-5 | 7,433,957 | 8,183 | 394,747 | 0 | 0 | $1.13 |
| 3_question | 3,632 | claude-haiku-5-5 | 803,793 | 5,524,855 | 2,698,509 | 0 | 0 | $1.50 |
| 4_cot | 3,621 | claude-haiku-5-5 | 9,131,629 | 46,732,805 | 4,889,164 | 0 | 0 | $4.05 |
| **Total** | 7,773 | | | | | | | **$18.43** ($0.041 per final sample) |

## Examples

### Example 1: Simple query, Colloquial question (`amusement_park_attraction_management`)

**Question:** Hey! Quick question: how many attractions are open right now? Just need the total count, thanks!

**SQL:**

```sql
SELECT COUNT(*) AS open_attraction_count
FROM attractions
WHERE operational_status = 'Open';
```

<details><summary>Chain of thought</summary>

```text
## Step-by-step reasoning

1. **Identify the target entity.** The question asks for "attractions," so the primary table is `attractions`.

2. **Interpret "open right now."** The `attractions` table has an `operational_status` column described as "Current operational status (e.g., Open, Closed, Under Maintenance, Seasonal Closure)." This column reflects the current state, which directly answers "right now." Other tables such as `park_operating_calendar` or `attraction_closures` track historical or date-specific states, but they are not needed for a point-in-time "current" status and would require guessing the current date.

3. **Determine the filter.** The condition is `operational_status = 'Open'`.

4. **Determine the aggregation.** The user wants a total count, so `COUNT(*)` over the filtered rows is appropriate.

5. **Check for joins.** No joins are needed: every required field lives in `attractions`, and the question does not ask for park or zone breakdowns.

6. **Consider edge cases.** Retired attractions have a `retired_date`, but the question concerns operational status, and a retired attraction would not be marked "Open." Filtering on `operational_status` alone is sufficient and is consistent with the schema's documented meaning of that column.

## Final query

```sql
SELECT COUNT(*) AS open_attraction_count
FROM attractions
WHERE operational_status = 'Open';
```
```

</details>

### Example 2: Complex query, Formal question (`amusement_park_attraction_management`)

**Question:** For each active park, identify the in-service attraction with the greatest total closure time in 2024 (using the number of severe incidents as a tiebreaker, then attraction ID), and, for those attractions that had any closure time or incidents during 2024, return the park name, the attraction name, and a summary stating its total minutes closed, number of closure events, total incident count, and number of serious or critical incidents, ordered by park name.

**SQL:**

```sql
WITH closure_totals AS (
    SELECT
        ac.attr_id,
        SUM(ac.duration_minutes) AS total_closure_minutes,
        COUNT(*) AS closure_events
    FROM attraction_closures ac
    WHERE ac.closure_start >= '2024-01-01'
      AND ac.closure_start < '2025-01-01'
    GROUP BY ac.attr_id
),
incident_totals AS (
    SELECT
        ir.attr_id,
        COUNT(*) AS incident_count,
        SUM(CASE WHEN ir.severity IN ('Serious', 'Critical') THEN 1 ELSE 0 END) AS severe_incidents
    FROM incident_reports ir
    WHERE ir.incident_datetime >= '2024-01-01'
      AND ir.incident_datetime < '2025-01-01'
    GROUP BY ir.attr_id
),
ranked AS (
    SELECT
        a.park_id,
        a.attr_id,
        a.attr_name,
        COALESCE(ct.total_closure_minutes, 0) AS total_closure_minutes,
        COALESCE(ct.closure_events, 0) AS closure_events,
        COALESCE(it.incident_count, 0) AS incident_count,
        COALESCE(it.severe_incidents, 0) AS severe_incidents,
        ROW_NUMBER() OVER (
            PARTITION BY a.park_id
            ORDER BY COALESCE(ct.total_closure_minutes, 0) DESC,
                     COALESCE(it.severe_incidents, 0) DESC,
                     a.attr_id
        ) AS rnk
    FROM attractions a
    LEFT JOIN closure_totals ct ON ct.attr_id = a.attr_id
    LEFT JOIN incident_totals it ON it.attr_id = a.attr_id
    WHERE a.retired_date IS NULL
)
SELECT
    p.park_name,
    r.attr_name AS attraction_name,
    'Closed ' || r.total_closure_minutes || ' min across '
        || r.closure_events || ' events; '
        || r.incident_count || ' incidents ('
        || r.severe_incidents || ' severe)' AS reliability_summary
FROM ranked r
INNER JOIN parks p ON p.park_id = r.park_id
WHERE r.rnk = 1
  AND p.is_active = 1
  AND (r.total_closure_minutes > 0 OR r.incident_count > 0)
ORDER BY p.park_name;
```

<details><summary>Chain of thought</summary>

```text
## Step-by-step reasoning

**1. Parse the question requirements**

- **Active parks only:** filter `parks.is_active = 1`.
- **In-service attractions:** attractions with no retirement date, i.e. `retired_date IS NULL`. ("In-service" is interpreted as not retired; `operational_status` is a current snapshot and the question refers to in-service status generally, so I use the retirement field as the stable criterion.)
- **Year 2024 scope:** closures and incidents are filtered to 2024. Closures use `closure_start`; incidents use `incident_datetime`. Using half-open ranges (`>= '2024-01-01' AND < '2025-01-01'`) avoids missing timestamps on Dec 31 and avoids timestamp-format pitfalls with `BETWEEN` or `LIKE '2024%'`.
- **Selection per park:** choose one attraction per park with the greatest total closure minutes. Ties are broken by the number of severe incidents (Serious or Critical), then by attraction ID (ascending, for determinism).
- **Inclusion rule:** keep only attractions with any closure time or any incidents in 2024.
- **Output:** park name, attraction name, and a summary string with total minutes closed, closure event count, total incident count, and serious/critical incident count, ordered by park name.

**2. Aggregate closures per attraction (2024)**

Sum `duration_minutes` and count closure rows grouped by `attr_id`, restricted to 2024 `closure_start`.

**3. Aggregate incidents per attraction (2024)**

Count all incidents grouped by `attr_id`, and count severe ones with a conditional sum on `severity IN ('Serious','Critical')`, restricted to 2024 `incident_datetime`.

**4. Combine with attractions, using LEFT JOINs**

Start from `attractions` so every in-service attraction is considered, and left-join both aggregates. `COALESCE` turns missing aggregates into zero so attractions with no 2024 activity still rank correctly (they simply sort to the bottom).

**5. Rank within each park**

Use `ROW_NUMBER() OVER (PARTITION BY park_id ORDER BY closure minutes DESC, severe incidents DESC, attr_id)`. This gives exactly one winner per park with the required tiebreak chain.

**6. Apply the final filters and join park names**

- Keep rank 1 per park.
...
```

</details>

### Example 3: Highly Complex query, Descriptive question (`amusement_park_attraction_management`)

**Question:** For each active park, can you give me a risk summary of its five most at-risk non-retired attractions, ranked by the number of risk signals they trigger? For each attraction, include the uppercased park code, attraction name, current operational status, the number and list of risk signals (open critical or major findings from the latest completed inspection, unresolved serious incidents from the past 180 days, an expired inspection certificate, or more than 2,880 minutes of closure downtime in the past 180 days), its rank within the park, and the park's total signal count. Order the results by park code and then by park rank.

**SQL:**

```sql
WITH latest_inspection AS (
    SELECT
        i.attr_id,
        i.inspection_id,
        i.certificate_valid_until,
        ROW_NUMBER() OVER (
            PARTITION BY i.attr_id
            ORDER BY i.performed_datetime DESC, i.inspection_id DESC
        ) AS rn
    FROM inspections i
    WHERE i.status = 'Completed'
),
current_inspection AS (
    SELECT attr_id, inspection_id, certificate_valid_until
    FROM latest_inspection
    WHERE rn = 1
),
open_findings AS (
    SELECT ci.attr_id, COUNT(f.finding_id) AS open_severe_findings
    FROM current_inspection ci
    JOIN inspection_findings f ON f.inspection_id = ci.inspection_id
    WHERE f.status IN ('Open', 'In Progress')
      AND f.severity IN ('Major', 'Critical')
    GROUP BY ci.attr_id
),
unresolved_incidents AS (
    SELECT ir.attr_id, COUNT(*) AS severe_incidents
    FROM incident_reports ir
    WHERE ir.incident_datetime >= DATE('now', '-180 day')
      AND ir.resolved_date IS NULL
      AND ir.severity IN ('Serious', 'Critical')
    GROUP BY ir.attr_id
),
closure_downtime AS (
    SELECT ac.attr_id, SUM(ac.duration_minutes) AS total_closure_minutes
    FROM attraction_closures ac
    WHERE ac.closure_start >= DATE('now', '-180 day')
    GROUP BY ac.attr_id
),
risk_signals AS (
    SELECT attr_id, 'OPEN_CRITICAL_FINDINGS' AS signal
    FROM open_findings
    WHERE open_severe_findings > 0
    UNION
    SELECT attr_id, 'UNRESOLVED_SEVERE_INCIDENTS' AS signal
    FROM unresolved_incidents
    WHERE severe_incidents > 0
    UNION
    SELECT attr_id, 'CERTIFICATE_EXPIRED' AS signal
    FROM current_inspection
    WHERE certificate_valid_until IS NOT NULL
      AND certificate_valid_until < DATE('now')
    UNION
    SELECT attr_id, 'EXCESSIVE_CLOSURE_DOWNTIME' AS signal
    FROM closure_downtime
    WHERE total_closure_minutes > 2880
),
attraction_risk AS (
    SELECT
        a.attr_id,
        a.attr_name,
        p.park_code,
        a.operational_status,
        COUNT(rs.signal) AS signal_count,
        GROUP_CONCAT(rs.signal, ', ') AS signals
    FROM attractions a
    JOIN parks p ON p.park_id = a.park_id
    JOIN risk_signals rs ON rs.attr_id = a.attr_id
    WHERE a.retired_date IS NULL
      AND p.is_active = 1
    GROUP BY a.attr_id, a.attr_name, p.park_code, a.operational_status
),
ranked_risk AS (
    SELECT
        ar.*,
        ROW_NUMBER() OVER (
            PARTITION BY ar.park_code
            ORDER BY ar.signal_count DESC, ar.attr_name
        ) AS park_rank,
        SUM(ar.signal_count) OVER (PARTITION BY ar.park_code) AS park_total_signals
    FROM attraction_risk ar
)
SELECT
    UPPER(park_code) || ' | ' || attr_name || ' | ' || operational_status
    || ' | SIGNALS=' || signal_count
    || ' [' || signals || '] | PARK_RANK=' || park_rank
    || ' | PARK_TOTAL=' || park_total_signals AS attraction_risk_summary
FROM ranked_risk
WHERE park_rank <= 5
ORDER BY park_code, park_rank;
```

<details><summary>Chain of thought</summary>

```text
## Step-by-step reasoning

**1. Restrict the population.**
- Parks: only active parks (`parks.is_active = 1`).
- Attractions: only non-retired ones (`attractions.retired_date IS NULL`).

**2. Define "latest completed inspection" per attraction.**
- Consider only inspections with `status = 'Completed'`.
- For each attraction, pick the most recent one by `performed_datetime` (tie-break on `inspection_id`) using `ROW_NUMBER()`.

**3. Signal A — open critical/major findings from that latest inspection.**
- Join the latest inspection to `inspection_findings`.
- Count findings with `status IN ('Open','In Progress')` and `severity IN ('Major','Critical')`.
- Signal fires if the count is > 0.

**4. Signal B — unresolved serious incidents in the past 180 days.**
- From `incident_reports`, keep incidents with `incident_datetime` within 180 days, `resolved_date IS NULL`, and severity `'Serious'` or `'Critical'`.
- Signal fires if any exist.

**5. Signal C — expired inspection certificate.**
- From the latest completed inspection, `certificate_valid_until` is non-null and before today.

**6. Signal D — excessive closure downtime.**
- Sum `attraction_closures.duration_minutes` for closures starting in the past 180 days; signal fires if the sum exceeds 2,880 minutes.

**7. Combine signals.**
- Build one row per (attraction, signal) using `UNION` (which also de-duplicates), then aggregate per attraction: signal count and a comma-separated list via `GROUP_CONCAT`.
- Attractions with zero signals are excluded, since they cannot be "at risk" in a ranking meaningful to the question.

**8. Rank within park.**
...
```

</details>

## How this differs from the paper

- **Language models:** Claude instead of the paper's open models (Qwen2.5, Qwen2.5-Coder, Llama-3.1, DeepSeek-Coder). The paper's point is that any capable model can do each small step.
- **Sampling:** Claude's default temperature (1.0) instead of 0.8; current Claude models accept no other value. Thinking is switched off where the model allows it, because the prompts ask for the reasoning in the reply, as the paper's models wrote it.
- **Scale:** a few dozen web tables instead of 19,935, and a few dozen SQL prompts per database instead of 300. Every step, prompt and filter is the same.
- **Web tables:** taken from the authors' already-filtered set of 19,935; we did not redo their filtering of TabLib with Qwen2.5-72B.
- **Question selector:** the same all-mpnet-base-v2 model, run through ONNX instead of PyTorch.
- **Repeatability:** all random choices are seeded, and results of parallel steps are put back in input order. One addition: a sample whose winning chain of thought contains no SQL is dropped.
