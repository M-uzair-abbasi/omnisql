"""Statistics of a synthesized dataset next to the paper's (Tables 2 and 3): DATASET.md in the run folder.

    python synthesis/report.py synthesis_output/<name>

Our SQL feature counts are pattern-based (joins, functions, subqueries, ...); the paper does not publish
its exact counting rules, so read the comparison as "same ballpark or not", not to the decimal.
"""

from __future__ import annotations

import json
import re
import sqlite3
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from claude_llm import read_cache  # noqa: E402

DB_DIRNAME = "synthetic_sqlite_databases"
TOTAL_SYNSQL = 2_544_390

# Table 2 (# DB, tables/DB, columns/DB, primary keys/DB, foreign keys/DB)
PAPER_DB = [
    ("Spider", 200, 5.11, 26.82, 4.70, 4.79),
    ("BIRD (train+dev)", 95, 7.64, 54.56, 6.71, 6.58),
    ("SynSQL-2.5M, before enhancement", 16_583, 9.15, 44.47, 9.15, 8.56),
    ("SynSQL-2.5M", 16_583, 10.15, 74.07, 10.14, 9.61),
]
# Table 3 per-query averages (tables, joins, functions, tokens)
PAPER_SQL = [("Spider", 1.52, 0.48, 0.51, 14.85), ("BIRD (train+dev)", 1.98, 0.94, 0.67, 24.75),
             ("SynSQL-2.5M", 4.00, 1.75, 1.49, 57.05)]
# Table 3 query counts for SynSQL-2.5M, as shares of its 2,544,390 queries
PAPER_FEATURES = {"aggregation": 1_897_440, "set operator": 363_472, "subquery": 612_647,
                  "window function": 33_916, "CTE (WITH)": 1_073_483}
KEYWORDS = {"IN", "EXISTS", "AS", "OVER", "VALUES", "FROM", "SELECT", "WHERE", "AND", "OR", "NOT", "ON",
            "JOIN", "USING", "WITH", "RECURSIVE", "PARTITION", "BY", "THEN", "ELSE", "WHEN", "CASE", "END",
            "INTO", "TABLE", "UNION", "ALL", "INTERSECT", "EXCEPT", "HAVING", "LIMIT", "IS", "NULL", "BETWEEN",
            "LIKE", "DISTINCT", "FILTER"}
AGGREGATES = {"COUNT", "SUM", "AVG", "MIN", "MAX", "GROUP_CONCAT", "TOTAL"}


def load(path: Path, default):
    return json.loads(path.read_text()) if path.exists() else default


def strip_strings(sql: str) -> str:
    return re.sub(r"'(?:''|[^'])*'", "''", sql)


def sql_features(sql: str, table_names: set[str]) -> dict:
    s = strip_strings(sql)
    up = s.upper()
    words = {w.lower() for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", s)}
    functions = [f for f in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", s) if f.upper() not in KEYWORDS]
    subqueries = len(re.findall(r"\(\s*SELECT\b", up)) - len(re.findall(r"\bAS\s*(?:NOT\s+)?(?:MATERIALIZED\s*)?\(\s*SELECT\b", up))
    return {
        "tables": len(words & table_names),
        "joins": len(re.findall(r"\bJOIN\b", up)),
        "functions": functions,
        "tokens": len(s.split()),
        "aggregation": any(f.upper() in AGGREGATES for f in functions),
        "set operator": bool(re.search(r"\b(UNION|INTERSECT|EXCEPT)\b", up)),
        "subquery": subqueries > 0,
        "window function": bool(re.search(r"\bOVER\s*\(", up)),
        "CTE (WITH)": up.lstrip().startswith("WITH"),
    }


def template(sql: str) -> str:
    """Values masked, as in their dedup_using_query_template (obtain_sql_template)."""
    t = re.sub(r"""(?<!\w)'(?:\\.|[^'])*'|(?<!\w)"(?:\\.|[^"])*"|(?<!\w)-?\b\d+(\.\d+)?([eE][-+]?\d+)?\b|\bNULL\b|\bTRUE\b|\bFALSE\b""",
               "<value>", sql, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", t.lower()).strip()


def database_stats(db_dir: Path, db_ids: list[str]) -> tuple[float, ...] | None:
    rows = []
    for db_id in db_ids:
        con = sqlite3.connect(f"file:{db_dir / db_id / (db_id + '.sqlite')}?mode=ro", uri=True)
        try:
            tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
            cols = pks = fks = 0
            for t in tables:
                info = con.execute(f'PRAGMA table_info("{t}")').fetchall()
                cols += len(info)
                pks += any(r[5] > 0 for r in info)
                fks += len({r[0] for r in con.execute(f'PRAGMA foreign_key_list("{t}")')})
            rows.append((len(tables), cols, pks, fks))
        finally:
            con.close()
    if not rows:
        return None
    n = len(rows)
    return (n, *(sum(r[i] for r in rows) / n for i in range(4)))


def initial_stats(synthesized: list[dict]) -> tuple[float, ...] | None:
    rows = []
    for s in synthesized:
        try:
            schema = json.loads(s["generated_content"]["schema"])
            tables = schema["tables"]
            rows.append((len(tables), sum(len(t.get("column_names", [])) for t in tables),
                         sum(bool(t.get("primary_key")) for t in tables), len(schema.get("foreign_keys", []))))
        except (ValueError, KeyError, TypeError):
            continue
    if not rows:
        return None
    n = len(rows)
    return (n, *(sum(r[i] for r in rows) / n for i in range(4)))


def costs(cache_dir: Path) -> list[dict]:
    out = []
    for f in sorted(cache_dir.glob("*.jsonl")):
        recs = read_cache(f)
        if not recs:
            continue
        u = Counter()
        for r in recs:
            u.update(r.get("usage", {}))
        out.append({"step": f.stem, "calls": len(recs), "models": sorted({r.get("served_model") for r in recs}),
                    "input": u["input"] + u["cache_write"], "cached": u["cache_read"], "output": u["output"],
                    "refused": sum(r.get("text") is None for r in recs),
                    "cut_off": sum(r.get("stop_reason") == "max_tokens" for r in recs),
                    "usd": sum(r.get("cost_usd", 0.0) for r in recs)})
    return out


def fmt(x, digits=2):
    return "—" if x is None else (f"{x:,}" if isinstance(x, int) else f"{x:,.{digits}f}")


def write_report(out: Path) -> Path:
    out = Path(out)
    config = load(out / "run_config.json", {})
    funnel = load(out / "funnel.json", {})
    final = load(out / "synthetic_text2sql_dataset.json", [])
    sqls = load(out / "step2_synthetic_sqls.json", [])
    synthesized = load(out / "step1_schema_synthesis.json", [])
    db_ids = [d["db_id"] for d in load(out / "step1_databases.json", []) if d.get("built")]
    models = config.get("models", {})
    mock = config.get("backend") == "mock"

    L = [f"# Synthetic text-to-SQL data: `{out.name}`", ""]
    if mock:
        L += ["> **WIRING TEST, NOT DATA.** Made with canned replies (`--backend mock`) to check the pipeline; "
              "no model wrote any of it. Do not quote these numbers.", ""]
    L += [
        "Made with OmniSQL's four-step synthesis pipeline (arXiv 2503.02240, Section 3): the authors' prompts "
        "and filters, with Claude as the language model. "
        f"Models: databases `{models.get('db')}`, SQL `{models.get('sql')}`, questions `{models.get('question')}`, "
        f"chains of thought `{models.get('cot')}`. Scale: {config.get('tables')} web tables, "
        f"{config.get('sqls_per_db')} SQL prompts per database, {config.get('samples')} candidates per question and "
        f"per chain of thought (paper: 19,935 tables, 300 per database, 8 candidates). Seed {config.get('seed')}.",
        "",
        "## What survived each step",
        "",
        "| Step | Count |",
        "|---|---:|",
    ]
    funnel_rows = [
        ("web_tables", "web tables sampled from the authors' 19,935"),
        ("schemas_parsed", "1. schemas the model produced in the expected format"),
        ("schemas_enhanced", "1. schemas enriched with more columns"),
        ("databases_built", "1. SQLite databases the authors' builder created"),
        ("sql_prompts", "2. SQL prompts (complexity, values, functions, column count)"),
        ("sql_parsed", "2. replies with a SQL query"),
        ("sql_select_only", "2. ... that are SELECT queries"),
        ("sql_no_syntax_error", "2. ... that SQLite can plan (no syntax/schema error)"),
        ("sql_no_timeout", "2. ... that run within 2 seconds"),
        ("sql_deduplicated", "2. ... with a template not seen before"),
        ("question_candidates_requested", "3. candidate questions requested"),
        ("question_candidates_valid", "3. candidates in the expected format"),
        ("pairs", "3. question/SQL pairs (one chosen per query)"),
        ("cot_dropped_fewer_than_3_valid", "4. pairs dropped: fewer than 3 runnable chain-of-thought solutions"),
        ("cot_dropped_without_sql", "4. pairs dropped: winning solution had no SQL"),
        ("final_samples", "4. **final samples** <database, question, SQL, chain of thought>"),
    ]
    for key, label in funnel_rows:
        if key in funnel:
            L.append(f"| {label} | {fmt(funnel[key])} |")
    L.append("")

    L += ["## Databases (paper Table 2)", "",
          "| Dataset | # DB | Tables/DB | Columns/DB | Primary keys/DB | Foreign keys/DB |",
          "|---|---:|---:|---:|---:|---:|"]
    for name, *vals in PAPER_DB:
        L.append(f"| {name} (paper) | {fmt(vals[0])} | " + " | ".join(fmt(v) for v in vals[1:]) + " |")
    before = initial_stats(synthesized)
    after = database_stats(out / DB_DIRNAME, db_ids)
    if before:
        L.append(f"| **Ours, before enhancement** (schema JSON) | {before[0]} | " + " | ".join(fmt(v) for v in before[1:]) + " |")
    if after:
        L.append(f"| **Ours** (built databases) | {after[0]} | " + " | ".join(fmt(v) for v in after[1:]) + " |")
    L.append("")

    if final:
        table_names = {}
        for db_id in db_ids:
            con = sqlite3.connect(f"file:{out / DB_DIRNAME / db_id / (db_id + '.sqlite')}?mode=ro", uri=True)
            table_names[db_id] = {r[0].lower() for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            con.close()
        feats = [sql_features(d["sql"], table_names.get(d["db_id"], set())) for d in final]
        n = len(feats)

        def avg(k):
            return sum((len(f[k]) if isinstance(f[k], list) else f[k]) for f in feats) / n

        L += ["## SQL queries in the final samples (paper Table 3)", "",
              "| Dataset | Tables per SQL | Joins per SQL | Functions per SQL | Tokens per SQL |",
              "|---|---:|---:|---:|---:|"]
        for name, *vals in PAPER_SQL:
            L.append(f"| {name} (paper) | " + " | ".join(fmt(v) for v in vals) + " |")
        L.append(f"| **Ours** ({n} queries) | {fmt(avg('tables'))} | {fmt(avg('joins'))} | {fmt(avg('functions'))} "
                 f"| {fmt(avg('tokens'))} |")
        L += ["", "| Share of queries using... | SynSQL-2.5M (paper) | Ours |", "|---|---:|---:|"]
        for feature, count in PAPER_FEATURES.items():
            L.append(f"| {feature} | {100 * count / TOTAL_SYNSQL:.1f}% | {100 * sum(f[feature] for f in feats) / n:.1f}% |")
        unique_funcs = {fn.upper() for f in feats for fn in f["functions"]}
        L += [f"| distinct SQL functions | 83 | {len(unique_funcs)} |",
              f"| distinct query templates (values masked) | 2,190,988 skeletons | {len({template(d['sql']) for d in final})} |",
              "", "Counts are pattern-based (see the note at the top of `synthesis/report.py`).", ""]

        L += ["## Complexity and question style", "",
              "| SQL complexity | SQL queries kept (step 2) | Final samples |", "|---|---:|---:|"]
        c2, c4 = Counter(s["complexity"] for s in sqls), Counter(d["sql_complexity"] for d in final)
        for level in ("Simple", "Moderate", "Complex", "Highly Complex"):
            L.append(f"| {level} | {c2.get(level, 0)} | {c4.get(level, 0)} |")
        L += ["", "| Question style | Final samples |", "|---|---:|"]
        for style, count in sorted(Counter(d["question_style"] for d in final).items(), key=lambda x: -x[1]):
            L.append(f"| {style} | {count} |")
        L.append("")

    spend = costs(out / "llm_cache")
    if spend:
        total = sum(c["usd"] for c in spend)
        L += ["## Cost (Claude API list prices)", "",
              "| Step | Calls | Model(s) | Input tokens | Cached input | Output tokens | Declined | Cut off | Cost |",
              "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
        for c in spend:
            L.append(f"| {c['step']} | {c['calls']:,} | {', '.join(m or '?' for m in c['models'])} | {c['input']:,} "
                     f"| {c['cached']:,} | {c['output']:,} | {c['refused']} | {c['cut_off']} | ${c['usd']:.2f} |")
        per = f" (${total / len(final):.3f} per final sample)" if final else ""
        L += [f"| **Total** | {sum(c['calls'] for c in spend):,} | | | | | | | **${total:.2f}**{per} |", ""]

    if final:
        L += ["## Examples", ""]
        shown = []
        for level in ("Simple", "Complex", "Highly Complex", "Moderate"):
            match = next((d for d in final if d["sql_complexity"] == level and d not in shown), None)
            if match and len(shown) < 3:
                shown.append(match)
        for k, d in enumerate(shown, 1):
            cot = d["cot"].strip().splitlines()
            cot_text = "\n".join(cot[:30]) + ("\n..." if len(cot) > 30 else "")
            L += [f"### Example {k}: {d['sql_complexity']} query, {d['question_style']} question (`{d['db_id']}`)", ""]
            if d["external_knowledge"]:
                L += [f"**External knowledge:** {d['external_knowledge']}", ""]
            L += [f"**Question:** {d['question']}", "", "**SQL:**", "", "```sql", d["sql"], "```", "",
                  "<details><summary>Chain of thought</summary>", "", "```text", cot_text, "```", "", "</details>", ""]

    L += [
        "## How this differs from the paper",
        "",
        "- **Language models:** Claude instead of the paper's open models (Qwen2.5, Qwen2.5-Coder, Llama-3.1, "
        "DeepSeek-Coder). The paper's point is that any capable model can do each small step.",
        "- **Sampling:** Claude's default temperature (1.0) instead of 0.8; current Claude models accept no other "
        "value. Thinking is switched off where the model allows it, because the prompts ask for the reasoning "
        "in the reply, as the paper's models wrote it.",
        "- **Scale:** a few dozen web tables instead of 19,935, and a few dozen SQL prompts per database instead "
        "of 300. Every step, prompt and filter is the same.",
        "- **Web tables:** taken from the authors' already-filtered set of 19,935; we did not redo their filtering "
        "of TabLib with Qwen2.5-72B.",
        "- **Question selector:** the same all-mpnet-base-v2 model, run through ONNX instead of PyTorch.",
        "- **Repeatability:** all random choices are seeded, and results of parallel steps are put back in input "
        "order. One addition: a sample whose winning chain of thought contains no SQL is dropped.",
        "",
    ]
    path = out / "DATASET.md"
    path.write_text("\n".join(L))
    return path


if __name__ == "__main__":
    print(write_report(Path(sys.argv[1])))
