"""Live demo: watch OmniSQL think, write SQL, and get the answer from a real database.

Two ways to run it:

  replay - an official benchmark question with the exact prompt the paper used;
           runs the model's SQL and the reference SQL and says whether they agree.
      python scripts/demo.py replay --bench bird_dev --index 12
      python scripts/demo.py replay --bench spider_dev --random

  ask    - type your own questions about any SQLite database.
      python scripts/demo.py ask --db upstream/OmniSQL/train_and_evaluate/data/spider/database/concert_singer/concert_singer.sqlite
      python scripts/demo.py ask --db <file.sqlite> --question "How many singers are there?" --show-prompt

The `ask` prompt is built the way the paper builds its evaluation prompts
(Section 5.1): CREATE TABLE statements with keys, and two example values per
column as comments. It skips one step the paper has, retrieving values that
match the question (that needs a search index), so it is a close copy, not an
exact one. `replay` uses the authors' pre-built prompts and is exact.

Databases are opened read-only, so nothing the model writes can change them.
Add --backend mock to test the plumbing without a GPU (the answers are fake).
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import re
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmarks import BENCHMARKS, TRAIN_EVAL_DIR  # noqa: E402
from omnisql_infer import parse_response  # noqa: E402

# Verbatim from upstream process_dataset.py (the template the paper's prompts use).
PROMPT_TEMPLATE = '''Task Overview:
You are a data science expert. Below, you are provided with a database schema and a natural language question. Your task is to understand the schema and generate a valid SQL query to answer the question.

Database Engine:
{db_engine}

Database Schema:
{db_details}
This schema describes the database's structure, including tables, columns, primary keys, foreign keys, and any relevant relationships or constraints.

Question:
{question}

Instructions:
- Make sure you only output the information that is asked in the question. If the question asks for a specific column, make sure to only include that column in the SELECT clause, nothing more.
- The generated query should return all of the information asked in the question without any missing or extra information.
- Before generating the final SQL query, please think through the steps of how to write the query.

Output Format:
In your answer, please enclose the generated SQL query in a code block:
```sql
-- Your SQL query
```

Take a deep breath and think step by step to find the correct SQL query.
'''

SPECIAL_CHARS = re.compile(r"[^a-zA-Z0-9_]")
QUERY_SECONDS = 10  # same per-query timeout as the paper's scorer
SHOW_ROWS = 20


# ----------------------------------------------------------------------------
# schema -> prompt (mirrors upstream obtain_db_details in eval mode)
# ----------------------------------------------------------------------------

def reserved_words() -> set[str]:
    """Upstream's SQL_RESERVED_WORDS, read as data (the module itself needs pyserini/Java)."""
    source = (TRAIN_EVAL_DIR / "process_dataset.py").read_text()
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "SQL_RESERVED_WORDS" for t in node.targets):
            return set(ast.literal_eval(node.value))
    return {"SELECT", "FROM", "WHERE", "ORDER", "GROUP", "TABLE", "INDEX", "KEY", "DATE", "TIME", "YEAR"}


def ident(name: str, reserved: set[str]) -> str:
    return f"`{name}`" if name.upper() in reserved or SPECIAL_CHARS.search(name) else name


def connect_read_only(db_file: Path) -> sqlite3.Connection:
    if not db_file.exists():
        raise SystemExit(f"no such database: {db_file}")
    return sqlite3.connect(f"file:{db_file}?mode=ro", uri=True)


def schema_prompt(db_file: Path, values_per_column: int = 2) -> str:
    reserved = reserved_words()
    conn = connect_read_only(db_file)
    cur = conn.cursor()
    tables = [r[0] for r in cur.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY rowid")]
    ddls = []
    for table in tables:
        columns = cur.execute(f"PRAGMA table_info(`{table}`)").fetchall()  # cid, name, type, notnull, default, pk
        lines, pks = [], []
        for _, col, col_type, _, _, pk in columns:
            values = [r[0] for r in cur.execute(
                f"SELECT DISTINCT `{col}` FROM `{table}` WHERE `{col}` IS NOT NULL AND `{col}` != '' "
                f"LIMIT {values_per_column}")]
            values = [v[:40] if isinstance(v, str) else v for v in values]
            line = f"    {ident(col, reserved)} {col_type},"
            if values:
                line += f" -- example: {values}"
            lines.append(line)
            if pk:
                pks.append((pk, col))
        if pks:
            lines.append("    PRIMARY KEY (" + ", ".join(ident(c, reserved) for _, c in sorted(pks)) + "),")
        for fk in cur.execute(f"PRAGMA foreign_key_list(`{table}`)").fetchall():
            ref_table, src, dst = fk[2], fk[3], fk[4]
            dst = dst or src
            lines.append(
                f"    CONSTRAINT fk_{table.lower().replace(' ', '_')}_{src.lower().replace(' ', '_')} "
                f"FOREIGN KEY ({ident(src, reserved)}) REFERENCES {ident(ref_table, reserved)} ({ident(dst, reserved)}),"
            )
        ddl = f"CREATE TABLE {ident(table, reserved)} (\n" + "\n".join(lines)
        if ddl.endswith(","):
            ddl = ddl[:-1]
        ddls.append(ddl + "\n);")
    conn.close()
    return "\n\n".join(ddls)


# ----------------------------------------------------------------------------
# running SQL safely and showing results
# ----------------------------------------------------------------------------

def run_sql(db_file: Path, sql: str) -> tuple[list[str], list[tuple]] | str:
    """Columns and rows, or an error message. Read-only, with a timeout."""
    if not sql.strip():
        return "the model wrote no SQL block"
    conn = connect_read_only(db_file)
    deadline = time.time() + QUERY_SECONDS
    conn.set_progress_handler(lambda: 1 if time.time() > deadline else 0, 10_000)
    try:
        cur = conn.execute(sql)
        cols = [d[0] for d in cur.description or []]
        return cols, cur.fetchall()
    except sqlite3.Error as exc:
        return f"{type(exc).__name__}: {exc}"
    finally:
        conn.close()


def print_table(result) -> None:
    if isinstance(result, str):
        print(f"  !! {result}")
        return
    cols, rows = result
    cells = [[("NULL" if v is None else str(v))[:40] for v in row] for row in rows[:SHOW_ROWS]]
    widths = [max([len(c)] + [len(r[i]) for r in cells]) for i, c in enumerate(cols)]
    print("  " + " | ".join(c.ljust(w) for c, w in zip(cols, widths, strict=True)))
    print("  " + "-+-".join("-" * w for w in widths))
    for r in cells:
        print("  " + " | ".join(v.ljust(w) for v, w in zip(r, widths, strict=True)))
    more = f" (showing {SHOW_ROWS})" if len(rows) > SHOW_ROWS else ""
    print(f"  {len(rows)} row(s){more}")


def section(title: str) -> None:
    print(f"\n=== {title} " + "=" * max(0, 66 - len(title)))


# ----------------------------------------------------------------------------
# model backends
# ----------------------------------------------------------------------------

class MockModel:
    model = "mock"

    def answer(self, prompt: str) -> str:
        return ("(MOCK - not the model.) To answer, list the tables first.\n"
                "```sql\nSELECT name FROM sqlite_master WHERE type = 'table';\n```")


class OmniSQL:
    def __init__(self, args) -> None:
        from omnisql_infer import VLLMGenerator

        print(f"loading {args.model} (about a minute) ...", flush=True)
        self.model = args.model
        self.gen = VLLMGenerator(args.model, gpu_memory_utilization=args.gpu_mem, enforce_eager=args.eager,
                                 dtype=args.dtype)

    def answer(self, prompt: str) -> str:
        replies, stats = self.gen.generate([{"input_seq": prompt}], n=1, temperature=0.0)
        if stats.too_long:
            return "(prompt longer than the model's 8192-token context; database too big for this demo)"
        return replies[0][0]


def load_model(args):
    return MockModel() if args.backend == "mock" else OmniSQL(args)


def show_answer(reply: str, sql: str) -> None:
    section("MODEL'S REASONING (chain of thought)")
    reasoning = re.sub(r"```sql.*?```", "", reply, flags=re.DOTALL).strip()
    print(reasoning or "(none)")
    section("SQL IT WROTE")
    print(sql or "(no ```sql block found)")


# ----------------------------------------------------------------------------
# commands
# ----------------------------------------------------------------------------

def question_from_prompt(prompt: str) -> str:
    match = re.search(r"\nQuestion:\n(.*?)\n\nInstructions:", prompt, re.DOTALL)
    return match.group(1).strip() if match else "(question not found in prompt)"


def gold_for(bench, index: int) -> tuple[str, str]:
    """(db_id, reference SQL) for item `index`, read from the benchmark's gold file."""
    gold_path = bench.path(bench.gold)
    if bench.scorer == "spider":
        sql, db_id = gold_path.read_text().splitlines()[index].split("\t")[:2]
        return db_id.strip(), sql.strip()
    item = json.loads(gold_path.read_text())[index]
    return item["db_id"], item.get("SQL") or item.get("query") or ""


def cmd_replay(args) -> None:
    bench = BENCHMARKS[args.bench]
    items = json.loads(bench.path(bench.prompts).read_text())
    index = random.randrange(len(items)) if args.random else args.index
    prompt = items[index]["input_seq"]
    db_id, gold_sql = gold_for(bench, index)
    db_file = bench.path(bench.db_path) / db_id / f"{db_id}.sqlite"

    section(f"{bench.title} - question #{index} - database '{db_id}'")
    print(question_from_prompt(prompt))
    if args.show_prompt:
        section("FULL PROMPT (exactly what the paper sent)")
        print(prompt)

    model = load_model(args)
    started = time.time()
    reply = model.answer(prompt)
    sql = parse_response(reply)
    show_answer(reply, sql)
    print(f"\n({time.time() - started:.1f} s)")

    section("RESULT OF THE MODEL'S SQL")
    ours = run_sql(db_file, sql)
    print_table(ours)
    if bench.scorer == "spider2.0":
        print("\n(Spider2.0 compares answers column by column with its own rules; see the scorer.)")
        return
    section("REFERENCE SQL (the benchmark's answer key)")
    print(gold_sql)
    gold = run_sql(db_file, gold_sql)
    print_table(gold)
    if isinstance(ours, str) or isinstance(gold, str):
        verdict = "WRONG (the query failed)"
    else:
        verdict = "CORRECT" if set(ours[1]) == set(gold[1]) else "WRONG (different rows)"
    section(f"VERDICT: {verdict}")
    print("Same rule as the paper's scorer: correct when both queries return the same set of rows.")


def cmd_ask(args) -> None:
    db_file = Path(args.db).expanduser().resolve()
    db_details = schema_prompt(db_file)
    model = load_model(args)
    questions = [args.question] if args.question else None
    while True:
        if questions is not None:
            if not questions:
                break
            question = questions.pop()
        else:
            try:
                question = input("\nAsk a question (blank to quit)> ").strip()
            except EOFError:
                break
            if not question:
                break
        prompt = PROMPT_TEMPLATE.format(db_engine="SQLite", db_details=db_details, question=question)
        section(f"QUESTION about {db_file.name}")
        print(question)
        if args.show_prompt:
            section("FULL PROMPT SENT TO THE MODEL")
            print(prompt)
        started = time.time()
        reply = model.answer(prompt)
        sql = parse_response(reply)
        show_answer(reply, sql)
        print(f"\n({time.time() - started:.1f} s)")
        section("ANSWER FROM THE DATABASE (read-only)")
        print_table(run_sql(db_file, sql))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for p in (sub.add_parser("replay"), sub.add_parser("ask")):
        p.add_argument("--model", default="seeklhy/OmniSQL-7B")
        p.add_argument("--backend", default="vllm", choices=["vllm", "mock"])
        p.add_argument("--gpu-mem", type=float, default=0.90)
        p.add_argument("--eager", action="store_true")
        p.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16"])
        p.add_argument("--show-prompt", action="store_true", help="print the full prompt too")
    replay = sub.choices["replay"]
    replay.add_argument("--bench", default="bird_dev", choices=list(BENCHMARKS))
    replay.add_argument("--index", type=int, default=0)
    replay.add_argument("--random", action="store_true")
    ask = sub.choices["ask"]
    ask.add_argument("--db", required=True, help="path to a .sqlite file")
    ask.add_argument("--question", help="ask one question and exit (otherwise interactive)")
    args = parser.parse_args()
    (cmd_replay if args.cmd == "replay" else cmd_ask)(args)


if __name__ == "__main__":
    main()
