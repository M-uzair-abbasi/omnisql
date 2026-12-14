"""OmniSQL's four-step data synthesis (paper Section 3), run at small scale with Claude.

    python synthesis/pipeline.py run --name wiring --tables 3 --backend mock          # no API calls, $0
    python synthesis/pipeline.py run --name mini --tables 30 --models mixed --budget 15 --until 1
    python synthesis/pipeline.py run --name mini --tables 30 --models mixed --budget 15   # the rest

  1. Web table -> database. Sample web tables; ask for a domain, a business scenario and a schema with
     K ~ N(10, 4) tables (schema_prompt.txt); ask to enrich the schema (enhance_prompt.txt); build SQLite
     databases with the authors' builder (sqlite_schema_parser.verify_schema).
  2. Complexity-aware SQL. Per database, prompts with a random complexity level (4), sample rows, 0-2
     SQLite functions and a geometric(0.6) column count (sql_synthesis_prompt.txt). Keep SELECT queries
     that parse, run within 2 s, and have a new template (their post_process_sqls.py functions).
  3. Stylized questions. A random style of 9 per SQL query; 8 candidate questions; keep the most central
     one by all-mpnet-base-v2 embeddings (their semantic consistency selector).
  4. Chain of thought. 8 candidate step-by-step solutions per pair; run each one's SQL; majority vote on
     the results; drop pairs with fewer than 3 runnable candidates (their post_process_cot.py rule).

The prompt templates and helper functions are the authors' own, imported from upstream/ unchanged.
What is ours: the Claude call (their llm_inference() is an empty stub), the glue that chains the steps,
the scale (the paper builds 16,583 databases and 300 SQL queries per database), and seeded randomness.
Every step reruns cheaply: replies already paid for are read back from synthesis_output/<name>/llm_cache.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from claude_llm import BudgetExceeded, ClaudeLLM, FatalAPIError, MockLLM  # noqa: E402

PROJECT_ROOT = HERE.parent
UPSTREAM = PROJECT_ROOT / "upstream" / "OmniSQL" / "data_synthesis"
OUTPUT_ROOT = PROJECT_ROOT / "synthesis_output"
DB_DIRNAME = "synthetic_sqlite_databases"  # the name the authors' builder writes to (relative to cwd)

PRESETS = {  # which Claude model does which step
    "haiku": dict.fromkeys(("db", "sql", "question", "cot"), "claude-haiku-5-5"),
    "mixed": {"db": "claude-sonnet-5-5", "sql": "claude-haiku-5-5", "question": "claude-haiku-5-5",
              "cot": "claude-haiku-5-5"},
    "sonnet": dict.fromkeys(("db", "sql", "question", "cot"), "claude-sonnet-5-5"),
    "opus": dict.fromkeys(("db", "sql", "question", "cot"), "claude-opus-5-5"),
}
STYLES = ["Formal", "Colloquial", "Imperative", "Interrogative", "Descriptive", "Concise", "Vague",
          "Metaphorical", "Multi-turn Dialogue"]
LEVELS = ["Simple", "Moderate", "Complex", "Highly Complex"]


def load_upstream(name: str, rel: str):
    """Import one of the authors' scripts by path, under a unique module name."""
    spec = importlib.util.spec_from_file_location(name, UPSTREAM / rel)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # lets multiprocessing workers find its functions
    spec.loader.exec_module(module)
    return module


def quiet():
    """The authors' helpers print every parse error and every committed transaction; keep the log readable."""
    return contextlib.redirect_stdout(io.StringIO())


def load_env_file() -> None:
    """Read KEY=VALUE lines from .env (git-ignored) into the environment. Values are never printed."""
    env = PROJECT_ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    tmp.replace(path)


def table_and_column_counts(schema_json: str) -> tuple[int, int] | None:
    try:
        tables = json.loads(schema_json)["tables"]
        return len(tables), sum(len(t.get("column_names", [])) for t in tables)
    except (ValueError, KeyError, TypeError):
        return None


@dataclass
class Run:
    out: Path
    llm: object
    models: dict
    n_tables: int
    sqls_per_db: int
    samples: int
    seed: int
    funnel: dict = field(default_factory=dict)

    @property
    def db_dir(self) -> Path:
        return self.out / DB_DIRNAME

    def db_file(self, db_id: str) -> str:
        return str(self.db_dir / db_id / f"{db_id}.sqlite")

    def save_funnel(self) -> None:
        write_json(self.out / "funnel.json", self.funnel)


# ---------------------------------------------------------------------------------------------
# Step 1: web table -> database
# ---------------------------------------------------------------------------------------------

def step1_databases(run: Run) -> list[str]:
    synth_mod = load_upstream("omnisql_synthesize_schema", "database_synthesis/synthesize_schema.py")
    enhance_mod = load_upstream("omnisql_enhance_schema", "database_synthesis/enhance_schema.py")
    parser_mod = load_upstream("sqlite_schema_parser", "database_synthesis/sqlite_schema_parser.py")
    tables_mod = load_upstream("omnisql_tables_json", "database_synthesis/generate_tables_json.py")

    web_tables = json.loads(zipfile.ZipFile(UPSTREAM / "database_synthesis/web_tables.json.zip").read("web_tables.json"))
    # The first k of a larger sample are the same tables, so a bigger run reuses a smaller run's replies.
    picked = sorted(random.Random(run.seed).sample(range(len(web_tables)), run.n_tables))
    template = (UPSTREAM / "database_synthesis/prompt_templates/schema_prompt.txt").read_text(encoding="utf-8")
    prompts = []
    for index in picked:
        # generate_schema_synthesis_prompts.py: table count ~ N(10, 4), clipped to [1, 20]
        # (seeded per web table, so a table's prompt does not depend on which others are in the run)
        table_num = int(np.clip(np.random.default_rng([run.seed, index]).normal(10, 4), 1, 20))
        prompts.append(template.format(table_num=table_num, table=web_tables[index]).strip())
    run.funnel["web_tables"] = len(picked)

    replies = run.llm.generate("1a_schema", prompts, run.models["db"], n=1, max_tokens=32000)
    synthesized = []
    for index, prompt, (reply,) in zip(picked, prompts, replies):
        if reply is None:
            continue
        with quiet():
            domain, scenario, schema = synth_mod.parse_response(reply)
        if domain is None or scenario is None or schema is None:
            continue
        synthesized.append({"web_table_index": index, "prompt": prompt, "generated_content": {
            "response": reply, "domain": domain, "scenario": scenario, "schema": schema}})
    write_json(run.out / "step1_schema_synthesis.json", synthesized)
    run.funnel["schemas_parsed"] = len(synthesized)

    template = (UPSTREAM / "database_synthesis/prompt_templates/enhance_prompt.txt").read_text(encoding="utf-8")
    prompts = [template.format(domain=s["generated_content"]["domain"], scenario=s["generated_content"]["scenario"],
                               schema=s["generated_content"]["schema"]).strip() for s in synthesized]
    replies = run.llm.generate("1b_enhance", prompts, run.models["db"], n=1, max_tokens=32000)
    enhanced = []
    for s, prompt, (reply,) in zip(synthesized, prompts, replies):
        if reply is None:
            continue
        with quiet():
            schema_dict = enhance_mod.parse_response(reply)
        if not isinstance(schema_dict, dict):
            continue
        domain, scenario = enhance_mod.parse_prompt(prompt)
        enhanced.append({"web_table_index": s["web_table_index"], "prompt": prompt, "domain": domain,
                         "scenario": scenario, "initial_schema": s["generated_content"]["schema"],
                         "enhanced_schema": json.dumps(schema_dict, indent=2, ensure_ascii=False)})
    write_json(run.out / "step1_schema_enhancement.json", enhanced)
    run.funnel["schemas_enhanced"] = len(enhanced)

    # build_sqlite_databases.py, __main__ block: keep well-formed tables and foreign keys, then build.
    shutil.rmtree(run.db_dir, ignore_errors=True)
    random.seed(run.seed)  # their builder fills foreign-key columns with random.randint
    databases, db_ids = [], []
    cwd = os.getcwd()
    os.chdir(run.out)
    try:
        for result in enhanced:
            try:
                schema = json.loads(result["enhanced_schema"])
                assert "tables" in schema and "foreign_keys" in schema
            except (ValueError, AssertionError):
                continue
            tables = [t for t in schema["tables"] if isinstance(t, dict)
                      and all(k in t for k in ("table_name", "column_names", "column_types", "column_descriptions"))
                      and len(t["column_names"]) == len(t["column_types"]) == len(t["column_descriptions"])]
            names = [t["table_name"].lower() for t in tables]
            fks = [fk for fk in schema["foreign_keys"] if isinstance(fk, dict)
                   and all(k in fk for k in ("source_table", "column_in_source_table", "referenced_table",
                                             "column_in_referenced_table"))
                   and fk["source_table"].lower() in names and fk["referenced_table"].lower() in names]
            final_schema = {"domain": result["domain"], "tables": tables, "foreign_keys": fks}
            db_id = (result["domain"] or "db").lower()
            for ch in "()- *":
                db_id = db_id.replace(ch, "_")
            db_id = db_id.strip()[:75]
            while db_id in db_ids:
                db_id += "_" + str(random.randint(0, 1000000000000))
            random.seed(f"{run.seed}-{db_id}")  # this database's random foreign-key values depend on it alone
            with quiet():
                ok = parser_mod.verify_schema(final_schema, db_id)
            if ok:
                db_ids.append(db_id)
            else:
                shutil.rmtree(Path(DB_DIRNAME) / db_id, ignore_errors=True)
            databases.append({"db_id": db_id if ok else None, "domain": result["domain"],
                              "web_table_index": result["web_table_index"], "built": ok,
                              "initial": table_and_column_counts(result["initial_schema"]),
                              "enhanced": table_and_column_counts(result["enhanced_schema"])})
    finally:
        os.chdir(cwd)
    write_json(run.out / "step1_databases.json", databases)
    write_json(run.out / "tables.json", [{"db_id": d, "ddls": tables_mod.obtain_db_ddls(run.db_file(d))} for d in db_ids])
    run.funnel["databases_built"] = len(db_ids)
    print(f"step 1: {len(picked)} web tables -> {len(synthesized)} schemas -> {len(enhanced)} enhanced "
          f"-> {len(db_ids)} SQLite databases", flush=True)
    return db_ids


# ---------------------------------------------------------------------------------------------
# Step 2: complexity-aware SQL
# ---------------------------------------------------------------------------------------------

def step2_sql(run: Run, db_ids: list[str]) -> list[dict]:
    gen = load_upstream("omnisql_gen_sql_prompts", "sql_synthesis/generate_sql_synthesis_prompts.py")
    syn = load_upstream("omnisql_synthesize_sql", "sql_synthesis/synthesize_sql.py")
    post = load_upstream("omnisql_post_process_sqls", "sql_synthesis/post_process_sqls.py")
    template = (UPSTREAM / "sql_synthesis/prompt_templates/sql_synthesis_prompt.txt").read_text(encoding="utf-8")
    functions = json.loads((UPSTREAM / "sql_synthesis/prompt_templates/sqlite_funcs.json").read_text())
    criteria = {"Simple": gen.simple_criterion, "Moderate": gen.moderate_criterion,
                "Complex": gen.complex_criterion, "Highly Complex": gen.highly_complex_criterion}

    prompts, prompt_db = [], []
    for db_id in sorted(db_ids):  # generate_sql_synthesis_prompts.py, __main__ loop (300 per db there)
        # seeded per database, so a database's prompts do not depend on which others are in the run
        rng = random.Random(f"{run.seed}-{db_id}")
        geometric = np.random.default_rng([run.seed, *db_id.encode()])
        names, creates = gen.obtain_db_schema(run.db_file(db_id))
        with quiet():
            inserts = gen.obtain_insert_statements(run.db_file(db_id), names)
        for _ in range(run.sqls_per_db):
            complexity = rng.choice(LEVELS)
            rows = [stmt for name in names for stmt in inserts.get(name, [])]
            if not rows:
                db_value_prompt = ""
            else:
                if len(rows) > 4:
                    rows = rng.sample(rows, 4)
                db_value_prompt = gen.insert_stmts_template.format(insert_statements="\n\n".join(rows))
            function_num = rng.randint(0, 2)
            if function_num == 0:
                sql_function_prompt = "### SQL Functions\nYou can use any function supported by the database engine."
            else:
                sql_funcs = "".join(f"Function {k + 1}:\n" + f.strip() + "\n"
                                    for k, f in enumerate(rng.sample(functions, function_num)))
                sql_function_prompt = gen.sql_func_template.format(sql_funcs=sql_funcs)
            prompts.append(template.format(
                schema_str="\n\n".join(creates), sql_function_prompt=sql_function_prompt.strip(),
                db_value_prompt=db_value_prompt.strip(), complexity=complexity,
                criterion=criteria[complexity].strip(), db_engine="SQLite",
                column_count=int(geometric.geometric(0.6))))
            prompt_db.append(db_id)
    run.funnel["sql_prompts"] = len(prompts)

    replies = run.llm.generate("2_sql", prompts, run.models["sql"], n=1, max_tokens=8000)
    write_json(run.out / "step2_sql_synthesis.json",
               [{"prompt": p, "db_id": d, "response": r[0]} for p, d, r in zip(prompts, prompt_db, replies)])

    # post_process_sqls.py, __main__ block, with their functions
    sqls = []
    for prompt, db_id, (reply,) in zip(prompts, prompt_db, replies):
        if reply is None:
            continue
        with quiet():
            sql = syn.parse_response(reply)
        if sql == "":
            continue
        complexity = prompt.split("Ensure the SQL query matches the ")[1].split(" level, defined as follows:")[0]
        sqls.append({"db_id": db_id, "sql": sql, "complexity": complexity})
    run.funnel["sql_parsed"] = len(sqls)
    sqls = post.filter_select_sqls(sqls)
    run.funnel["sql_select_only"] = len(sqls)
    sqls = post.filter_executable_sqls(sqls, str(run.db_dir))
    run.funnel["sql_no_syntax_error"] = len(sqls)
    order = {}
    for k, s in enumerate(sqls):
        order.setdefault((s["db_id"], s["sql"]), k)
    post.no_timeout_synthesized_sqls = []  # their pool callback appends the queries that ran in time
    with quiet():
        post.remove_timeout_sqls_parallel(sqls, str(run.db_dir), 10, 2)
    # results arrive in completion order; restore the input order so the run is repeatable
    sqls = sorted(post.no_timeout_synthesized_sqls, key=lambda s: order[(s["db_id"], s["sql"])])
    run.funnel["sql_no_timeout"] = len(sqls)
    sqls = post.dedup_using_query_template(sqls)
    run.funnel["sql_deduplicated"] = len(sqls)
    write_json(run.out / "step2_synthetic_sqls.json", sqls)
    print(f"step 2: {len(prompts)} prompts -> {run.funnel['sql_parsed']} SQL -> {len(sqls)} after the filters",
          flush=True)
    return sqls


# ---------------------------------------------------------------------------------------------
# Step 3: stylized natural-language questions
# ---------------------------------------------------------------------------------------------

def parse_llm_response(response: str, style: str) -> dict | None:
    """Copied from post_process_questions.py (that file imports PyTorch, so it cannot be imported here)."""
    import re

    def grab(tag):
        m = re.search(rf"\[{tag}-START\](.*?)\[{tag}-END\]", response, re.DOTALL)
        return m.group(1).strip() if m else ""

    explanation, question, knowledge = grab("EXPLANATION"), grab("QUESTION"), grab("EXTERNAL-KNOWLEDGE")
    if style == "Multi-turn Dialogue":
        try:
            question = "".join("**" + list(turn.keys())[0] + "**: " + list(turn.values())[0] + "\n"
                               for turn in json.loads(question))
        except Exception:  # noqa: BLE001 - their code skips any malformed dialogue
            return None
    if explanation == "" or question == "":
        return None
    return {"question": question.strip(), "explanation": explanation.strip(), "external_knowledge": knowledge.strip()}


def step3_questions(run: Run, sqls: list[dict]) -> list[dict]:
    gq = load_upstream("omnisql_gen_question_prompts", "question_synthesis/generate_question_synthesis_prompts.py")
    template = (UPSTREAM / "question_synthesis/prompt_templates/question_synthesis_prompt.txt").read_text(encoding="utf-8")
    columns = {db: gq.extract_column_descriptions(gq.obtain_db_schema(run.db_file(db))[1])
               for db in sorted({s["db_id"] for s in sqls})}
    items = []
    for s in sqls:  # generate_question_synthesis_prompts.py, __main__ loop
        style = random.Random(f"{run.seed}-style-{s['db_id']}-{s['sql']}").choice(STYLES)  # seeded per query
        used = {c: d for c, d in columns[s["db_id"]].items() if c.lower() in s["sql"].lower()}
        if style in ("Vague", "Metaphorical"):  # these two styles come with external knowledge
            parts = (gq.steps_w_ek, gq.guidelines_w_ek, gq.instruction_w_ek, gq.output_format_w_ek)
        elif style == "Multi-turn Dialogue":
            parts = (gq.steps_multi_round, gq.guidelines_multi_round, gq.instruction_multi_round,
                     gq.output_format_multi_round)
        else:
            parts = (gq.steps_wo_ek, gq.guidelines_wo_ek, gq.instruction_wo_ek, gq.output_format_wo_ek)
        steps, guidelines, instruction, output_format = parts
        prompt = template.format(style_desc=gq.style2desc[style].strip(), engine="SQLite",
                                 column_info=json.dumps(used, indent=2, ensure_ascii=False).strip(),
                                 sql=s["sql"].strip(), steps=steps.strip(), guidelines=guidelines.strip(),
                                 output_format=output_format.strip(), instruction=instruction.strip())
        items.append({**s, "style": style, "prompt": prompt})

    replies = run.llm.generate("3_question", [it["prompt"] for it in items], run.models["question"],
                               n=run.samples, max_tokens=4000)
    write_json(run.out / "step3_question_synthesis.json",
               [{**it, "responses": rs} for it, rs in zip(items, replies)])

    from embeddings import MPNetEmbedder, central_index

    embedder, pairs, valid_counts = None, [], []
    for it, responses in zip(items, replies):
        infos = [q for q in (parse_llm_response(r, it["style"]) for r in responses if r) if q]
        valid_counts.append(len(infos))
        if not infos:
            continue
        if len(infos) == 1:
            chosen = infos[0]
        elif len(infos) == 2:  # their rule: two candidates, pick one at random
            chosen = random.Random(f"{run.seed}-pick-{it['db_id']}-{it['sql']}").choice(infos)
        else:  # three or more: the most central by embedding (semantic consistency selection)
            embedder = embedder or MPNetEmbedder()
            texts = [(q["external_knowledge"] + " " + q["question"]).strip() for q in infos]
            chosen = infos[central_index(embedder.encode(texts))]
        pairs.append({  # integrate_info() in post_process_questions.py
            "db_id": it["db_id"], "sql": it["sql"], "sql_result_column_count": it["column_count"],
            "sql_result_rows_count": it["rows"], "sql_complexity": it["complexity"],
            "question_style": it["style"], "sql_explanation": chosen["explanation"],
            "question": chosen["question"], "external_knowledge": chosen["external_knowledge"],
            "valid_candidates": len(infos)})
    write_json(run.out / "step3_question_and_sql_pairs.json", pairs)
    run.funnel["question_prompts"] = len(items)
    run.funnel["question_candidates_valid"] = sum(valid_counts)
    run.funnel["question_candidates_requested"] = len(items) * run.samples
    run.funnel["pairs"] = len(pairs)
    print(f"step 3: {len(items)} SQL queries -> {sum(valid_counts)} valid candidate questions -> "
          f"{len(pairs)} question/SQL pairs", flush=True)
    return pairs


# ---------------------------------------------------------------------------------------------
# Step 4: chain-of-thought solutions
# ---------------------------------------------------------------------------------------------

def step4_cot(run: Run, pairs: list[dict]) -> list[dict]:
    gc = load_upstream("omnisql_gen_cot_prompts", "cot_synthesis/generate_cot_synthesis_prompts.py")
    pc = load_upstream("omnisql_post_process_cot", "cot_synthesis/post_process_cot.py")
    template = (UPSTREAM / "cot_synthesis/prompt_templates/cot_synthesis_prompt_template.txt").read_text(encoding="utf-8")
    ddls = {t["db_id"]: t["ddls"] for t in json.loads((run.out / "tables.json").read_text())}
    prompts = []
    for d in pairs:  # generate_cot_synthesis_prompts.py, __main__ loop
        question = d["external_knowledge"] + "\n" + d["question"] if d["external_knowledge"] != "" else d["question"]
        prompts.append(template.format(schema="\n\n".join(ddls[d["db_id"]]), question=question,
                                       sql=gc.remove_sql_comments(d["sql"])))
    replies = run.llm.generate("4_cot", prompts, run.models["cot"], n=run.samples, max_tokens=8000)
    write_json(run.out / "step4_cot_synthesis.json",
               [{**d, "cot_synthesis_prompt": p, "responses": rs} for d, p, rs in zip(pairs, prompts, replies)])

    # post_process_cot.py, __main__ block: run every candidate's SQL (2 s limit, 20 processes)
    slots, db_files, cot_sqls = [], [], []
    for j, (d, responses) in enumerate(zip(pairs, replies)):
        for r in responses:
            if r is not None:  # a declined or failed request has no candidate to run
                slots.append((j, r))
                db_files.append(run.db_file(d["db_id"]))
                cot_sqls.append(pc.parse_response(r))
    pc.execution_results = []  # their pool callback appends here
    pc.execute_sqls_parallel(db_files, cot_sqls, 20, 2)
    results = sorted(pc.execution_results, key=lambda x: x[0])
    by_pair: dict[int, list] = {}
    for (j, cot), result in zip(slots, results):
        by_pair.setdefault(j, []).append((cot, result))

    final, too_few, empty = [], 0, 0
    for j, d in enumerate(pairs):
        votes: dict = {}
        for cot, result in by_pair.get(j, []):
            if result[-1] == 0:  # did not run
                continue
            votes.setdefault(result[-2], []).append(cot)
        if sum(len(v) for v in votes.values()) < 3:  # their rule: fewer than 3 valid candidates -> drop
            too_few += 1
            continue
        winner = max(votes, key=lambda k: len(votes[k]))
        cot = random.Random(f"{run.seed}-cot-{d['db_id']}-{d['sql']}").choice(votes[winner])
        sql = pc.parse_response(cot)
        if sql == "":
            # A reply with no SQL block "runs" as an empty query in their code and can win the vote.
            # We drop such samples rather than keep a solution without SQL (our one addition).
            empty += 1
            continue
        final.append({"db_id": d["db_id"], "sql_complexity": d["sql_complexity"],
                      "question_style": d["question_style"], "question": d["question"],
                      "external_knowledge": d["external_knowledge"], "cot": cot, "sql": sql})
    write_json(run.out / "synthetic_text2sql_dataset.json", final)
    run.funnel["cot_prompts"] = len(prompts)
    run.funnel["cot_dropped_fewer_than_3_valid"] = too_few
    run.funnel["cot_dropped_without_sql"] = empty
    run.funnel["final_samples"] = len(final)
    print(f"step 4: {len(pairs)} pairs -> {len(final)} final <database, question, SQL, chain-of-thought> samples "
          f"({too_few} dropped for fewer than 3 runnable solutions)", flush=True)
    return final


# ---------------------------------------------------------------------------------------------

def upstream_commit() -> str | None:
    try:
        return subprocess.run(["git", "-C", str(UPSTREAM.parent), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run"])
    parser.add_argument("--name", required=True, help="output folder: synthesis_output/<name>")
    parser.add_argument("--tables", type=int, default=30, help="web tables to start from (paper: 19,935)")
    parser.add_argument("--sqls-per-db", type=int, default=20, help="SQL prompts per database (paper: 300)")
    parser.add_argument("--samples", type=int, default=8, help="candidates per question and CoT prompt (paper: 8)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backend", choices=["claude", "mock"], default="claude")
    parser.add_argument("--models", choices=sorted(PRESETS),
                        help="which Claude models do the work: haiku = Haiku 5.5 everywhere; mixed = Sonnet 5.5 "
                             "builds the databases, Haiku 5.5 the rest; sonnet / opus = that model everywhere")
    for step in ("db", "sql", "question", "cot"):
        parser.add_argument(f"--model-{step}", help=f"override the preset for the {step} step")
    parser.add_argument("--budget", type=float, default=10.0, help="stop before spending more than this (USD)")
    parser.add_argument("--workers", type=int, default=8, help="requests in flight at once")
    parser.add_argument("--until", type=int, choices=[1, 2, 3, 4], default=4, help="stop after this step")
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / "downloads" / "hf"))  # embedding model (~440 MB)
    out = OUTPUT_ROOT / args.name
    out.mkdir(parents=True, exist_ok=True)

    if args.backend == "mock":
        models = dict.fromkeys(("db", "sql", "question", "cot"), "mock")
        llm = MockLLM()
    else:
        if not args.models:
            parser.error("choose --models (haiku, mixed, sonnet or opus); it decides the cost")
        models = dict(PRESETS[args.models])
        for step in models:
            models[step] = getattr(args, f"model_{step}") or models[step]
        load_env_file()
        if not os.environ.get("ANTHROPIC_API_KEY"):
            sys.exit(f"No Claude API key. Create {PROJECT_ROOT / '.env'} containing one line:\n"
                     "  ANTHROPIC_API_KEY=sk-ant-...\n(.env is git-ignored, so the key never reaches GitHub.)")
        llm = ClaudeLLM(out / "llm_cache", args.budget, args.workers)

    config_path = out / "run_config.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else {
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    config.update(backend=args.backend, models=models, tables=args.tables, sqls_per_db=args.sqls_per_db,
                  samples=args.samples, seed=args.seed, budget_usd=args.budget, python=platform.python_version(),
                  upstream_commit=upstream_commit())
    write_json(config_path, config)

    run = Run(out=out, llm=llm, models=models, n_tables=args.tables, sqls_per_db=args.sqls_per_db,
              samples=args.samples, seed=args.seed)
    try:
        db_ids = step1_databases(run)
        if args.until >= 2 and db_ids:
            sqls = step2_sql(run, db_ids)
            if args.until >= 3 and sqls:
                pairs = step3_questions(run, sqls)
                if args.until >= 4 and pairs:
                    step4_cot(run, pairs)
    except BudgetExceeded as e:
        print(f"\nSTOPPED: {e}")
    except FatalAPIError as e:
        sys.exit(f"\nSTOPPED, the API refused the request: {e}")
    finally:
        run.funnel["llm_calls_failed"] = llm.failed
        run.save_funnel()
        print(f"\nspent ${llm.spent:.2f} in total on this run (budget ${args.budget:.2f}) -> {out}")

    from report import write_report

    print(f"report -> {write_report(out)}")


if __name__ == "__main__":
    main()
