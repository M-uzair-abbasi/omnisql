"""LLM-as-judge quality check of synthesized data (paper Section 4.5.1, Figure 3), with Claude as the judge.

    python synthesis/judge.py --run mini --model claude-sonnet-5-5 --ours 100 --bird 100 --budget 10
    python synthesis/judge.py --run wiring --backend mock --ours 5 --bird 5          # $0 wiring test

The paper had GPT-4o rate 1,000 SynSQL-2.5M samples and 1,000 BIRD samples on 16 criteria in four aspects,
using four prompts published in the repository (GPT_evaluation/prompts). We use those four prompts word for
word as the instructions, and append the data being judged, since the prompts leave its place open:

  database      (db_quality.txt)     the database schema
  question      (input_quality.txt)  the schema and the question
  SQL query     (sql_quality.txt)    the SQL query
  data sample   (adherence.txt)      the schema, the question and the SQL query

Each criterion gets Excellent / Good / Average / Poor, scored with the paper's Equation 1:
(1.0 x Excellent + 0.75 x Good + 0.5 x Average + 0.25 x Poor) / number of ratings.
We judge our samples and, for comparison as in the paper, the same number of BIRD dev samples. A database is
judged once and its rating counts for every sample drawn from it.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from claude_llm import PRICES, BudgetExceeded, ClaudeLLM, FatalAPIError, MockLLM  # noqa: E402

PROJECT_ROOT = HERE.parent
PROMPTS = PROJECT_ROOT / "upstream" / "OmniSQL" / "GPT_evaluation" / "prompts"
BIRD_DIR = PROJECT_ROOT / "upstream" / "OmniSQL" / "train_and_evaluate" / "data" / "bird" / "dev_20240627"
OUTPUT_ROOT = PROJECT_ROOT / "synthesis_output"
ASPECTS = {"database": "db_quality.txt", "question": "input_quality.txt", "sql": "sql_quality.txt",
           "sample": "adherence.txt"}
WEIGHTS = {"excellent": 1.0, "good": 0.75, "average": 0.5, "poor": 0.25}  # paper Equation 1

# Paper Figure 3 (GPT-4o judge), read from the chart: (SynSQL-2.5M, BIRD)
PAPER = {
    "Normalization Compliance": (0.737, 0.696), "Field Definition": (0.681, 0.633),
    "Relationships Between Tables": (0.831, 0.765), "Schema Complexity": (0.730, 0.698),
    "Unambiguous Phrasing": (0.940, 0.707), "Consistency with Database Schema": (0.852, 0.809),
    "Proper Grammar": (0.993, 0.760), "Real-world Relevance": (0.878, 0.793),
    "SQL Correctness": (0.883, 0.774), "SQL Efficiency": (0.684, 0.646),
    "SQL Maintainability": (0.915, 0.735), "SQL Security": (0.780, 0.813),
    "Result Alignment": (0.913, 0.854), "Structural Alignment": (0.932, 0.856),
    "Efficiency of Solution": (0.872, 0.862), "Answer Adherence": (0.904, 0.824),
}


def criteria_of(prompt_text: str) -> list[str]:
    return re.findall(r'"([^"]+)": \["level", "explanation"\]', prompt_text)


def schema_ddl(db_file: Path) -> str:
    con = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True)
    try:
        return "\n\n".join(sql for (sql,) in con.execute("SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL"))
    finally:
        con.close()


def load_samples(run_dir: Path, n_ours: int, n_bird: int, seed: int) -> list[dict]:
    """Our final samples and BIRD dev samples, in one shape: dataset, db_id, schema, question, sql."""
    samples = []
    final = json.loads((run_dir / "synthetic_text2sql_dataset.json").read_text())
    ddls = {t["db_id"]: "\n\n".join(t["ddls"]) for t in json.loads((run_dir / "tables.json").read_text())}
    for d in random.Random(f"{seed}-ours").sample(final, min(n_ours, len(final))):
        samples.append({"dataset": "ours", "db_id": d["db_id"], "schema": ddls[d["db_id"]],
                        "question": d["question"], "knowledge": d["external_knowledge"], "sql": d["sql"]})
    if n_bird:
        dev = BIRD_DIR / "dev.json"
        if not dev.exists():
            sys.exit(f"{dev} is missing: the BIRD comparison needs the benchmark data (./setup_cpu.sh), or use --bird 0")
        bird = json.loads(dev.read_text())
        bird_ddls = {}
        for d in random.Random(f"{seed}-bird").sample(bird, min(n_bird, len(bird))):
            if d["db_id"] not in bird_ddls:
                bird_ddls[d["db_id"]] = schema_ddl(BIRD_DIR / "dev_databases" / d["db_id"] / f"{d['db_id']}.sqlite")
            samples.append({"dataset": "bird", "db_id": d["db_id"], "schema": bird_ddls[d["db_id"]],
                            "question": d["question"], "knowledge": d.get("evidence", ""), "sql": d["SQL"]})
    return samples


def question_text(s: dict) -> str:
    q = f"**Question:**\n{s['question']}"
    return q + (f"\n\n**External Knowledge:**\n{s['knowledge']}" if s["knowledge"] else "")


def build_requests(samples: list[dict]) -> list[dict]:
    """One request per (aspect, item). The schema comes first in a cached block, so requests about the same
    database re-read it from the cache; the database aspect is judged once per database."""
    instructions = {aspect: (PROMPTS / f).read_text(encoding="utf-8").strip() for aspect, f in ASPECTS.items()}
    requests, seen_db = [], set()
    for idx, s in enumerate(samples):
        schema_block = {"type": "text", "text": f"**Database Schema:**\n```sql\n{s['schema']}\n```",
                        "cache_control": {"type": "ephemeral"}}
        jobs = []
        if (s["dataset"], s["db_id"]) not in seen_db:
            seen_db.add((s["dataset"], s["db_id"]))
            jobs.append(("database", [schema_block]))
        jobs.append(("question", [schema_block, {"type": "text", "text": question_text(s)}]))
        jobs.append(("sql", [{"type": "text", "text": f"**SQL Query:**\n```sql\n{s['sql']}\n```"}]))
        jobs.append(("sample", [schema_block, {"type": "text", "text": question_text(s)
                                               + f"\n\n**SQL Query:**\n```sql\n{s['sql']}\n```"}]))
        for aspect, content in jobs:
            requests.append({"sample": idx, "aspect": aspect, "group": f"{aspect}|{s['dataset']}|{s['db_id']}",
                             "prompt": {"system": instructions[aspect], "content": content}})
    return requests


def parse_ratings(reply: str | None, expected: list[str]) -> dict | None:
    if not reply:
        return None
    from json_repair import loads as repair_loads

    blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", reply, re.DOTALL) or re.findall(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", reply, re.DOTALL)
    for block in reversed(blocks):
        try:
            data = repair_loads(block)
        except Exception:  # noqa: BLE001 - try the next candidate block
            continue
        if isinstance(data, dict) and any(c in data for c in expected):
            ratings = {}
            for c in expected:
                value = data.get(c)
                level = (value[0] if isinstance(value, list) and value else value) if value is not None else None
                if isinstance(level, str) and level.strip().lower() in WEIGHTS:
                    ratings[c] = [level.strip().capitalize(), value[1] if isinstance(value, list) and len(value) > 1 else ""]
            return ratings or None
    return None


def score_table(samples: list[dict], requests: list[dict], replies: list) -> tuple[dict, list, int]:
    criteria = {a: criteria_of((PROMPTS / f).read_text(encoding="utf-8")) for a, f in ASPECTS.items()}
    db_rating = {}  # (dataset, db_id) -> ratings, counted for every sample from that database
    per_sample = defaultdict(dict)
    judgements, unparsed = [], 0
    for req, (reply,) in zip(requests, replies):
        s = samples[req["sample"]]
        ratings = parse_ratings(reply, criteria[req["aspect"]])
        if ratings is None:
            unparsed += 1
            continue
        judgements.append({"dataset": s["dataset"], "db_id": s["db_id"], "aspect": req["aspect"],
                           "question": s["question"], "sql": s["sql"], "ratings": ratings})
        if req["aspect"] == "database":
            db_rating[(s["dataset"], s["db_id"])] = ratings
        else:
            per_sample[req["sample"]].update(ratings)
    scores = defaultdict(lambda: defaultdict(list))  # dataset -> criterion -> weights
    for idx, s in enumerate(samples):
        merged = dict(db_rating.get((s["dataset"], s["db_id"]), {}))
        merged.update(per_sample.get(idx, {}))
        for criterion, (level, _) in merged.items():
            scores[s["dataset"]][criterion].append(WEIGHTS[level.lower()])
    table = {ds: {c: sum(v) / len(v) for c, v in by_c.items()} for ds, by_c in scores.items()}
    return table, judgements, unparsed


def chart(path: Path, table: dict, model: str) -> Path | None:
    try:
        os.environ["MPLBACKEND"] = "Agg"
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # noqa: BLE001 - the table matters, the chart is a bonus
        print(f"(chart skipped: {exc})")
        return None
    criteria = list(PAPER)
    synth, bird, surface, text2, grid = "#2a78d6", "#eb6834", "#fcfcfb", "#52514e", "#e4e3df"
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.4), dpi=200, sharey=True)
    fig.patch.set_facecolor(surface)
    panels = [("Paper: GPT-4o judges SynSQL-2.5M and BIRD", [PAPER[c][0] for c in criteria], [PAPER[c][1] for c in criteria],
               "SynSQL-2.5M", "BIRD"),
              (f"Ours: {model} judges our data and BIRD dev", [table.get("ours", {}).get(c) for c in criteria],
               [table.get("bird", {}).get(c) for c in criteria], "Our synthetic data", "BIRD dev")]
    ys = list(range(len(criteria)))[::-1]
    for ax, (title, a, b, la, lb) in zip(axes, panels):
        ax.set_facecolor(surface)
        for y, va, vb in zip(ys, a, b):
            if va is not None and vb is not None:
                ax.plot([va, vb], [y, y], color=grid, linewidth=2, zorder=1)
        ax.scatter([v for v in a if v is not None], [y for y, v in zip(ys, a) if v is not None], s=46, color=synth,
                   edgecolor=surface, linewidth=1.5, zorder=3, label=la)
        ax.scatter([v for v in b if v is not None], [y for y, v in zip(ys, b) if v is not None], s=46, color=bird,
                   edgecolor=surface, linewidth=1.5, zorder=3, label=lb)
        ax.set_xlim(0.25, 1.0)
        ax.set_title(title, loc="left", fontsize=10, color="#0b0b0b")
        ax.grid(axis="x", color=grid, linewidth=0.8, zorder=0)
        ax.tick_params(colors=text2, labelsize=8.5, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(grid)
        ax.set_xlabel("Score (Equation 1: Excellent 1.0 ... Poor 0.25)", fontsize=8.5, color=text2)
        ax.legend(loc="lower left", frameon=False, fontsize=8.5, labelcolor=text2)
    axes[0].set_yticks(ys, criteria, fontsize=8.5, color=text2)
    fig.tight_layout()
    fig.savefig(path, facecolor=surface)
    plt.close(fig)
    return path


def write_markdown(out: Path, table: dict, model: str, n: dict, unparsed: int, cost: float, mock: bool) -> Path:
    L = ["# Data quality judged by an LLM (paper Section 4.5.1, Figure 3)", ""]
    if mock:
        L += ["> **WIRING TEST, NOT A RESULT.** The judge replies are canned (`--backend mock`).", ""]
    L += [f"Judge: `{model}` (the paper used GPT-4o). Samples: {n.get('ours', 0)} of ours, {n.get('bird', 0)} from "
          "BIRD dev (the paper: 1,000 SynSQL-2.5M and 1,000 BIRD). The four judging prompts are the authors' own "
          "(`GPT_evaluation/prompts`). Score = (1.0 x Excellent + 0.75 x Good + 0.5 x Average + 0.25 x Poor) / ratings.",
          "", "| Aspect | Criterion | SynSQL-2.5M (paper, GPT-4o) | BIRD (paper, GPT-4o) | **Ours** (Claude judge) | BIRD dev (Claude judge) |",
          "|---|---|---:|---:|---:|---:|"]
    aspect_of = {}
    for aspect, f in ASPECTS.items():
        for c in criteria_of((PROMPTS / f).read_text(encoding="utf-8")):
            aspect_of[c] = aspect
    fmt = lambda v: "—" if v is None else f"{v:.3f}"  # noqa: E731
    for c, (p_syn, p_bird) in PAPER.items():
        L.append(f"| {aspect_of.get(c, '')} | {c} | {p_syn:.3f} | {p_bird:.3f} | **{fmt(table.get('ours', {}).get(c))}** "
                 f"| {fmt(table.get('bird', {}).get(c))} |")
    ours, bird = table.get("ours", {}), table.get("bird", {})
    both = [c for c in PAPER if c in ours and c in bird]
    wins = sum(ours[c] > bird[c] for c in both)
    paper_wins = sum(PAPER[c][0] > PAPER[c][1] for c in PAPER)
    L += ["", f"Synthetic data rated above BIRD on **{wins} of {len(both)}** criteria by our judge "
          f"(the paper: {paper_wins} of 16 by GPT-4o).",
          f"Replies the judge left unparseable: {unparsed}. Judge cost: ${cost:.2f}.", "",
          "Read the comparison as the paper's experiment repeated at small scale with a different judge: the "
          "judge's own taste moves every number, so compare our two columns with each other (same judge), and "
          "the paper's two columns with each other.", ""]
    path = out / "QUALITY.md"
    path.write_text("\n".join(L))
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="synthesis_output/<run>")
    parser.add_argument("--model", choices=sorted(PRICES), help="the judge (required for real runs)")
    parser.add_argument("--ours", type=int, default=100, help="our samples to judge")
    parser.add_argument("--bird", type=int, default=100, help="BIRD dev samples to judge (0 = skip)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget", type=float, default=10.0, help="stop before spending more than this (USD)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--backend", choices=["claude", "mock"], default="claude")
    args = parser.parse_args()

    run_dir = OUTPUT_ROOT / args.run
    out = run_dir / "judge"
    out.mkdir(parents=True, exist_ok=True)
    if args.backend == "mock":
        llm, model = MockLLM(), "mock"
    else:
        if not args.model:
            parser.error("choose the judge with --model; it decides the cost")
        from pipeline import load_env_file

        load_env_file()
        if not os.environ.get("ANTHROPIC_API_KEY"):
            sys.exit(f"No Claude API key in {PROJECT_ROOT / '.env'}")
        llm, model = ClaudeLLM(out / "llm_cache", args.budget, args.workers), args.model

    samples = load_samples(run_dir, args.ours, args.bird, args.seed)
    requests = build_requests(samples)
    print(f"judging {sum(s['dataset'] == 'ours' for s in samples)} of our samples and "
          f"{sum(s['dataset'] == 'bird' for s in samples)} BIRD samples: {len(requests)} requests to {model}")
    try:
        replies = llm.generate("judge", [r["prompt"] for r in requests], model, n=1, max_tokens=4000,
                               groups=[r["group"] for r in requests])
    except BudgetExceeded as e:
        sys.exit(f"STOPPED: {e}")
    except FatalAPIError as e:
        sys.exit(f"STOPPED, the API refused the request: {e}")
    table, judgements, unparsed = score_table(samples, requests, replies)
    (out / "judgements.json").write_text(json.dumps(judgements, indent=2, ensure_ascii=False))
    counts = {ds: sum(s["dataset"] == ds for s in samples) for ds in ("ours", "bird")}
    md = write_markdown(out, table, model, counts, unparsed, llm.spent, args.backend == "mock")
    png = chart(out / "quality.png", table, model)
    if png:
        md.write_text(md.read_text() + f"\n![Quality: paper vs ours]({png.name})\n")
    print(f"spent ${llm.spent:.2f} -> {md}")


if __name__ == "__main__":
    main()
