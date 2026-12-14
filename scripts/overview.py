"""One page with every result of the project: RESULTS_OVERVIEW.md at the project root.

    python scripts/overview.py

Assembled from the result files (rerun it whenever a score is added): the paper's Table 4 re-scored,
OmniSQL vs Claude on the same questions, our synthetic dataset, its quality check, and what it all cost.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from make_report import write_comparison, write_summary  # noqa: E402

RESULTS = ROOT / "results"
SYNTH = ROOT / "synthesis_output" / "mini"


def body(md: str) -> str:
    """A generated Markdown file without its first heading line."""
    lines = md.splitlines()
    return "\n".join(lines[1:]).strip() if lines and lines[0].startswith("# ") else md.strip()


def section(md_path: Path, start: str, stop: str | None) -> str:
    if not md_path.exists():
        return "_not generated yet_"
    text = md_path.read_text()
    if start not in text:
        return "_not generated yet_"
    part = text.split(start, 1)[1]
    if stop and stop in part:
        part = part.split(stop, 1)[0]
    return (start + part).strip()


def spend() -> list[tuple[str, float, int]]:
    rows = []
    for label, folder in [("Data synthesis (Sonnet 5.5 + Haiku 5.5)", SYNTH / "llm_cache"),
                          ("Quality check (Sonnet 5.5 judge)", SYNTH / "judge" / "llm_cache"),
                          ("Claude Haiku 5.5 on the benchmarks", RESULTS / "claude-haiku-5-5-sample100" / "llm_cache"),
                          ("Claude Sonnet 5.5 on the benchmarks", RESULTS / "claude-sonnet-5-5-sample100" / "llm_cache")]:
        cost, calls = 0.0, 0
        for f in folder.glob("*.jsonl"):
            for line in f.read_text(encoding="utf-8").splitlines():
                try:
                    cost += json.loads(line).get("cost_usd", 0.0)
                    calls += 1
                except json.JSONDecodeError:
                    pass
        rows.append((label, cost, calls))
    return rows


def main() -> None:
    from run_eval import collect_scores

    for run in RESULTS.iterdir():  # include benchmarks finished while a scoring job is still running
        if run.is_dir() and (run / "run_info.json").exists():
            collect_scores(run)
    tmp = Path(tempfile.mkdtemp())
    released = [RESULTS / f"OmniSQL-{s}-released" for s in ("7B", "14B", "32B") if (RESULTS / f"OmniSQL-{s}-released").exists()]
    same_q = [d for d in (RESULTS / "OmniSQL-7B-released-sample100", RESULTS / "OmniSQL-32B-released-sample100",
                          RESULTS / "claude-haiku-5-5-sample100", RESULTS / "claude-sonnet-5-5-sample100") if d.exists()]
    L = ["# OmniSQL (arXiv 2503.02240): everything we ran, in one page", "",
         "FYP reproduction without a GPU. Details and how to rerun: `README.md`; plain-language explanation: "
         "`docs/EXPLANATION.md`. ScienceBenchmark is left out (its database is a 4 GB download), so averages are "
         "over the same 8 benchmarks for the paper and for us.", ""]

    L += ["## 1. The paper's main results (Table 4), re-scored", "",
          "The answers OmniSQL gave in the authors' own runs (they published all of them), scored again on our "
          "machine with the paper's own scripts. Cell: paper → **ours** (difference).", ""]
    if released:
        L += [body(write_summary(released, tmp / "summary.md").read_text()), ""]
    L += ["## 2. Same questions: OmniSQL vs Claude", "",
          "100 random questions per benchmark (the same ones for every model), the same prompt, the same scoring.", ""]
    if same_q:
        L += [body(write_comparison(same_q, tmp / "compare.md").read_text()), ""]

    L += ["## 3. Our synthetic dataset (paper Section 3, Tables 2 and 3)", "",
          "The paper's four-step pipeline with its own prompts and filters, Claude as the language model.", "",
          section(SYNTH / "DATASET.md", "## What survived each step", "## Databases").replace("## ", "### "), "",
          section(SYNTH / "DATASET.md", "## Databases", "## Complexity").replace("## ", "### "), "",
          "Examples, styles and complexity mix: `synthesis_output/mini/DATASET.md`.", ""]

    L += ["## 4. Data quality judged by an LLM (paper Section 4.5.1, Figure 3)", "",
          section(SYNTH / "judge" / "QUALITY.md", "Judge:", None), ""]

    rows = spend()
    L += ["## 5. Cost (Claude API, list prices)", "", "| Part | Calls | Cost |", "|---|---:|---:|"]
    L += [f"| {label} | {calls:,} | ${cost:.2f} |" for label, cost, calls in rows]
    L += [f"| **Total** | {sum(c for _, _, c in rows):,} | **${sum(c for _, c, _ in rows):.2f}** |", "",
          "Re-scoring OmniSQL's released answers and the demo's benchmark tab cost nothing: they run locally on CPU.", "",
          "## 6. Demo", "", "```bash", ".venv/bin/python -I webapp/server.py     # then open http://127.0.0.1:8765", "```", ""]
    out = ROOT / "RESULTS_OVERVIEW.md"
    out.write_text("\n".join(L))
    print(out)


if __name__ == "__main__":
    main()
