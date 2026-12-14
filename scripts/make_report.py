"""Paper vs. reproduction: a Markdown table (and a chart) from a run's scores.

    python scripts/make_report.py results/OmniSQL-7B
    python scripts/make_report.py results/OmniSQL-7B --paper-model OmniSQL-7B
    python scripts/make_report.py results/OmniSQL-{7B,14B,32B}-released --summary results/SUMMARY.md

Writes results/<run>/RESULTS.md and, if matplotlib is installed, results.png.
--summary also writes one table with all the given runs side by side.
Each benchmark is compared on the metric the paper reports for it: test-suite
accuracy (TS) for Spider dev / Syn / Realistic, execution accuracy (EX) elsewhere.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmarks import BENCHMARKS  # noqa: E402
from paper_numbers import BENCHMARK_ORDER, PAPER, paper_metric  # noqa: E402

REFERENCE_MODEL = "GPT-4o"
RELEASED = "authors-released"  # backend of runs made by scripts/import_released.py
MODE_INDEX = {"greedy": 0, "majority": 1}
MODE_LABEL = {"greedy": "greedy", "majority": "majority of 8"}

# Chart colours: categorical slots 1-3 of the default palette, validated for
# colour-blind separation (worst adjacent deltaE 9.2). Slot 3 is under 3:1 on
# white, so the chart keeps a legend and RESULTS.md always carries the table.
SURFACE, TEXT, TEXT_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = {"paper": "#2a78d6", "ours": "#eb6834", "ref": "#1baf7a"}


def our_value(score: dict | None, bench: str) -> float | None:
    if not score:
        return None
    return score.get(paper_metric(bench)) if paper_metric(bench) == "ts" else score.get("ex")


def guess_paper_model(run_info: dict) -> str:
    name = (run_info.get("model") or "").rstrip("/").split("/")[-1]
    return name if name in PAPER else "OmniSQL-7B"


def fmt(x: float | None) -> str:
    return "—" if x is None else f"{x:.1f}"


def fmt_delta(ours: float | None, paper: float | None) -> str:
    if ours is None or paper is None:
        return "—"
    d = ours - paper
    return f"{d:+.1f}"


def build_rows(scores: dict, paper_model: str) -> list[dict]:
    rows = []
    for key in BENCHMARK_ORDER:
        bench_scores = scores.get(key, {})
        row = {"key": key, "title": BENCHMARKS[key].title, "metric": paper_metric(key).upper()}
        for mode, i in MODE_INDEX.items():
            s = bench_scores.get(mode)
            row[f"ours_{mode}"] = our_value(s, key)
            row[f"paper_{mode}"] = PAPER[paper_model][key][i]
            row[f"ref_{mode}"] = PAPER[REFERENCE_MODEL][key][i]
            row[f"questions_{mode}"] = s.get("questions") if s else None
            row[f"ex_{mode}"] = s.get("ex") if s else None
        rows.append(row)
    return rows


def margin(percent: float | None, questions: int | None, bench: str) -> str:
    """95% margin of error of a sampled accuracy; '0 (all)' when the whole benchmark was used.

    Normal approximation with finite-population correction: we sample n of N
    questions without replacement, so the error shrinks to 0 as n approaches N.
    """
    if percent is None or not questions:
        return "—"
    total = BENCHMARKS[bench].size
    if questions >= total:
        return "0 (all)"
    p = percent / 100
    fpc = ((total - questions) / (total - 1)) ** 0.5
    return f"±{196 * (p * (1 - p) / questions) ** 0.5 * fpc:.1f}"


def average(rows: list[dict], field: str) -> float | None:
    values = [r[field] for r in rows]
    if any(v is None for v in values):
        return None  # only average a complete column, like the paper
    return sum(values) / len(values)


def partial_average(rows: list[dict], mode: str) -> tuple[int, float, float, float] | None:
    """(n, paper, ours, reference) averaged over only the benchmarks we scored, so the comparison stays
    like for like when some are missing (we skipped ScienceBenchmark: its database alone is 4 GB)."""
    scored = [r for r in rows if r[f"ours_{mode}"] is not None]
    if not scored or len(scored) == len(rows):
        return None
    n = len(scored)
    return (n, sum(r[f"paper_{mode}"] for r in scored) / n, sum(r[f"ours_{mode}"] for r in scored) / n,
            sum(r[f"ref_{mode}"] for r in scored) / n)


def markdown(run_dir: Path, rows: list[dict], paper_model: str, info: dict) -> str:
    backend = info.get("backend", "vllm")
    released = backend == RELEASED
    lines = [f"# OmniSQL reproduction: `{run_dir.name}` vs. the paper ({paper_model})", ""]
    sampled = bool(info.get("sample"))
    if released:
        lines += [
            "> **Re-scored, not re-generated.** The SQL in this run is the authors' own: the predictions "
            f"{paper_model} made in their experiments, which they published. We ran the paper's official "
            "scoring scripts on it on our machine. This checks the numbers in Table 4 and the scoring "
            "independently; it does not re-run the model.",
            "",
        ]
    elif backend == "claude":
        lines += [
            f"> **Claude, not OmniSQL.** `{info.get('model')}` answered the same benchmark prompts OmniSQL was "
            "given, and the paper's own scripts scored it. Claude has no temperature setting, so *greedy* here "
            "means one answer at its default sampling, and *majority* votes over 8 such answers.",
            "",
        ]
    elif backend != "vllm" or info.get("limit"):
        lines += [
            "> **NOT A MODEL RESULT.** "
            + (f"Backend `{backend}` is a wiring test. " if backend != "vllm" else "")
            + (f"Only the first {info['limit']} questions per benchmark were used. " if info.get("limit") else "")
            + "Do not quote these numbers.",
            "",
        ]
    if sampled:
        lines += [
            f"> **Mini run:** {info['sample']} questions per benchmark, chosen at random (seed "
            f"{info.get('sample_seed')}), not the full benchmarks. The ± column is the 95% margin of error "
            "from sampling: a gap to the paper smaller than the margin is consistent with the paper. "
            "The 9-benchmark average mixes benchmarks of very different sizes, so read it as rough.",
            "",
        ]
    ours_is = ("the authors' released SQL, re-scored by us with the paper's own evaluation scripts" if released
               else f"`{info.get('model')}` on the same prompts, scored with the paper's own evaluation scripts"
               if backend == "claude" else "this run, scored with the paper's own evaluation scripts")
    lines += [
        f"Accuracy in %. *Paper* = Table 4 of arXiv 2503.02240v2. *Ours* = {ours_is}.",
        "Δ = ours − paper. TS = test-suite accuracy, EX = execution accuracy.",
        "",
    ]
    for mode in MODE_INDEX:
        if all(r[f"ours_{mode}"] is None for r in rows):
            continue
        moe_head, moe_rule = (" ± (95%) |", "---:|") if sampled else ("", "")
        lines += [
            f"## {MODE_LABEL[mode].capitalize()}",
            "",
            f"| Benchmark | Metric | Questions | Paper | Ours |{moe_head} Δ | {REFERENCE_MODEL} (paper) |",
            f"|---|---|---:|---:|---:|{moe_rule}---:|---:|",
        ]
        for r in rows:
            moe = f" {margin(r[f'ours_{mode}'], r[f'questions_{mode}'], r['key'])} |" if sampled else ""
            lines.append(
                f"| {r['title']} | {r['metric']} | {r[f'questions_{mode}'] or '—'} | {fmt(r[f'paper_{mode}'])} "
                f"| **{fmt(r[f'ours_{mode}'])}** |{moe} {fmt_delta(r[f'ours_{mode}'], r[f'paper_{mode}'])} "
                f"| {fmt(r[f'ref_{mode}'])} |"
            )
        ours_avg = average(rows, f"ours_{mode}")
        paper_avg = PAPER[paper_model]["average"][MODE_INDEX[mode]]
        ref_avg = PAPER[REFERENCE_MODEL]["average"][MODE_INDEX[mode]]
        lines.append(
            f"| **Average (9)** | | | {fmt(paper_avg)} | **{fmt(ours_avg)}** |{' |' if sampled else ''} "
            f"{fmt_delta(ours_avg, paper_avg)} | {fmt(ref_avg)} |"
        )
        part = partial_average(rows, mode)
        if part:
            n, p_avg, o_avg, r_avg = part
            lines.append(f"| **Average of the {n} scored** | | | {fmt(p_avg)} | **{fmt(o_avg)}** |{' |' if sampled else ''} "
                         f"{fmt_delta(o_avg, p_avg)} | {fmt(r_avg)} |")
        lines.append("")
        ts_rows = [r for r in rows if r["metric"] == "TS" and r[f"ex_{mode}"] is not None]
        if ts_rows:
            lines.append(
                "Plain execution accuracy (EX) for the TS benchmarks: "
                + ", ".join(f"{r['title']} {r[f'ex_{mode}']:.1f}" for r in ts_rows)
                + "."
            )
            lines.append("")

    if released:
        return "\n".join(lines + released_details(info))
    if backend == "claude":
        return "\n".join(lines + claude_details(info, run_dir))
    inference = info.get("inference", {})
    too_long = sum(m.get("prompts_too_long", 0) for b in inference.values() for m in b.values())
    seconds = sum(m.get("seconds", 0) for b in inference.values() for m in b.values())
    lines += [
        "## How this run was made",
        "",
        f"- Model: `{info.get('model')}` · backend `{backend}` · GPU {', '.join(info.get('gpu') or ['n/a'])}"
        f" · dtype {info.get('dtype') or 'n/a'} · split over {info.get('tensor_parallel_size') or 'n/a'} GPU(s)",
        f"- Software: vLLM {info.get('vllm')}, PyTorch {info.get('torch')}, Transformers {info.get('transformers')}, "
        f"Python {info.get('python')}",
        f"- Decoding: greedy = temperature 0; majority = {info.get('n_samples', 8)} samples at temperature "
        f"{info.get('sampling_temperature', 0.8)}, vote by execution result (as in the paper)",
        f"- Official code: OmniSQL repo commit `{(info.get('upstream_commit') or 'unknown')[:10]}`; prompts are the "
        "pre-built ones the authors released",
        f"- Generation time: {seconds / 3600:.1f} h in total",
        f"- Prompts longer than the {info.get('max_model_len', 8192)}-token context (scored wrong): {too_long}",
        "",
        "Small differences from the paper (about a point) are expected: a different GPU and vLLM version",
        "change floating-point rounding, which can flip a few greedy answers, and majority voting samples randomly.",
        "",
    ]
    if info.get("dtype") == "float16":
        lines += [
            "This run used **float16** because the GPU has no bfloat16 (the paper used bfloat16). The authors'",
            "own README runs OmniSQL in float16 too; it adds a little extra rounding noise.",
            "",
        ]
    return "\n".join(lines)


def released_details(info: dict) -> list[str]:
    checks = [m.get("check", "") for b in info.get("imported", {}).values() for m in b.values()]
    by_prompt = sum(c.startswith("same prompts") for c in checks)
    order = (f"all {len(checks)} prediction files were compared prompt by prompt with our prompt files "
             "(same questions, same order)." if by_prompt == len(checks) else
             f"{by_prompt} of {len(checks)} prediction files were compared prompt by prompt with our prompt "
             "files (same questions, same order); the rest by question count only, because their prompt "
             "files were not on the machine that imported them.")
    return [
        "## How this run was made",
        "",
        f"- Predictions: generated by the OmniSQL authors with `{info.get('model')}` and published with their "
        f"code (`{info.get('predictions_zip')}`, SHA-256 `{(info.get('predictions_zip_sha256') or '?')[:16]}…`, "
        f"{info.get('predictions_source')}). We did not run the model.",
        f"- Order check: {order}",
        f"- Scoring: the paper's official scripts (OmniSQL repo commit `{(info.get('upstream_commit') or '?')[:10]}`)"
        f", run by us on {info.get('scored_on_cpu') or 'n/a'}, Python {info.get('python')}, SQLite "
        f"{info.get('sqlite')}; each benchmark scored twice and the second result kept, as the authors do.",
        f"- Decoding, as the authors ran it: greedy = temperature 0; majority = {info.get('n_samples', 8)} samples "
        f"at temperature {info.get('sampling_temperature', 0.8)}, vote by execution result.",
        "",
        "The SQL is identical to the authors', so the scores should match the paper almost exactly. What can",
        "still differ is the machine running the scorer. The official scorer runs 20 queries at once and",
        "treats any query that takes over 10 seconds as failed, so on a computer with few CPU cores a slow",
        "query can time out and lose its answer; in majority voting that can also change which answer wins.",
        "Queries that use the current date (`date('now')`) can also give different results on different days.",
        "",
    ]


def claude_details(info: dict, run_dir: Path) -> list[str]:
    cost, calls, served = 0.0, 0, set()
    for f in sorted((run_dir / "llm_cache").glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            cost += r.get("cost_usd", 0.0)
            calls += 1
            served.add(r.get("served_model"))
    return [
        "## How this run was made",
        "",
        f"- Model: `{info.get('model')}` through the Claude API (answers served by: "
        f"{', '.join(sorted(m for m in served if m)) or 'n/a'}); thinking switched off where the model allows it",
        "- Prompts: the pre-built benchmark prompts the authors released (the exact text OmniSQL was given); the "
        "prediction is the last ```sql block of the answer, as for OmniSQL",
        f"- Scoring: the paper's official scripts (OmniSQL repo commit `{(info.get('upstream_commit') or '?')[:10]}`)",
        f"- API calls: {calls:,}, cost ${cost:.2f} (list prices)",
        "",
    ]


def chart(run_dir: Path, rows: list[dict], paper_model: str, sample: int | None = None,
          released: bool = False, ours_label: str | None = None) -> Path | None:
    try:
        # Notebooks (Kaggle, Colab) export MPLBACKEND pointing at their inline backend, which this
        # project's environment does not have; matplotlib rejects it at import. We only write a PNG.
        os.environ["MPLBACKEND"] = "Agg"
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # a missing or broken chart library must never cost the table
        print(f"(chart skipped: {type(exc).__name__}: {exc})")
        return None
    mode = "greedy"
    shown = [r for r in rows if r[f"ours_{mode}"] is not None]
    if not shown:
        return None

    two_line = {"spider2_sqlite": "Spider2.0-\nSQLite", "sciencebenchmark": "Science-\nBenchmark",
                "spider_realistic": "Spider-\nRealistic"}
    labels = [two_line.get(r["key"], r["title"].replace(" (", "\n(")) for r in shown]
    series = [
        (f"Paper ({paper_model})", [r[f"paper_{mode}"] for r in shown], SERIES["paper"]),
        (ours_label or ("Ours (authors' SQL, re-scored)" if released else "Ours (reproduced)"),
         [r[f"ours_{mode}"] for r in shown], SERIES["ours"]),
        (f"{REFERENCE_MODEL} (paper)", [r[f"ref_{mode}"] for r in shown], SERIES["ref"]),
    ]
    width = 0.26
    fig, ax = plt.subplots(figsize=(11, 4.8), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for i, (name, values, color) in enumerate(series):
        xs = [x + (i - 1) * width for x in range(len(shown))]
        # surface-coloured edge = the 2px gap between adjacent bars
        ax.bar(xs, values, width, label=name, color=color, edgecolor=SURFACE, linewidth=1.5, zorder=3)
    ax.set_xticks(range(len(shown)), labels, fontsize=8.5, color=TEXT_2)
    ax.set_ylabel("Accuracy (%)", color=TEXT_2, fontsize=9)
    ax.set_ylim(0, 100)
    ax.tick_params(axis="y", colors=TEXT_2, labelsize=8.5)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    scope = f", mini run: {sample} random questions per benchmark" if sample else ""
    what = ("our re-scoring of the released predictions" if released
            else ours_label if ours_label else "our reproduction")
    ax.set_title(f"{paper_model}: paper vs. {what} (greedy decoding{scope})", loc="left",
                 fontsize=11, color=TEXT, pad=26)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=8.5,
              labelcolor=TEXT_2, handlelength=1.2)
    fig.tight_layout()
    out = run_dir / "results.png"
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    return out


def write_report(run_dir: Path, paper_model: str | None = None) -> Path:
    run_dir = Path(run_dir)
    scores = json.loads((run_dir / "scores.json").read_text()) if (run_dir / "scores.json").exists() else {}
    info = json.loads((run_dir / "run_info.json").read_text()) if (run_dir / "run_info.json").exists() else {}
    paper_model = paper_model or guess_paper_model(info)
    rows = build_rows(scores, paper_model)
    text = markdown(run_dir, rows, paper_model, info)
    ours_label = f"Claude ({info.get('model')})" if info.get("backend") == "claude" else None
    png = chart(run_dir, rows, paper_model, info.get("sample"), info.get("backend") == RELEASED, ours_label)
    if png:
        text += f"\n![Paper vs. ours]({png.name})\n"
    out = run_dir / "RESULTS.md"
    out.write_text(text)
    return out


def summary_cell(paper: float | None, ours: float | None) -> str:
    if ours is None:
        return f"{fmt(paper)} → —"
    return f"{fmt(paper)} → **{fmt(ours)}** ({fmt_delta(ours, paper)})"


def write_summary(run_dirs: list[Path], out: Path) -> Path:
    """One table for several runs (e.g. 7B, 14B, 32B): paper → ours (Δ) for every benchmark."""
    runs = []
    for d in map(Path, run_dirs):
        info = json.loads((d / "run_info.json").read_text()) if (d / "run_info.json").exists() else {}
        scores = json.loads((d / "scores.json").read_text()) if (d / "scores.json").exists() else {}
        model = guess_paper_model(info)
        runs.append((model, d.name, info.get("backend", "vllm"), build_rows(scores, model)))
    lines = [
        "# OmniSQL: the paper's Table 4 vs. our scores",
        "",
        "Each cell: paper → **ours** (Δ = ours − paper). Accuracy in %. TS (test-suite accuracy) for",
        "Spider dev, Spider-Syn and Spider-Realistic, EX (execution accuracy) elsewhere, as in the paper.",
        "",
    ]
    for model, name, backend, _ in runs:
        source = ("the authors' released SQL, re-scored by us with the official scripts" if backend == RELEASED
                  else f"generated by us (backend `{backend}`), scored with the official scripts")
        lines.append(f"- **{model}** (`{name}`): {source}")
    lines.append("")
    for mode in MODE_INDEX:
        if all(r[f"ours_{mode}"] is None for *_, rows in runs for r in rows):
            continue
        lines += [
            f"## {MODE_LABEL[mode].capitalize()}",
            "",
            "| Benchmark | Metric | " + " | ".join(model for model, *_ in runs) + " |",
            "|---|---|" + "---:|" * len(runs),
        ]
        first = runs[0][3]
        for i, key in enumerate(BENCHMARK_ORDER):
            cells = [summary_cell(rows[i][f"paper_{mode}"], rows[i][f"ours_{mode}"]) for *_, rows in runs]
            lines.append(f"| {first[i]['title']} | {first[i]['metric']} | " + " | ".join(cells) + " |")
        cells = [summary_cell(PAPER[model]["average"][MODE_INDEX[mode]], average(rows, f"ours_{mode}"))
                 for model, _, _, rows in runs]
        lines.append("| **Average (9)** | | " + " | ".join(cells) + " |")
        parts = [partial_average(rows, mode) for *_, rows in runs]
        if any(parts):
            n = max(p[0] for p in parts if p)
            cells = [summary_cell(p[1], p[2]) if p else "—" for p in parts]
            lines.append(f"| **Average of the {n} scored** (paper over the same benchmarks) | | " + " | ".join(cells) + " |")
        lines.append("")
    out.write_text("\n".join(lines))
    return out


def write_comparison(run_dirs: list[Path], out: Path, mode: str = "greedy") -> Path:
    """Several models on the same questions, side by side (e.g. OmniSQL's released answers vs Claude)."""
    runs = []
    for d in map(Path, run_dirs):
        info = json.loads((d / "run_info.json").read_text()) if (d / "run_info.json").exists() else {}
        scores = json.loads((d / "scores.json").read_text()) if (d / "scores.json").exists() else {}
        name = (info.get("model") or d.name).rstrip("/").split("/")[-1]
        label = f"{name} (authors' answers)" if info.get("backend") == RELEASED else name
        runs.append((label, build_rows(scores, guess_paper_model(info)), info))
    samples = {info.get("sample") for _, _, info in runs}
    scope = (f"the same {samples.pop()} random questions per benchmark (seed 42)" if len(samples) == 1 and None not in samples
             else "the questions each run used")
    L = [f"# Same questions, different models ({MODE_LABEL[mode]})", "",
         f"Every column answers {scope}, and every answer is scored by the paper's own scripts. "
         "TS for Spider dev / Syn / Realistic, EX elsewhere, as in the paper. The ± is the 95% margin of error "
         f"from sampling. The last column is GPT-4o on the *full* benchmark, from the paper, for reference.", "",
         "| Benchmark | Metric | " + " | ".join(label for label, _, _ in runs) + f" | {REFERENCE_MODEL} (paper) |",
         "|---|---|" + "---:|" * (len(runs) + 1)]
    for i, key in enumerate(BENCHMARK_ORDER):
        first = runs[0][1][i]
        cells = []
        for _, rows, _ in runs:
            r = rows[i]
            v = r[f"ours_{mode}"]
            cells.append("—" if v is None else f"{v:.1f} {margin(v, r[f'questions_{mode}'], key)}".replace(" 0 (all)", ""))
        L.append(f"| {first['title']} | {first['metric']} | " + " | ".join(cells) + f" | {fmt(first[f'ref_{mode}'])} |")
    done = [i for i in range(len(BENCHMARK_ORDER)) if all(rows[i][f"ours_{mode}"] is not None for _, rows, _ in runs)]
    if done:
        avgs = [sum(rows[i][f"ours_{mode}"] for i in done) / len(done) for _, rows, _ in runs]
        ref = sum(runs[0][1][i][f"ref_{mode}"] for i in done) / len(done)
        L.append(f"| **Average of the {len(done)} benchmarks scored by all** | | " + " | ".join(f"**{a:.1f}**" for a in avgs)
                 + f" | {ref:.1f} |")
    L.append("")
    out.write_text("\n".join(L))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", type=Path, nargs="+", metavar="run_dir")
    parser.add_argument("--paper-model", choices=sorted(PAPER))
    parser.add_argument("--summary", type=Path, metavar="FILE",
                        help="also write one table comparing all the given runs, e.g. results/SUMMARY.md")
    parser.add_argument("--compare", type=Path, metavar="FILE",
                        help="write a side-by-side table of the given runs' own scores (same questions)")
    args = parser.parse_args()
    if args.compare:
        print(write_comparison(args.run_dirs, args.compare))
        return
    for run_dir in args.run_dirs:
        print(write_report(run_dir, args.paper_model))
    if args.summary:
        print(write_summary(args.run_dirs, args.summary))


if __name__ == "__main__":
    main()
