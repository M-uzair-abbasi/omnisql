"""The project's results as one shareable HTML page (the same content as RESULTS_OVERVIEW.md).

    python scripts/results_page.py OUT.html
"""

from __future__ import annotations

import base64
import html
import json
import re
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "synthesis")]

from make_report import MODE_INDEX, REFERENCE_MODEL, build_rows, margin  # noqa: E402
from overview import spend  # noqa: E402
from paper_numbers import BENCHMARK_ORDER  # noqa: E402
from report import PAPER_DB, PAPER_SQL, database_stats, initial_stats, sql_features  # noqa: E402

RESULTS, SYNTH = ROOT / "results", ROOT / "synthesis_output" / "mini"
e = html.escape


def load(p: Path, default):
    if p.name == "scores.json" and p.parent.exists():
        from run_eval import collect_scores

        return collect_scores(p.parent)  # include benchmarks finished while a scoring job is still running
    return json.loads(p.read_text()) if p.exists() else default


def num(v, d=1):
    return "—" if v is None else f"{v:.{d}f}"


def delta(o, p):
    if o is None or p is None:
        return ""
    d = o - p
    cls = "ok" if abs(d) <= 0.5 else ("up" if d > 0 else "down")
    return f'<span class="d {cls}">{d:+.1f}</span>'


def table4() -> str:
    sizes = [s for s in ("7B", "14B", "32B") if (RESULTS / f"OmniSQL-{s}-released").exists()]
    runs = {s: build_rows(load(RESULTS / f"OmniSQL-{s}-released" / "scores.json", {}), f"OmniSQL-{s}") for s in sizes}
    out = []
    for mode in MODE_INDEX:
        head = "".join(f'<th colspan="2">OmniSQL-{s}</th>' for s in sizes)
        sub = "".join("<th>Paper</th><th>Ours</th>" for _ in sizes)
        rows = []
        for i, key in enumerate(BENCHMARK_ORDER):
            if key == "sciencebenchmark":
                continue
            r0 = runs[sizes[0]][i]
            cells = "".join(f'<td>{num(runs[s][i][f"paper_{mode}"])}</td><td class="ours">{num(runs[s][i][f"ours_{mode}"])} '
                            f'{delta(runs[s][i][f"ours_{mode}"], runs[s][i][f"paper_{mode}"])}</td>' for s in sizes)
            rows.append(f'<tr><th scope="row">{e(r0["title"])} <span class="m">{r0["metric"]}</span></th>{cells}</tr>')
        avg = []
        for s in sizes:
            sc = [r for r in runs[s] if r["key"] != "sciencebenchmark" and r[f"ours_{mode}"] is not None]
            if sc:
                p = sum(r[f"paper_{mode}"] for r in sc) / len(sc)
                o = sum(r[f"ours_{mode}"] for r in sc) / len(sc)
                avg.append(f'<td>{num(p)}</td><td class="ours">{num(o)} {delta(o, p)}<div class="n">{len(sc)} scored</div></td>')
            else:
                avg.append("<td>—</td><td>—</td>")
        rows.append(f'<tr class="avg"><th scope="row">Average of the scored benchmarks</th>{"".join(avg)}</tr>')
        label = "Greedy (one answer per question)" if mode == "greedy" else "Majority of 8 (vote by execution result)"
        out.append(f'<h3>{label}</h3><div class="tw"><table><thead><tr><th></th>{head}</tr><tr><th></th>{sub}</tr></thead>'
                   f'<tbody>{"".join(rows)}</tbody></table></div>')
    return "".join(out)


def compare() -> str:
    names = [("OmniSQL-7B-released-sample100", "OmniSQL-7B"), ("OmniSQL-32B-released-sample100", "OmniSQL-32B"),
             ("claude-haiku-5-5-sample100", "Claude Haiku 5.5"), ("claude-sonnet-5-5-sample100", "Claude Sonnet 5.5")]
    runs = [(label, build_rows(load(RESULTS / d / "scores.json", {}), "OmniSQL-7B")) for d, label in names if (RESULTS / d).exists()]
    if not runs:
        return "<p>Not scored yet.</p>"
    head = "".join(f"<th>{e(label)}</th>" for label, _ in runs) + f"<th>{REFERENCE_MODEL}<div class='n'>paper, full set</div></th>"
    rows = []
    for i, key in enumerate(BENCHMARK_ORDER):
        if key == "sciencebenchmark":
            continue
        vals = [rr[i]["ours_greedy"] for _, rr in runs]
        best = max((v for v in vals if v is not None), default=None)
        cells = ""
        for (_, rr), v in zip(runs, vals):
            q = rr[i]["questions_greedy"]
            cls = ' class="best"' if v is not None and v == best else ""
            cells += f"<td{cls}>{num(v)}<div class='n'>{e(margin(v, q, key)) if v is not None else ''}</div></td>"
        r0 = runs[0][1][i]
        rows.append(f'<tr><th scope="row">{e(r0["title"])} <span class="m">{r0["metric"]}</span></th>{cells}<td>{num(r0["ref_greedy"])}</td></tr>')
    done = [i for i, k in enumerate(BENCHMARK_ORDER) if all(rr[i]["ours_greedy"] is not None for _, rr in runs)]
    if done:
        avgs = "".join(f"<td><strong>{num(sum(rr[i]['ours_greedy'] for i in done) / len(done))}</strong></td>" for _, rr in runs)
        ref = sum(runs[0][1][i]["ref_greedy"] for i in done) / len(done)
        rows.append(f'<tr class="avg"><th scope="row">Average of the {len(done)} scored by all</th>{avgs}<td>{num(ref)}</td></tr>')
    return f'<div class="tw"><table><thead><tr><th></th>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def dataset() -> str:
    funnel = load(SYNTH / "funnel.json", {})
    steps = [("web_tables", "Web tables (from the authors' 19,935)"), ("databases_built", "SQLite databases built"),
             ("sql_prompts", "SQL prompts"), ("sql_deduplicated", "SQL queries kept after the filters"),
             ("question_candidates_valid", "Candidate questions (8 per query)"), ("pairs", "Question/SQL pairs"),
             ("final_samples", "Final samples with chain of thought")]
    flow = "".join(f'<li><span class="v">{funnel[k]:,}</span><span>{e(t)}</span></li>' for k, t in steps if k in funnel)
    synthesized = load(SYNTH / "step1_schema_synthesis.json", [])
    db_ids = [d["db_id"] for d in load(SYNTH / "step1_databases.json", []) if d.get("built")]
    before, after = initial_stats(synthesized), database_stats(SYNTH / "synthetic_sqlite_databases", db_ids)
    dbrows = "".join(f"<tr><th scope='row'>{e(n)}</th><td>{v[0]:,}</td>" + "".join(f"<td>{x:.2f}</td>" for x in v[1:]) + "</tr>"
                     for n, *v in PAPER_DB)
    for label, s in (("Ours, before enhancement", before), ("Ours", after)):
        if s:
            dbrows += f"<tr class='ours-row'><th scope='row'>{label}</th><td>{s[0]}</td>" + "".join(f"<td>{x:.2f}</td>" for x in s[1:]) + "</tr>"
    final = load(SYNTH / "synthetic_text2sql_dataset.json", [])
    sqlrows = "".join(f"<tr><th scope='row'>{e(n)}</th>" + "".join(f"<td>{x:.2f}</td>" for x in v) + "</tr>" for n, *v in PAPER_SQL)
    if final:
        names = {}
        for d in db_ids:
            con = sqlite3.connect(f"file:{SYNTH / 'synthetic_sqlite_databases' / d / (d + '.sqlite')}?mode=ro", uri=True)
            names[d] = {r[0].lower() for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            con.close()
        f = [sql_features(x["sql"], names.get(x["db_id"], set())) for x in final]

        def avg(k):
            return sum(len(v[k]) if isinstance(v[k], list) else v[k] for v in f) / len(f)

        sqlrows += (f"<tr class='ours-row'><th scope='row'>Ours ({len(final)} queries)</th><td>{avg('tables'):.2f}</td>"
                    f"<td>{avg('joins'):.2f}</td><td>{avg('functions'):.2f}</td><td>{avg('tokens'):.2f}</td></tr>")
    return (f'<ol class="flow">{flow}</ol>'
            '<h3>Databases (paper Table 2)</h3><div class="tw"><table><thead><tr><th></th><th># DB</th><th>Tables/DB</th>'
            f'<th>Columns/DB</th><th>Primary keys/DB</th><th>Foreign keys/DB</th></tr></thead><tbody>{dbrows}</tbody></table></div>'
            '<h3>SQL queries (paper Table 3)</h3><div class="tw"><table><thead><tr><th></th><th>Tables per SQL</th><th>Joins per SQL</th>'
            f'<th>Functions per SQL</th><th>Tokens per SQL</th></tr></thead><tbody>{sqlrows}</tbody></table></div>')


def quality() -> str:
    md = SYNTH / "judge" / "QUALITY.md"
    if not md.exists():
        return "<p>Not judged yet.</p>"
    text = md.read_text()
    rows = []
    for line in text.splitlines():
        m = re.match(r"\| (database|question|sql|sample) \| ([^|]+) \| ([\d.]+) \| ([\d.]+) \| \*\*([\d.]+|—)\*\* \| ([\d.]+|—) \|", line)
        if m:
            aspect, crit, ps, pb, ours, bird = m.groups()
            win = ours != "—" and bird != "—" and float(ours) > float(bird)
            rows.append(f"<tr><td class='m'>{aspect}</td><th scope='row'>{e(crit.strip())}</th><td>{ps}</td><td>{pb}</td>"
                        f"<td class='ours{' best' if win else ''}'>{ours}</td><td>{bird}</td></tr>")
    summary = re.search(r"rated above BIRD on \*\*(\d+ of \d+)\*\* criteria by our judge \(the paper: (\d+ of 16)", text)
    lead = (f"<p class='lead-num'>Our data is rated above BIRD on <strong>{summary.group(1)}</strong> criteria by a Claude judge. "
            f"The paper: {summary.group(2)} by GPT-4o.</p>") if summary else ""
    img = SYNTH / "judge" / "quality.png"
    pic = (f"<img alt='Dot plot of the 16 quality scores: the paper (GPT-4o judge) on the left, ours (Claude judge) on the right' "
           f"src='data:image/png;base64,{base64.b64encode(img.read_bytes()).decode()}'>") if img.exists() else ""
    return (lead + "<div class='tw'><table><thead><tr><th>Aspect</th><th>Criterion</th><th>SynSQL-2.5M<div class='n'>paper, GPT-4o</div></th>"
            "<th>BIRD<div class='n'>paper, GPT-4o</div></th><th>Ours<div class='n'>Claude judge</div></th><th>BIRD dev<div class='n'>Claude judge</div></th>"
            f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>{pic}")


def costs() -> str:
    rows = spend()
    body = "".join(f"<tr><th scope='row'>{e(label)}</th><td>{calls:,}</td><td>${cost:.2f}</td></tr>" for label, cost, calls in rows)
    total = sum(cost for _, cost, _ in rows)
    return (f"<div class='tw'><table><thead><tr><th></th><th>API calls</th><th>Cost</th></tr></thead><tbody>{body}"
            f"<tr class='avg'><th scope='row'>Total</th><td>{sum(c for *_, c in rows):,}</td><td>${total:.2f}</td></tr></tbody></table></div>")


CSS = """
:root{--bg:#f6f7f9;--paper:#ffffff;--ink:#16191d;--ink2:#4a525c;--muted:#7a838e;--line:#dfe3e8;--accent:#2a78d6;
--up:#1a7f4b;--up-bg:#e4f3ea;--down:#b3261e;--down-bg:#fbe7e5;--ok-bg:#eef1f5;--hl:#eaf2fc;
--sans:"IBM Plex Sans",system-ui,sans-serif;--mono:"IBM Plex Mono",ui-monospace,monospace}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#111316;--paper:#181b1f;--ink:#eef0f3;--ink2:#b4bcc6;
--muted:#87909b;--line:#2c3138;--accent:#6aa7f2;--up:#5cc48b;--up-bg:#14301f;--down:#f08a80;--down-bg:#3a1a17;--ok-bg:#22272e;--hl:#1b2a3d;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#111316;--paper:#181b1f;--ink:#eef0f3;--ink2:#b4bcc6;--muted:#87909b;--line:#2c3138;--accent:#6aa7f2;
--up:#5cc48b;--up-bg:#14301f;--down:#f08a80;--down-bg:#3a1a17;--ok-bg:#22272e;--hl:#1b2a3d;color-scheme:dark}
body{background:var(--bg);color:var(--ink);font:15px/1.55 var(--sans)}
.wrap{max-width:980px;margin:0 auto;padding-block:32px 64px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
header .eyebrow{font:500 12px/1 var(--mono);letter-spacing:.08em;text-transform:uppercase;color:var(--accent)}
h1{font-size:30px;line-height:1.15;margin:10px 0 8px;text-wrap:balance}
header p{color:var(--ink2);max-width:68ch;margin:0}
h2{font-size:20px;margin:44px 0 6px;text-wrap:balance}h3{font-size:15px;margin:22px 0 8px;color:var(--ink2)}
section>p{max-width:70ch;color:var(--ink2)}
.tw{overflow-x:auto;background:var(--paper);border:1px solid var(--line);border-radius:8px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:14px}
th,td{padding:7px 12px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
thead th{font-size:12px;color:var(--muted);font-weight:600;vertical-align:bottom}
tbody th{text-align:left;font-weight:500}
tr:last-child>*{border-bottom:0}
.m{font:500 11px var(--mono);color:var(--muted);text-align:left}
.n{font:400 11px var(--mono);color:var(--muted)}
.ours{font-weight:600}.best{background:var(--hl)}
.avg th,.avg td{border-top:2px solid var(--line);font-weight:600}
.ours-row th,.ours-row td{background:var(--hl);font-weight:600}
.d{font:600 11px var(--mono);padding:1px 6px;border-radius:999px;margin-left:4px}
.d.ok{background:var(--ok-bg);color:var(--ink2)}.d.up{background:var(--up-bg);color:var(--up)}.d.down{background:var(--down-bg);color:var(--down)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;margin-top:18px}
.card{background:var(--paper);border:1px solid var(--line);border-radius:8px;padding:14px 16px;min-width:0}
.card b{display:block;font-size:13px;color:var(--accent);margin-bottom:4px}.card span{color:var(--ink2);font-size:14px}
.flow{list-style:none;padding:0;margin:14px 0 0;display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:8px}
.flow li{background:var(--paper);border:1px solid var(--line);border-radius:8px;padding:10px 12px;display:flex;flex-direction:column;gap:2px}
.flow .v{font:600 20px var(--mono)}.flow li span:last-child{font-size:12px;color:var(--ink2)}
.lead-num{font-size:16px;color:var(--ink)}
img{display:block;margin-top:14px;border-radius:8px;border:1px solid var(--line);background:#fcfcfb}
ul.notes{color:var(--ink2);padding-left:18px;max-width:72ch}ul.notes li{margin:4px 0}
code{font:13px var(--mono);background:var(--ok-bg);padding:1px 5px;border-radius:4px}
"""


def main(out: Path) -> None:
    parts = [
        "<title>OmniSQL Reproduction Results</title>",
        '<meta name="claude:viewport-fit-sides" content="cover">',
        '<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>',
        '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap">',
        f"<style>{CSS}</style>",
        '<div class="wrap"><header><div class="eyebrow">FYP · arXiv 2503.02240 · no GPU</div>',
        "<h1>OmniSQL, reproduced without a GPU</h1>",
        "<p>We implemented every part of <em>OmniSQL: Synthesizing High-quality Text-to-SQL Data at Scale</em> that does not "
        "need a GPU, and used the authors' released models for the one part that does (training). All scoring uses the "
        "paper's own scripts. ScienceBenchmark is left out (its database is a 4 GB download), so averages cover the same "
        "benchmarks for the paper and for us.</p>",
        '<div class="grid">'
        '<div class="card"><b>Paper Table 4</b><span>OmniSQL\'s published answers, re-scored on our machine with the official scorers</span></div>'
        '<div class="card"><b>Paper Section 3</b><span>The four-step data synthesis pipeline, run end to end with Claude</span></div>'
        '<div class="card"><b>Paper Figure 3</b><span>The quality check with the authors\' judging prompts, Claude as the judge</span></div>'
        '<div class="card"><b>Beyond the paper</b><span>Claude Haiku 5.5 and Sonnet 5.5 against OmniSQL on the same questions</span></div>'
        "</div></header>",
        "<section><h2>1. The paper's main results hold up</h2><p>The answers OmniSQL-7B, 14B and 32B gave in the authors' own "
        "runs (they published all of them), scored again on our laptop. A grey difference is within half a point; 27 of 48 "
        "cells match exactly. On EHRSQL we traced every gap question by question: queries that ran past the "
        "scorer's 10-second limit on our slower 4-core laptop. Spider2.0-SQLite has the heaviest queries and loses 1 to "
        "4 of its 135 questions, consistent with the same timeouts (not traced one by one). A dash means not scored yet.</p>",
        table4(), "</section>",
        "<section><h2>2. OmniSQL vs Claude on the same questions</h2><p>100 random questions per benchmark, the same ones for "
        "every model, the same prompt OmniSQL was given, the same scoring. The small grey number is the 95% margin of error "
        "from sampling 100 questions; the highlighted cell is the best score in each row.</p>", compare(), "</section>",
        "<section><h2>3. Our synthetic dataset</h2><p>The paper's pipeline with its own prompts and filters, Claude as the "
        "language model: web table → database → SQL at 4 complexity levels → question in 9 styles → chain of thought checked "
        "by execution voting. Claude builds bigger databases and more complex SQL than the paper's open models.</p>",
        dataset(), "</section>",
        "<section><h2>4. Data quality, judged by an LLM</h2>", quality(), "</section>",
        "<section><h2>5. What it cost</h2>", costs(),
        "<p>Re-scoring OmniSQL's answers costs nothing: it runs locally on CPU.</p></section>",
        "<section><h2>6. Where we differ from the paper</h2><ul class='notes'>"
        "<li>No training (6 days on 8 A800 GPUs); we use the released OmniSQL models.</li>"
        "<li>We re-score the authors' generated SQL rather than generating it again; that needs a GPU.</li>"
        "<li>Synthesis uses Claude instead of open models, at Claude's default temperature (1.0, the only one it accepts) "
        "instead of 0.8, and at small scale: 30 web tables instead of 19,935.</li>"
        "<li>The quality judge is Claude Sonnet 5.5 instead of GPT-4o, on 100 + 100 samples instead of 1,000 + 1,000.</li>"
        "<li>ScienceBenchmark is not re-scored.</li>"
        "<li>The authors score every benchmark twice and keep the second result (so slow first reads do not time out). "
        "To finish in time, our last runs (Spider dev, Spider-Syn and Spider-Realistic) were scored once; they still match "
        "the paper to within 0.2 points.</li></ul>"
        "<p>Code, data and every intermediate file: the project repository (<code>README.md</code>, "
        "<code>RESULTS_OVERVIEW.md</code>, <code>docs/EXPLANATION.md</code>).</p></section></div>",
    ]
    out.write_text("\n".join(parts))
    print(out)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
