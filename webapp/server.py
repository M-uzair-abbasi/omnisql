"""Demo web app: OmniSQL's real answers, Claude's answers, your own questions, and our synthetic data.

    .venv/bin/python -I webapp/server.py          # then open http://127.0.0.1:8765

Tab 1 shows any benchmark question with the answer key, OmniSQL's answer (the predictions the authors
released; we did not run the model) and Claude's answer where we have one, each run on the real database.
Tab 2 lets you ask your own question about any database: Claude answers with the paper's exact prompt
(OmniSQL itself would need a GPU). Tab 3 browses the dataset our synthesis pipeline made.

Safety: listens on 127.0.0.1 only; databases are chosen from a fixed list (never a client path) and opened
read-only with a 10-second limit; the API key stays in this process (read from .env), never sent to the page.
"""

from __future__ import annotations

import json
import random
import sys
import zipfile
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "synthesis")]

from benchmarks import BENCHMARKS  # noqa: E402
from demo import PROMPT_TEMPLATE, gold_for, question_from_prompt, run_sql, schema_prompt  # noqa: E402
from import_released import DEFAULT_ZIP, FOLDER_SUFFIX, THEIR_FILE, ZIP_ROOT  # noqa: E402
from omnisql_infer import parse_response  # noqa: E402
from paper_numbers import BENCHMARK_ORDER  # noqa: E402

HOST, PORT = "127.0.0.1", 8765
SYNTH_RUN = ROOT / "synthesis_output" / "mini"
MAX_ROWS = 50
ASK_MODELS = ["claude-sonnet-5-5", "claude-haiku-5-5"]
# The real OmniSQL-7B, 4-bit (GGUF), served by Ollama on this laptop's CPU: slow but genuine.
OLLAMA = "http://127.0.0.1:11434"
OMNISQL_LOCAL = "hf.co/mradermacher/OmniSQL-7B-GGUF:Q4_K_M"
LOCAL_LABEL = "omnisql-7b-local"
MAX_PROMPT_TOKENS = 7000  # OmniSQL's context is 8,192 tokens; leave room for the answer


# ---------------------------------------------------------------- data access (cached, read-only)

def db_file(bench_key: str, db_id: str) -> Path:
    bench = BENCHMARKS[bench_key]
    return bench.path(bench.db_path) / db_id / f"{db_id}.sqlite"


def bench_has_data(bench_key: str) -> bool:
    bench = BENCHMARKS[bench_key]
    return bench.path(bench.prompts).exists() and bench.path(bench.gold).exists() and bench.path(bench.db_path).exists()


@lru_cache(maxsize=None)
def prompts(bench_key: str) -> list[dict]:
    bench = BENCHMARKS[bench_key]
    return json.loads(bench.path(bench.prompts).read_text())


@lru_cache(maxsize=4)
def released(bench_key: str, size: str = "7B") -> list[dict]:
    member = f"{ZIP_ROOT}/OmniSQL-{size}_{FOLDER_SUFFIX[bench_key]}/{THEIR_FILE['greedy']}"
    with zipfile.ZipFile(DEFAULT_ZIP) as zf:
        return json.loads(zf.read(member))


@lru_cache(maxsize=None)
def claude_answers(bench_key: str) -> dict[str, dict[int, str]]:
    """model -> {question index -> reply}, from results/claude-*-sample100 runs."""
    out = {}
    for run in sorted((ROOT / "results").glob("claude-*-sample*")):
        preds, idx = run / bench_key / "greedy.json", run / bench_key / "subset" / "indices.json"
        if preds.exists() and idx.exists():
            replies = [d["responses"][0] for d in json.loads(preds.read_text())]
            out[run.name.rsplit("-sample", 1)[0]] = dict(zip(json.loads(idx.read_text()), replies))
    return out


@lru_cache(maxsize=1)
def synthetic() -> list[dict]:
    path = SYNTH_RUN / "synthetic_text2sql_dataset.json"
    return json.loads(path.read_text()) if path.exists() else []


def synth_db(db_id: str) -> Path:
    return SYNTH_RUN / "synthetic_sqlite_databases" / db_id / f"{db_id}.sqlite"


@lru_cache(maxsize=1)
def databases() -> dict[str, tuple[str, Path]]:
    """key -> (label, file): the only databases the page may name."""
    dbs = {}
    for db_id in sorted({d["db_id"] for d in synthetic()}):
        dbs[f"synth:{db_id}"] = (f"Our synthetic data: {db_id}", synth_db(db_id))
    for key in ("bird_dev", "spider_dev", "ehrsql", "sciencebenchmark", "spider2_sqlite"):
        bench = BENCHMARKS[key]
        root = bench.path(bench.db_path)
        if root.exists():
            for d in sorted(p for p in root.iterdir() if (p / f"{p.name}.sqlite").exists()):
                dbs[f"{key}:{d.name}"] = (f"{bench.title}: {d.name}", d / f"{d.name}.sqlite")
    return dbs


def result_json(result) -> dict:
    if isinstance(result, str):
        return {"error": result}
    cols, rows = result
    return {"columns": cols, "rows": [[str(v) if v is not None else None for v in r] for r in rows[:MAX_ROWS]],
            "total_rows": len(rows)}


def run_and_compare(path: Path, sql: str, gold_rows) -> dict:
    result = run_sql(path, sql)
    out = result_json(result)
    if gold_rows is not None and not isinstance(result, str):
        out["correct"] = set(map(tuple, result[1])) == gold_rows  # the scorer's rule: same set of rows
    return out


# ---------------------------------------------------------------- Claude (server side only)

_client = None


def claude(model: str, prompt: str) -> str:
    global _client
    if _client is None:
        import anthropic
        from pipeline import load_env_file

        load_env_file()
        _client = anthropic.Anthropic(max_retries=4)
    from claude_llm import FALLBACK_BETA, thinking_settings

    with _client.beta.messages.stream(model=model, max_tokens=8000, betas=[FALLBACK_BETA], fallbacks="default",
                                      messages=[{"role": "user", "content": prompt}],
                                      **thinking_settings(model)) as stream:
        message = stream.get_final_message()
    if message.stop_reason == "refusal":
        return "(Claude declined to answer this request.)"
    return "".join(b.text for b in message.content if b.type == "text")


def local_models() -> list[str]:
    """[LOCAL_LABEL] when Ollama is running and has the OmniSQL model, else []."""
    import urllib.request

    try:
        with urllib.request.urlopen(f"{OLLAMA}/api/tags", timeout=2) as r:
            names = {m.get("name") for m in json.load(r).get("models", [])}
        return [LOCAL_LABEL] if OMNISQL_LOCAL in names else []
    except OSError:
        return []


def ollama_answer(prompt: str) -> str:
    """The real OmniSQL-7B: the paper's chat format and greedy decoding (temperature 0), as in its infer.py."""
    import urllib.request

    # keep_alive: stay in memory for an hour, so only the first question of a demo waits for loading
    body = json.dumps({"model": OMNISQL_LOCAL, "messages": [{"role": "user", "content": prompt}], "stream": False,
                       "keep_alive": "60m",
                       "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 2048}}).encode()
    req = urllib.request.Request(f"{OLLAMA}/api/chat", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)["message"]["content"]


# ---------------------------------------------------------------- API

def api_benchmarks(_q) -> object:
    out = []
    for k in BENCHMARK_ORDER:
        has = bench_has_data(k)
        answers = claude_answers(k) if has else {}
        out.append({"key": k, "title": BENCHMARKS[k].title, "size": BENCHMARKS[k].size, "has_data": has,
                    "claude_models": sorted(answers),
                    "claude_indices": sorted(next(iter(answers.values()), {}).keys())})
    return out


def api_item(q) -> object:
    key = q.get("bench", "")
    if key not in BENCHMARKS or not bench_has_data(key):
        raise ValueError("that benchmark's data is not downloaded yet")
    items = prompts(key)
    index = int(q["index"]) if q.get("index", "").isdigit() else random.randrange(len(items))
    index = max(0, min(index, len(items) - 1))
    db_id, gold_sql = gold_for(BENCHMARKS[key], index)
    path = db_file(key, db_id)
    gold = run_sql(path, gold_sql) if gold_sql else None
    gold_rows = set(map(tuple, gold[1])) if gold is not None and not isinstance(gold, str) else None
    omni = released(key)[index]["responses"][0]
    answers = [{"who": "OmniSQL-7B", "note": "the authors' released answer (we did not run the model)",
                "reply": omni, "sql": parse_response(omni)}]
    for model, by_index in claude_answers(key).items():
        if index in by_index:
            answers.append({"who": model, "note": "Claude on the same prompt", "reply": by_index[index],
                            "sql": parse_response(by_index[index])})
    for a in answers:
        a["result"] = run_and_compare(path, a["sql"], gold_rows)
    return {"bench": key, "title": BENCHMARKS[key].title, "index": index, "total": len(items), "db_id": db_id,
            "question": question_from_prompt(items[index]["input_seq"]), "gold_sql": gold_sql,
            "gold_result": result_json(gold) if gold is not None else None, "answers": answers,
            "note": None if gold_sql else "This benchmark checks answers against stored result tables, not SQL."}


def api_databases(_q) -> object:
    return {"databases": [{"key": k, "label": label} for k, (label, _) in databases().items()],
            "models": local_models() + ASK_MODELS}


def api_ask(body) -> object:
    key, question, model = body.get("db"), (body.get("question") or "").strip(), body.get("model")
    if key not in databases():
        raise ValueError("unknown database")
    if model not in ASK_MODELS + local_models():
        raise ValueError("unknown model")
    if not question or len(question) > 2000:
        raise ValueError("ask a question (up to 2,000 characters)")
    path = databases()[key][1]
    prompt = PROMPT_TEMPLATE.format(db_engine="SQLite", db_details=schema_prompt(path), question=question)
    if model == LOCAL_LABEL:
        if len(prompt) / 3.5 > MAX_PROMPT_TOKENS:  # about 3.5 characters per token
            raise ValueError("This database's schema is too long for OmniSQL's 8,192-token context. "
                             "Pick a smaller one, e.g. a Spider or BIRD database.")
        reply = ollama_answer(prompt)
    else:
        reply = claude(model, prompt)
    sql = parse_response(reply)
    return {"model": model, "reply": reply, "sql": sql, "result": result_json(run_sql(path, sql))}


def api_synth(q) -> object:
    data = synthetic()
    if not data:
        raise ValueError("no synthetic dataset yet (run synthesis/pipeline.py)")
    index = int(q["index"]) if q.get("index", "").isdigit() else random.randrange(len(data))
    index = max(0, min(index, len(data) - 1))
    d = data[index]
    return {"index": index, "total": len(data), **d, "result": result_json(run_sql(synth_db(d["db_id"]), d["sql"]))}


GET = {"/api/benchmarks": api_benchmarks, "/api/item": api_item, "/api/databases": api_databases,
       "/api/synth": api_synth}
POST = {"/api/ask": api_ask}


class Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, body: bytes, ctype: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, fn, arg) -> None:
        try:
            self._send(200, json.dumps(fn(arg), ensure_ascii=False).encode(), "application/json")
        except (ValueError, KeyError) as exc:
            self._send(400, json.dumps({"error": str(exc)}).encode(), "application/json")
        except SystemExit as exc:  # demo.connect_read_only on a missing file
            self._send(404, json.dumps({"error": str(exc)}).encode(), "application/json")
        except Exception as exc:  # noqa: BLE001 - show the message on the page instead of a blank 500
            self._send(500, json.dumps({"error": f"{type(exc).__name__}: {exc}"}).encode(), "application/json")

    def do_GET(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        if url.path in ("/", "/index.html"):
            self._send(200, (Path(__file__).parent / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif url.path in GET:
            self._json(GET[url.path], {k: v[0] for k, v in parse_qs(url.query).items()})
        else:
            self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")

    def do_POST(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        if url.path not in POST:
            self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
            return
        length = min(int(self.headers.get("Content-Length") or 0), 100_000)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            body = {}
        self._json(POST[url.path], body)

    def log_message(self, fmt, *args) -> None:  # keep the terminal quiet
        pass


if __name__ == "__main__":
    print(f"OmniSQL demo on http://{HOST}:{PORT}  (Ctrl-C to stop)")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
