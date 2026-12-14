"""Reproduce Table 4: run OmniSQL on the nine benchmarks, score it with the paper's own scorers.

    python scripts/run_eval.py all                                  # 7B, all nine, greedy + majority-of-8
    python scripts/run_eval.py all --benchmarks bird_dev spider_dev # just some
    python scripts/run_eval.py all --modes greedy                   # skip the 8-sample pass
    python scripts/run_eval.py all --limit 20 --backend mock-gold   # wiring test, no GPU needed
    python scripts/run_eval.py infer ...                            # GPU step only
    python scripts/run_eval.py score ...                            # CPU step only (re-score saved predictions)

Two phases, in separate processes on purpose:
  1. infer  - load the model once; write predictions per benchmark in upstream's
              JSON format (each item + "responses" + "pred_sqls").
  2. score  - for each benchmark and mode, a fresh Python process runs upstream's
              scorer inside upstream/OmniSQL/train_and_evaluate. Those scripts use
              relative paths and fork 20 worker processes; forking a process that
              holds a GPU engine is asking for a hang.

All greedy runs happen before any sampling run, so if the GPU session ends early
the greedy column of the table is already complete.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmarks import BENCHMARKS, PROJECT_ROOT, TEST_SUITE_DIR, TRAIN_EVAL_DIR, Benchmark  # noqa: E402
from omnisql_infer import GREEDY, SAMPLING, parse_response  # noqa: E402
from paper_numbers import BENCHMARK_ORDER  # noqa: E402

RESULTS_ROOT = PROJECT_ROOT / "results"
MODES = {
    # our name: (prediction file, upstream scorer mode, sampling settings)
    "greedy": ("greedy", "greedy_search", GREEDY),
    "majority": ("sampling", "major_voting", SAMPLING),
}


# ----------------------------------------------------------------------------
# run folders and (optionally) first-N subsets
# ----------------------------------------------------------------------------

def run_name(args) -> str:
    if args.run_name:
        return args.run_name
    name = args.model.rstrip("/").split("/")[-1]
    if args.backend not in ("vllm", "claude"):  # (a Claude model's name already says what it is)
        name += f"-{args.backend}"  # a mock run can never be mistaken for the model
    if args.limit:
        name += f"-limit{args.limit}"
    if args.sample:
        name += f"-sample{args.sample}"
    return name


def select_indices(bench: Benchmark, total: int, limit: int | None, sample: int | None,
                   seed: int) -> list[int] | None:
    """Which questions to use; None = the whole benchmark.

    --limit N   the first N (wiring tests only: BIRD's first 100 come from one or two databases)
    --sample N  N chosen at random with a fixed seed, so a mini run is fair and repeatable.
                The seed string includes the benchmark name; string seeds are hashed with
                SHA-512 by `random`, so the choice is identical on every machine.
    """
    if limit:
        return list(range(min(limit, total)))
    if sample and sample < total:
        return sorted(random.Random(f"{seed}-{bench.key}").sample(range(total), sample))
    return None


def bench_paths(bench: Benchmark, run_dir: Path, limit: int | None = None,
                sample: int | None = None, seed: int = 42) -> dict[str, str]:
    """Absolute paths the scorer needs. For a subset, prompts and gold files are cut to match."""
    p = {
        "prompts": str(bench.path(bench.prompts)),
        "gold": str(bench.path(bench.gold)),
        "db_path": str(bench.path(bench.db_path)),
        "ts_db_path": str(bench.path(bench.ts_db_path)) if bench.ts_db_path else "",
        "gold_result_dir": str(bench.path(bench.gold_result_dir)) if bench.gold_result_dir else "",
        "eval_standard": str(bench.path(bench.eval_standard)) if bench.eval_standard else "",
    }
    all_prompts = json.loads(Path(p["prompts"]).read_text())
    keep = select_indices(bench, len(all_prompts), limit, sample, seed)
    if keep is None:
        return p

    sub = run_dir / bench.key / "subset"
    sub.mkdir(parents=True, exist_ok=True)
    (sub / "indices.json").write_text(json.dumps(keep))  # which questions, for anyone checking
    prompts = [all_prompts[i] for i in keep]
    (sub / "prompts.json").write_text(json.dumps(prompts, indent=2, ensure_ascii=False))
    p["prompts"] = str(sub / "prompts.json")

    gold_src = Path(p["gold"])
    gold_dst = sub / gold_src.name
    if bench.scorer == "spider":  # "<SQL>\t<db_id>" per line
        all_lines = gold_src.read_text().splitlines(keepends=True)
        gold_dst.write_text("".join(all_lines[i] for i in keep))
    else:
        all_gold = json.loads(gold_src.read_text())
        gold = [all_gold[i] for i in keep]
        gold_dst.write_text(json.dumps(gold, indent=2, ensure_ascii=False))
        if bench.scorer == "spider2.0":
            ids = {g["instance_id"] for g in gold}
            rows = [line for line in Path(p["eval_standard"]).read_text().splitlines()
                    if line.strip() and json.loads(line)["instance_id"] in ids]
            std = sub / Path(p["eval_standard"]).name
            std.write_text("\n".join(rows) + "\n")
            p["eval_standard"] = str(std)
    # evaluate_bird picks the gold-SQL field by checking for "bird" in the path.
    if ("bird" in str(gold_dst)) != ("bird" in p["gold"]):
        raise SystemExit(f"run folder name breaks upstream's 'bird' path check: {gold_dst}")
    p["gold"] = str(gold_dst)
    return p


def pred_file(run_dir: Path, bench: Benchmark, mode: str) -> Path:
    return run_dir / bench.key / f"{MODES[mode][0]}.json"


def predictions_complete(path: Path, expected: int, n: int) -> bool:
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError:
        return False
    return len(data) == expected and all(len(d.get("pred_sqls", [])) == n for d in data)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    tmp.replace(path)


# ----------------------------------------------------------------------------
# phase 1: inference
# ----------------------------------------------------------------------------

def environment_info(args) -> dict:
    def version(pkg: str) -> str | None:
        try:
            return metadata.version(pkg)
        except metadata.PackageNotFoundError:
            return None

    gpu = None
    try:
        import torch

        if torch.cuda.is_available():
            gpu = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except ImportError:
        pass
    try:
        upstream_commit = subprocess.run(
            ["git", "-C", str(TRAIN_EVAL_DIR.parent), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        upstream_commit = None
    return {
        "model": args.model,
        "backend": args.backend,
        "limit": args.limit,
        "sample": args.sample,
        "sample_seed": args.sample_seed if args.sample else None,
        "n_samples": args.n,
        "sampling_temperature": SAMPLING["temperature"],
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": args.gpu_mem,
        "enforce_eager": args.eager,
        "seed": args.seed,
        "gpu": gpu,
        "python": platform.python_version(),
        "vllm": version("vllm"),
        "torch": version("torch"),
        "transformers": version("transformers"),
        "upstream_commit": upstream_commit,
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def make_generator(args, run_dir: Path):
    from omnisql_infer import ClaudeGenerator, MockGenerator, VLLMGenerator

    if args.backend == "claude":
        if not args.model.startswith("claude-"):
            raise SystemExit("--backend claude needs --model claude-haiku-5-5, claude-sonnet-5-5 or claude-opus-5-5")
        return ClaudeGenerator(args.model, run_dir / "llm_cache", args.budget, args.workers)
    if args.backend == "vllm":
        return VLLMGenerator(
            args.model,
            tensor_parallel_size=args.tp,
            gpu_memory_utilization=args.gpu_mem,
            max_model_len=args.max_model_len,
            enforce_eager=args.eager,
            seed=args.seed,
            dtype=args.dtype,
        )
    return MockGenerator(args.backend.removeprefix("mock-"))


def run_infer(args, benches: list[Benchmark], run_dir: Path) -> None:
    missing = [b.key for b in benches if not b.path(b.prompts).exists()]
    if missing:
        raise SystemExit(f"prompt files missing for {missing}. Run ./setup_gpu.sh first (it downloads the data).")

    info_path = run_dir / "run_info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else environment_info(args)
    info.setdefault("inference", {})
    generator = None  # loaded lazily, so a fully-resumed run never touches the GPU

    for mode in args.modes:
        settings = dict(MODES[mode][2])
        if mode == "majority":
            settings["n"] = args.n
        for bench in benches:
            paths = bench_paths(bench, run_dir, args.limit, args.sample, args.sample_seed)
            items = json.loads(Path(paths["prompts"]).read_text())
            out = pred_file(run_dir, bench, mode)
            if not args.force and predictions_complete(out, len(items), settings["n"]):
                print(f"[skip] {bench.key:17} {mode:8} predictions already saved")
                continue
            if generator is None:
                print(f"loading {args.model} ({args.backend}) ...", flush=True)
                generator = make_generator(args, run_dir)
                info["dtype"] = getattr(generator, "dtype", None)
                info["tensor_parallel_size"] = getattr(generator, "tensor_parallel_size", None)
            print(f"[run ] {bench.key:17} {mode:8} {len(items)} questions x {settings['n']}", flush=True)
            started = time.time()
            replies, stats = generator.generate(items, settings["n"], settings["temperature"])
            seconds = time.time() - started
            results = [
                {**item, "responses": r, "pred_sqls": [parse_response(x) for x in r]}
                for item, r in zip(items, replies, strict=True)
            ]
            write_json(out, results)
            info["inference"].setdefault(bench.key, {})[mode] = {
                "questions": len(items),
                "n": settings["n"],
                "temperature": settings["temperature"],
                "seconds": round(seconds, 1),
                "prompts_too_long": len(stats.too_long),
                "output_budget_capped": stats.capped,
            }
            write_json(info_path, info)
            note = f", {len(stats.too_long)} prompt(s) longer than the context (scored wrong)" if stats.too_long else ""
            print(f"[done] {bench.key:17} {mode:8} {seconds / 60:.1f} min{note}", flush=True)
    write_json(info_path, info)


# ----------------------------------------------------------------------------
# phase 2: scoring (each benchmark/mode in its own process)
# ----------------------------------------------------------------------------

def run_score(args, benches: list[Benchmark], run_dir: Path) -> dict:
    if any(b.scorer == "spider" for b in benches) and not (TEST_SUITE_DIR / "evaluation.py").exists():
        raise SystemExit(f"{TEST_SUITE_DIR} is missing; the Spider scorers need it. Run ./setup_gpu.sh.")

    env = dict(os.environ)
    # upstream's Spider scorer shells out to `python3`; make that this interpreter.
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    for mode in args.modes:
        for bench in benches:
            pred = pred_file(run_dir, bench, mode)
            score_path = run_dir / bench.key / f"score_{mode}.json"
            if not pred.exists():
                print(f"[miss] {bench.key:17} {mode:8} no predictions yet")
                continue
            if score_path.exists() and not args.force:
                print(f"[skip] {bench.key:17} {mode:8} already scored")
                continue
            print(f"[score] {bench.key:17} {mode:8} ...", end=" ", flush=True)
            log_path = run_dir / bench.key / f"score_{mode}.log"
            cmd = [sys.executable, "-I", str(Path(__file__).resolve()), "score-one",
                   "--run-dir", str(run_dir), "--bench", bench.key, "--mode", mode]
            if args.limit:
                cmd += ["--limit", str(args.limit)]
            if args.sample:
                cmd += ["--sample", str(args.sample), "--sample-seed", str(args.sample_seed)]
            if args.no_warmup:
                cmd.append("--no-warmup")
            with open(log_path, "w") as log:
                proc = subprocess.run(cmd, cwd=TRAIN_EVAL_DIR, env=env, stdout=log, stderr=subprocess.STDOUT)
            if proc.returncode != 0 or not score_path.exists():
                print(f"FAILED (see {log_path})")
                continue
            score = json.loads(score_path.read_text())
            ts = f"  TS {score['ts']:.1f}" if score.get("ts") is not None else ""
            print(f"EX {score['ex']:.1f}{ts}")
    return collect_scores(run_dir)


def collect_scores(run_dir: Path) -> dict:
    scores: dict[str, dict] = {}
    for key in BENCHMARK_ORDER:
        for mode in MODES:
            path = run_dir / key / f"score_{mode}.json"
            if path.exists():
                scores.setdefault(key, {})[mode] = json.loads(path.read_text())
    write_json(run_dir / "scores.json", scores)
    return scores


def score_one(args) -> None:
    """Runs inside TRAIN_EVAL_DIR in a fresh process. Calls upstream's scorer, unchanged."""
    bench = BENCHMARKS[args.bench]
    run_dir = Path(args.run_dir)
    paths = bench_paths(bench, run_dir, args.limit, args.sample, args.sample_seed)
    pred = str(pred_file(run_dir, bench, args.mode))
    scorer_mode = MODES[args.mode][1]

    os.chdir(TRAIN_EVAL_DIR)
    sys.path.insert(0, str(TRAIN_EVAL_DIR))

    def once() -> dict:
        if bench.scorer == "bird":
            import evaluate_bird

            acc, _ = evaluate_bird.run_eval(paths["gold"], pred, paths["db_path"], scorer_mode, True)
            return {"ex": acc, "ts": None}
        if bench.scorer == "spider":
            import evaluate_spider

            ex, ts = evaluate_spider.run_spider_eval(
                paths["gold"], pred, paths["db_path"], paths["ts_db_path"], scorer_mode, True
            )
            return {"ex": ex, "ts": ts}
        import evaluate_spider2

        acc, _ = evaluate_spider2.evaluate(
            scorer_mode, paths["gold_result_dir"], paths["eval_standard"],
            paths["gold"], pred, paths["db_path"], True,
        )
        return {"ex": acc, "ts": None}

    started = time.time()
    if not args.no_warmup:
        once()  # upstream scores twice and keeps the second ("warm up"), so cold disk
        # reads do not trip the 10-second per-query timeout. We do the same.
    raw = once()
    as_percent = {k: (None if v is None else round(100 * v, 2)) for k, v in raw.items()}
    write_json(run_dir / bench.key / f"score_{args.mode}.json", {
        "benchmark": bench.key,
        "mode": args.mode,
        **as_percent,
        "questions": len(json.loads(Path(pred).read_text())),
        "scorer": f"upstream {bench.scorer} ({scorer_mode})",
        "seconds": round(time.time() - started, 1),
    })


# ----------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["all", "infer", "score", "score-one"])
    parser.add_argument("--model", default="seeklhy/OmniSQL-7B")
    parser.add_argument("--benchmarks", nargs="+", default=BENCHMARK_ORDER, choices=BENCHMARK_ORDER)
    parser.add_argument("--modes", nargs="+", default=["greedy", "majority"], choices=list(MODES))
    parser.add_argument("--n", type=int, default=8, help="samples for majority voting (paper: 8)")
    parser.add_argument("--limit", type=int, help="first N questions per benchmark (wiring tests only)")
    parser.add_argument("--sample", type=int,
                        help="mini run: N random questions per benchmark (fixed seed, fair and repeatable)")
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--backend", default="vllm", choices=["vllm", "claude", "mock-gold", "mock-empty"],
                        help="claude = a Claude model answers the same prompts (comparison, needs .env)")
    parser.add_argument("--budget", type=float, default=10.0, help="claude only: stop before spending more (USD)")
    parser.add_argument("--workers", type=int, default=8, help="claude only: requests in flight at once")
    parser.add_argument("--run-name", help="results/<run-name>; default derives from model/backend/limit")
    parser.add_argument("--gpu-mem", type=float, default=0.90, help="vLLM gpu_memory_utilization")
    parser.add_argument("--tp", type=int, default=0,
                        help="GPUs to split the model over; 0 = automatic (2 on Kaggle's T4 x2)")
    parser.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16"],
                        help="auto = bfloat16 if the GPU supports it (paper), else float16 (T4)")
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--eager", action="store_true", help="disable CUDA graphs (upstream default; slower)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true", help="redo work that is already saved")
    parser.add_argument("--no-warmup", action="store_true", help="score once instead of twice")
    # internal (score-one)
    parser.add_argument("--run-dir")
    parser.add_argument("--bench")
    parser.add_argument("--mode", choices=list(MODES))
    args = parser.parse_args()

    if args.limit and args.sample:
        parser.error("use --limit (wiring test) or --sample (mini run), not both")
    if args.command == "score-one":
        score_one(args)
        return

    benches = [BENCHMARKS[k] for k in args.benchmarks]
    run_dir = RESULTS_ROOT / run_name(args)
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"results -> {run_dir}")

    if args.command in ("all", "infer"):
        try:
            run_infer(args, benches, run_dir)
        except RuntimeError as e:  # Claude: budget reached or key refused; finished work is saved
            if type(e).__name__ not in ("BudgetExceeded", "FatalAPIError"):
                raise
            print(f"\nSTOPPED: {e}\nScoring what is finished; rerun the same command to continue.")
    if args.command in ("all", "score"):
        run_score(args, benches, run_dir)
        from make_report import write_report

        report = write_report(run_dir)
        print(f"\nreport -> {report}")


if __name__ == "__main__":
    main()
