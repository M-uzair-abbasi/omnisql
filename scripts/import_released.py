"""Import the authors' released OmniSQL predictions so we can re-score them without a GPU.

    python scripts/import_released.py                      # OmniSQL-7B, all nine benchmarks
    python scripts/import_released.py --sizes 7B 14B 32B   # all three model sizes
    python scripts/import_released.py --benchmarks ehrsql  # only some benchmarks

The authors published every SQL query OmniSQL-7B/14B/32B generated on the nine benchmarks
(upstream OmniSQL_prediction_results/README.md: one 79 MB zip on Google Drive). Their own
evaluation code wrote those files, so each one is already in the format our scoring step reads:
one entry per question with the prompt (input_seq), the model's replies (responses) and the SQL
taken from each reply (pred_sqls): 1 per question for greedy, 8 for majority voting.

This script downloads the zip once, unpacks each file byte for byte next to it (downloads/), and
links it as results/OmniSQL-<size>-released/<benchmark>/{greedy,sampling}.json; a link, not a
copy, so the ~860 MB stay on whichever disk holds downloads/. Before linking, it checks
that the questions are the ones in our prompt files and in the same order: the scorer matches
each answer to the answer key by position, so a shifted file would score nonsense. Then

    python scripts/run_eval.py score --run-name OmniSQL-7B-released

re-scores them with the paper's official scorers (CPU only).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sqlite3
import subprocess
import sys
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmarks import BENCHMARKS, PROJECT_ROOT, TRAIN_EVAL_DIR, Benchmark  # noqa: E402
from paper_numbers import BENCHMARK_ORDER  # noqa: E402
from run_eval import MODES, RESULTS_ROOT, pred_file, select_indices, write_json  # noqa: E402

DRIVE_ID = "1Mj6uNQxg-eghNK3-u7Zr0Z7iVuQKSgmz"
DRIVE_PAGE = f"https://drive.google.com/file/d/{DRIVE_ID}/view"
# Drive puts files this big behind a "can't scan for viruses" page; confirm=t is that page's button.
DOWNLOAD_URL = f"https://drive.usercontent.google.com/download?id={DRIVE_ID}&export=download&confirm=t"
DEFAULT_ZIP = PROJECT_ROOT / "downloads" / "OmniSQL_eval_results.zip"
ZIP_ROOT = "OmniSQL_eval_results"
SIZES = ["7B", "14B", "32B"]

# upstream eval_open_source_models.py names each results folder f"{model_name}_{suffix}"
FOLDER_SUFFIX = {
    "spider_dev": "dev_spider",
    "spider_test": "test_spider",
    "bird_dev": "dev_bird",
    "spider2_sqlite": "test_spider2_sqlite",
    "sciencebenchmark": "dev_sciencebenchmark",
    "ehrsql": "dev_ehrsql",
    "spider_dk": "dev_spider_dk",
    "spider_syn": "dev_spider_syn",
    "spider_realistic": "dev_spider_realistic",
}
# upstream auto_evaluation.py writes greedy_search_{ckpt}.json / sampling_{ckpt}.json, ckpt = ""
THEIR_FILE = {"greedy": "greedy_search_.json", "majority": "sampling_.json"}


def run_dir_for(size: str, sample: int | None = None) -> Path:
    return RESULTS_ROOT / (f"OmniSQL-{size}-released" + (f"-sample{sample}" if sample else ""))


def download(dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    print("downloading the authors' predictions (79 MB) from Google Drive ...", flush=True)
    request = urllib.request.Request(DOWNLOAD_URL, headers={"User-Agent": "omnisql-reproduction"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response, open(part, "wb") as out:
            shutil.copyfileobj(response, out, 1 << 20)
    except OSError as exc:
        part.unlink(missing_ok=True)
        raise SystemExit(f"download failed ({exc}). Download it in a browser:\n  {DRIVE_PAGE}\n"
                         f"and save it as {dest}") from exc
    if not zipfile.is_zipfile(part):  # Drive answers with an HTML page when it refuses
        part.unlink()
        raise SystemExit("Google Drive did not send the zip (it sometimes refuses scripted downloads).\n"
                         f"Download it in a browser:\n  {DRIVE_PAGE}\nand save it as {dest}")
    part.replace(dest)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check(items: list, bench: Benchmark, n: int, label: str) -> str:
    """Refuse files that would score wrongly; return how the order was verified."""
    if len(items) != bench.size:
        raise SystemExit(f"{label}: {len(items)} questions, the benchmark has {bench.size}")
    bad = [i for i, d in enumerate(items) if len(d.get("pred_sqls", [])) != n]
    if bad:
        raise SystemExit(f"{label}: question #{bad[0]} has {len(items[bad[0]].get('pred_sqls', []))} "
                         f"SQL queries, expected {n}")
    prompts_path = bench.path(bench.prompts)
    if not prompts_path.exists():
        return "count checked; order not checked (prompt file not downloaded here)"
    ours = json.loads(prompts_path.read_text())
    if len(ours) != len(items):
        raise SystemExit(f"{label}: {len(items)} questions, our prompt file has {len(ours)}")
    differ = [i for i, (a, b) in enumerate(zip(items, ours)) if a.get("input_seq") != b.get("input_seq")]
    if differ:
        raise SystemExit(f"{label}: {len(differ)} prompts differ from our prompt file (first: question "
                         f"#{differ[0]}). Refusing to import a file whose order cannot be trusted.")
    return "same prompts in the same order as our prompt file"


def environment(zip_path: Path) -> dict:
    try:
        commit = subprocess.run(["git", "-C", str(TRAIN_EVAL_DIR.parent), "rev-parse", "HEAD"],
                                capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    cpu = platform.machine()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {
        "backend": "authors-released",
        "predictions_source": DRIVE_PAGE,
        "predictions_zip": zip_path.name,
        "predictions_zip_sha256": sha256_file(zip_path),
        "limit": None,
        "sample": None,
        "n_samples": MODES["majority"][2]["n"],
        "sampling_temperature": MODES["majority"][2]["temperature"],
        "scored_on_cpu": cpu,
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "upstream_commit": commit,
    }


def import_subset(zf: zipfile.ZipFile, size: str, benchmarks: list[str], modes: list[str], env: dict,
                  sample: int, seed: int) -> None:
    """The same random questions the --sample runs use (run_eval.select_indices), for a like-for-like
    comparison with other models answering only those questions."""
    model = f"OmniSQL-{size}"
    run_dir = run_dir_for(size, sample)
    info_path = run_dir / "run_info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    info.update(env, model=f"seeklhy/{model}", sample=sample, sample_seed=seed)
    imported = info.setdefault("imported", {})
    for key in benchmarks:
        bench = BENCHMARKS[key]
        for mode in modes:
            member = f"{ZIP_ROOT}/{model}_{FOLDER_SUFFIX[key]}/{THEIR_FILE[mode]}"
            items = json.loads(zf.read(member))
            n = MODES[mode][2]["n"] if mode == "majority" else 1
            order = check(items, bench, n, f"{model} {key} {mode}")
            keep = select_indices(bench, len(items), None, sample, seed)
            subset = items if keep is None else [items[i] for i in keep]
            out = pred_file(run_dir, bench, mode)
            if out.exists() and json.loads(out.read_text()) == subset:
                print(f"[same] {model} {key} {mode}: subset already imported")
                continue
            write_json(out, subset)
            (run_dir / key / f"score_{mode}.json").unlink(missing_ok=True)
            imported.setdefault(key, {})[mode] = {"file": member, "questions": len(subset), "check": order}
            print(f"[ok  ] {model} {key} {mode}: {len(subset)} of {len(items)} questions (seed {seed})")
    write_json(info_path, info)


def import_size(zf: zipfile.ZipFile, zip_path: Path, size: str, benchmarks: list[str], modes: list[str],
                env: dict) -> None:
    model = f"OmniSQL-{size}"
    run_dir = run_dir_for(size)
    info_path = run_dir / "run_info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    info.update(env, model=f"seeklhy/{model}")
    info.setdefault("imported_at", datetime.now(timezone.utc).isoformat(timespec="seconds"))
    imported = info.setdefault("imported", {})

    for key in benchmarks:
        bench = BENCHMARKS[key]
        for mode in modes:
            member = f"{ZIP_ROOT}/{model}_{FOLDER_SUFFIX[key]}/{THEIR_FILE[mode]}"
            label = f"{model} {key} {mode}"
            raw = zf.read(member)
            digest = hashlib.sha256(raw).hexdigest()
            out = pred_file(run_dir, bench, mode)
            # The file is unpacked once next to the zip; results/ only gets a link to it, so the
            # ~860 MB of predictions stay wherever downloads/ lives (it can be a bigger disk).
            unpacked = zip_path.parent / member
            link = os.path.relpath(unpacked, out.parent)
            before = sha256_file(out) if out.exists() else None  # follows an existing link
            if before == digest and out.is_symlink() and os.readlink(out) == link:
                print(f"[same] {label}: already imported")
                continue
            order = None
            if before != digest:
                n = MODES[mode][2]["n"] if mode == "majority" else 1
                order = check(json.loads(raw), bench, n, label)
            if not unpacked.exists() or sha256_file(unpacked) != digest:
                unpacked.parent.mkdir(parents=True, exist_ok=True)
                part = unpacked.with_name(unpacked.name + ".tmp")
                part.write_bytes(raw)
                part.replace(unpacked)
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp_link = out.with_name(out.name + ".tmp")
            tmp_link.unlink(missing_ok=True)
            tmp_link.symlink_to(link)
            tmp_link.replace(out)
            if order is None:
                print(f"[link] {label}: same file, now linked instead of copied")
                continue
            # new predictions make any earlier score of this benchmark/mode stale
            (run_dir / key / f"score_{mode}.json").unlink(missing_ok=True)
            imported.setdefault(key, {})[mode] = {"file": member, "sha256": digest,
                                                  "questions": bench.size, "check": order}
            print(f"[ok  ] {label}: {bench.size} questions x {n} ({order})")
    write_json(info_path, info)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", nargs="+", default=["7B"], choices=SIZES)
    parser.add_argument("--benchmarks", nargs="+", default=BENCHMARK_ORDER, choices=BENCHMARK_ORDER)
    parser.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
    parser.add_argument("--zip", type=Path, default=DEFAULT_ZIP, help="the authors' OmniSQL_eval_results.zip")
    parser.add_argument("--sample", type=int, help="only the N random questions per benchmark that --sample runs use")
    parser.add_argument("--sample-seed", type=int, default=42)
    args = parser.parse_args()

    if not args.zip.exists():
        download(args.zip)
    env = environment(args.zip)
    with zipfile.ZipFile(args.zip) as zf:
        for size in args.sizes:
            if args.sample:
                import_subset(zf, size, args.benchmarks, args.modes, env, args.sample, args.sample_seed)
            else:
                import_size(zf, args.zip, size, args.benchmarks, args.modes, env)
            print(f"-> {run_dir_for(size, args.sample)}")


if __name__ == "__main__":
    main()
