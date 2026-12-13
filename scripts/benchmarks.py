"""The nine benchmarks from the paper, wired exactly as upstream wires them.

Every path below is copied from upstream `train_and_evaluate/eval_open_source_models.py`
(one `auto_evaluation.py` command per benchmark). Keeping them as data instead
of command strings lets us run one benchmark, a subset, or all nine.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_DIR = PROJECT_ROOT / "upstream" / "OmniSQL"
TRAIN_EVAL_DIR = UPSTREAM_DIR / "train_and_evaluate"
DATA_DIR = TRAIN_EVAL_DIR / "data"
TEST_SUITE_DIR = TRAIN_EVAL_DIR / "test_suite_sql_eval"


@dataclass(frozen=True)
class Benchmark:
    key: str
    title: str
    scorer: str  # "bird" | "spider" | "spider2.0"  (upstream --source)
    prompts: str  # official pre-processed prompts, relative to train_and_evaluate/
    gold: str
    db_path: str
    ts_db_path: str = ""  # Spider test-suite databases (TS metric)
    gold_result_dir: str = ""  # Spider2.0 only
    eval_standard: str = ""  # Spider2.0 only
    size: int = 0  # questions, as stated in the paper (Section 6.1.1)

    def path(self, rel: str) -> Path:
        return TRAIN_EVAL_DIR / rel


_TS = "./test_suite_sql_eval/test_suite_database"

BENCHMARKS: dict[str, Benchmark] = {
    b.key: b
    for b in [
        Benchmark("spider_dev", "Spider (dev)", "spider", "./data/dev_spider.json",
                  "./data/spider/dev_gold.sql", "./data/spider/database", ts_db_path=_TS, size=1034),
        Benchmark("spider_test", "Spider (test)", "spider", "./data/test_spider.json",
                  "./data/spider/test_gold.sql", "./data/spider/test_database", size=2147),
        Benchmark("bird_dev", "BIRD (dev)", "bird", "./data/dev_bird.json",
                  "./data/bird/dev_20240627/dev.json", "./data/bird/dev_20240627/dev_databases", size=1534),
        Benchmark("spider2_sqlite", "Spider2.0-SQLite", "spider2.0", "./data/test_spider2_sqlite.json",
                  "./data/spider2_sqlite/test.json", "./data/spider2_sqlite/databases/",
                  gold_result_dir="./data/spider2_sqlite/gold_exec_result/",
                  eval_standard="./data/spider2_sqlite/spider2_sqlite_eval.jsonl", size=135),
        Benchmark("sciencebenchmark", "ScienceBenchmark", "bird", "./data/dev_sciencebenchmark.json",
                  "./data/sciencebenchmark/dev.json", "./data/sciencebenchmark/databases", size=299),
        Benchmark("ehrsql", "EHRSQL", "bird", "./data/dev_ehrsql.json",
                  "./data/EHRSQL/dev.json", "./data/EHRSQL/database", size=1008),
        Benchmark("spider_dk", "Spider-DK", "spider", "./data/dev_spider_dk.json",
                  "./data/Spider-DK/spider_dk_gold.sql", "./data/Spider-DK/database", size=535),
        Benchmark("spider_syn", "Spider-Syn", "spider", "./data/dev_spider_syn.json",
                  "./data/Spider-Syn/spider_syn_gold.sql", "./data/spider/database", ts_db_path=_TS, size=1034),
        Benchmark("spider_realistic", "Spider-Realistic", "spider", "./data/dev_spider_realistic.json",
                  "./data/spider-realistic/spider_realistic_gold.sql", "./data/spider/database",
                  ts_db_path=_TS, size=508),
    ]
}
