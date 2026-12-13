"""Table 4 of the OmniSQL paper (arXiv 2503.02240v2), copied from the PDF text.

Each entry is (greedy, majority-of-8), in percent. Spider (dev), Spider-Syn and
Spider-Realistic are test-suite accuracy (TS); everything else is execution
accuracy (EX). Extracted with `pdftotext -layout` from page 11, not read off
the image, so the digits are the paper's own.
"""

from __future__ import annotations

BENCHMARK_ORDER = [
    "spider_dev",
    "spider_test",
    "bird_dev",
    "spider2_sqlite",
    "sciencebenchmark",
    "ehrsql",
    "spider_dk",
    "spider_syn",
    "spider_realistic",
]

# One row per model: values follow BENCHMARK_ORDER, then the paper's average.
_ROWS: dict[str, list[tuple[float, float]]] = {
    "OmniSQL-7B": [(81.2, 81.6), (87.9, 88.9), (63.9, 66.1), (10.4, 10.4), (50.2, 55.9),
                   (34.9, 40.0), (76.1, 77.8), (69.7, 69.6), (76.2, 78.0), (61.2, 63.1)],
    "OmniSQL-7B-LoRA": [(79.9, 79.3), (85.6, 87.1), (61.5, 66.6), (8.9, 10.4), (50.2, 53.8),
                        (39.4, 45.6), (74.2, 76.6), (66.2, 68.6), (76.0, 75.2), (60.2, 62.6)],
    "OmniSQL-14B": [(81.4, 82.0), (88.3, 88.3), (64.2, 65.9), (10.4, 13.3), (56.9, 56.9),
                    (39.9, 43.6), (72.9, 74.8), (69.0, 72.0), (76.4, 78.5), (62.2, 63.9)],
    "OmniSQL-14B-LoRA": [(80.9, 80.9), (88.0, 87.8), (63.6, 65.6), (11.1, 11.9), (58.5, 55.2),
                         (38.6, 44.4), (76.4, 76.8), (70.7, 72.1), (77.0, 79.1), (62.8, 63.8)],
    "OmniSQL-32B": [(80.9, 80.9), (87.6, 89.8), (64.5, 67.0), (11.9, 13.3), (57.2, 58.5),
                    (42.4, 46.8), (76.1, 77.6), (69.7, 72.1), (78.1, 77.2), (63.2, 64.8)],
    "Qwen2.5-Coder-7B-Instruct": [(73.4, 77.1), (82.2, 85.6), (50.9, 61.3), (1.5, 2.2), (45.2, 51.2),
                                  (24.3, 36.9), (67.5, 73.6), (63.1, 66.9), (66.7, 70.5), (52.8, 58.4)],
    "Qwen2.5-Coder-14B-Instruct": [(78.1, 80.6), (86.6, 88.0), (61.5, 66.1), (5.9, 4.4), (52.2, 54.2),
                                   (31.6, 35.5), (73.6, 77.8), (68.2, 69.3), (76.2, 74.2), (59.3, 61.1)],
    "Qwen2.5-Coder-32B-Instruct": [(77.7, 77.9), (87.5, 88.0), (64.5, 67.0), (5.9, 11.9), (54.8, 56.5),
                                   (36.4, 43.3), (78.3, 78.1), (69.9, 70.5), (72.4, 74.8), (60.8, 63.1)],
    "GPT-4o-mini": [(70.4, 71.0), (82.4, 83.7), (58.8, 61.5), (5.9, 7.4), (51.8, 52.5),
                    (37.9, 43.1), (73.3, 74.4), (60.5, 61.6), (64.4, 66.7), (56.2, 58.0)],
    "GPT-4-Turbo": [(72.4, 72.2), (83.4, 84.2), (62.0, 63.6), (11.9, 11.9), (59.2, 59.5),
                    (43.1, 44.8), (72.3, 72.1), (62.9, 63.5), (67.5, 68.3), (59.4, 60.0)],
    "GPT-4o": [(70.9, 70.7), (83.2, 84.9), (61.9, 64.0), (14.8, 15.6), (55.5, 56.2),
               (44.9, 45.5), (72.9, 73.5), (59.6, 62.3), (66.5, 66.7), (58.9, 59.9)],
    "DeepSeek-V3": [(73.1, 73.5), (85.5, 85.8), (63.2, 63.8), (12.6, 15.6), (56.2, 57.9),
                    (43.2, 43.5), (72.9, 73.8), (64.4, 65.1), (67.9, 66.9), (59.9, 60.7)],
}

PAPER: dict[str, dict[str, tuple[float, float]]] = {
    model: {**dict(zip(BENCHMARK_ORDER, rows[:9], strict=True)), "average": rows[9]}
    for model, rows in _ROWS.items()
}

# Which metric Table 4 reports for each benchmark.
PAPER_METRIC = {
    "spider_dev": "ts",
    "spider_syn": "ts",
    "spider_realistic": "ts",
}


def paper_metric(bench: str) -> str:
    return PAPER_METRIC.get(bench, "ex")


def _self_check() -> None:
    """The paper's averages must match the mean of its own nine numbers."""
    for model, values in PAPER.items():
        for i in (0, 1):
            mean = sum(values[b][i] for b in BENCHMARK_ORDER) / len(BENCHMARK_ORDER)
            assert abs(mean - values["average"][i]) < 0.06, (model, i, mean)


_self_check()
