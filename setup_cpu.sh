#!/usr/bin/env bash
# One-time setup on a machine WITHOUT a GPU (Kaggle "Accelerator: None", a laptop with ~25 GB free):
# Python env, the nine benchmarks' databases, the Spider test-suite scorer, and a wiring test.
# Enough to re-score saved predictions; then run ./rescore_released.sh
CPU_ONLY=1 exec "$(dirname "$0")/setup_gpu.sh" "$@"
