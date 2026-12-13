#!/usr/bin/env bash
# Run the reproduction: all nine benchmarks, greedy + majority-of-8, then write the report.
#
#   ./run_all.sh                                  # OmniSQL-7B, everything
#   ./run_all.sh --modes greedy                   # greedy only (the quick pass)
#   ./run_all.sh --benchmarks bird_dev spider_dev # a subset
#   ./run_all.sh --model seeklhy/OmniSQL-14B      # needs a ~40 GB+ GPU
#
# Interrupted? Run the same command again: finished benchmarks are skipped.
# Long run over SSH? Keep it alive when the terminal closes:
#   nohup ./run_all.sh > run.log 2>&1 &      then watch with:  tail -f run.log
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  echo "No .venv yet: run ./setup_gpu.sh first."
  exit 1
fi
exec .venv/bin/python -I scripts/run_eval.py all "$@"
